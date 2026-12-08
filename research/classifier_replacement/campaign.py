"""Run one shared feature preparation per graph and seed with up to 12 workers."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
from worker import HERE, baseline, frozen_inputs, graph_directory, graph_input_hash, digest, load, save
from experiment import output_lock, environment
from run_confirmation import validate_index

GIB = 2**30


def preflight(refs,bundle,out):
    from importlib.metadata import version
    manifest,frozen = frozen_inputs(refs,bundle)
    expected = load(HERE/"protocol.json")["packages"]
    for package,v in expected.items():
        if version(package) != v:
            raise ValueError(f"Invalid {package} install")
    import catboost
    import lightgbm
    from run_partition_refinement import plan
    original_code = plan()[0]["code"]
    seen = set()
    for item in manifest["jobs"]:
        ref = baseline(refs,manifest,item["id"])
        job = ref["job"]
        if job["code"] != original_code:
            raise ValueError("Frozen GraphCR/V1 code differs")
        if job["input_graph"] not in seen:
            if graph_input_hash(graph_directory(job,refs)) != job["input_graph_checksum"]:
                raise ValueError(f"Original graph differs: {item['id']}")
            seen.add(job["input_graph"])
        fs = ref["cached_features_sha256"]
        if fs and digest(refs/item["id"]/"filtered.jsonl.gz") != fs:
            raise ValueError(f"Original feature file differs: {item['id']}")
    if len(manifest["jobs"]) != 52 or len(seen) != 13:
        raise ValueError("Expected all 52 graph-and-seed combinations")
    if digest(refs/"input_order.json") != manifest["input_order_sha256"]:
        raise ValueError("Missing frozen input order")
    print(f"Preflight passed: {len(manifest['jobs'])} original pairings and model freeze {frozen}",flush=True)


def run(refs,bundle,out,deadline,rate):
    manifest,frozen = frozen_inputs(refs,bundle)
    kinds = tuple(load(HERE/"protocol.json")["models"])
    jobs = {j["id"]:j for j in manifest["jobs"]}
    ncpu = min(12,len(psutil.Process().cpu_affinity()))
    by_dataset = {d:3*GIB for d in {j["dataset"] for j in jobs.values()}}
    running,failures,done,rows = {},{},{},{}
    out.mkdir(parents=True,exist_ok=True)
    attempts_path = out/"attempts.json"
    attempts = load(attempts_path) if attempts_path.exists() else {}
    estimates = {}
    env = environment()
    env["LOKY_MAX_CPU_COUNT"] = "1"
    for name,j in jobs.items():
        for kind in kinds:
            path = out/name/kind
            if (path/"result.json").is_file():
                validate_index(path,frozen)
                rows[name,kind] = load(path/"result.json")
        done[name] = sum((name,k) in rows for k in kinds)
        estimates[name] = (120 if j["dataset"] == "dexter_c0" else 45) + (150 if j["seed"] == 31 else 0)
    queue = sorted((n for n in jobs if done[n] < len(kinds)),
                   key=lambda n:(jobs[n]["seed"]!=31,-estimates[n],n))
    previous = set(rows)
    psutil.cpu_percent()
    while queue or running:
        now = time.time()
        for name,(proc,started,peak) in list(running.items()):
            rss = 0
            try:
                rss = psutil.Process(proc.pid).memory_info().rss
            except psutil.NoSuchProcess:
                pass
            peak = max(peak,rss)
            running[name] = proc,started,peak
            ds = jobs[name]["dataset"]
            by_dataset[ds] = max(by_dataset[ds],int(peak*1.4))
            for kind in kinds:
                path = out/name/kind
                if (name,kind) not in rows and (path/"result.json").is_file():
                    validate_index(path,frozen)
                    rows[name,kind] = load(path/"result.json")
            done[name] = sum((name,k) in rows for k in kinds)
            status = proc.poll()
            if status is None:
                continue
            del running[name]
            if done[name] == len(kinds) and status == 0:
                for other in queue:
                    if other.rsplit("_",1)[0] == name.rsplit("_",1)[0] and jobs[other]["seed"] != 31:
                        estimates[other] = max(10,now-started - (max(0, rows[name,kinds[0]]["feature_seconds"]-4)
                                                                 if jobs[name]["seed"] == 31 else 0))
                failures.pop(name,None)
            elif attempts[name] < 2 and now < deadline - 60:
                queue.append(name)
            else:
                failures[name] = f"Worker exit {status}; see {name}/worker.log"
        physical = psutil.virtual_memory()
        free = physical.available - 6*GIB - sum(max(0,by_dataset[jobs[n]["dataset"]]-peak)
                                                for n,(_,_,peak) in running.items())
        if now < deadline - 60:
            for name in list(queue):
                expected = by_dataset[jobs[name]["dataset"]]
                if len(running) >= ncpu:
                    break
                if free < expected:
                    continue
                queue.remove(name)
                folder = out/name
                folder.mkdir(exist_ok=True)
                attempts[name] = attempts.get(name,0)+1
                save(attempts_path,attempts)
                with (folder/"worker.log").open("a",encoding="utf-8") as stream:
                    stream.write(f"\nJob {name} attempt {attempts[name]}\n")
                    stream.flush()
                    proc = subprocess.Popen([sys.executable,"-B","-u",str(HERE/"worker.py"),
                                             "--refs",str(refs),"--bundle",str(bundle),"--out",str(out),name],
                                            stdout=stream,stderr=subprocess.STDOUT,env=env)
                running[name] = proc,now,0
                free -= expected
        remaining = [max(5,estimates[n]-(now-start)) for n,(_,start,_) in running.items()]
        remaining.extend(estimates[n] for n in queue)
        eta = max(max(remaining,default=0),sum(remaining)/max(1,ncpu))
        terminal = not queue and not running
        stage = ("complete" if len(rows)==156 else "partial") if terminal else "running"
        if now >= deadline-60 and not running and queue:
            stage = "deadline"
        save(out/"progress.json",dict(status=stage,planned=156,completed=len(rows),completed_groups=sum(v==3 for v in done.values()),
             max_workers=ncpu,active_workers=len(running),completed_by_seed={seed:sum(jobs[n]["seed"]==seed for n,k in rows)
             for seed in (31,41,59,71)},workers={n:{"pid":p.pid,"elapsed_seconds":now-start,"peak_bytes":peak}
             for n,(p,start,peak) in running.items()},queued=queue,failed=failures,cpu_pct=psutil.cpu_percent(),
             available_ram_bytes=physical.available,eta_seconds=eta,estimated_remaining_compute_usd=eta*rate/3600,
             partial_f1={f"{n}/{k}":r["robust"]["f1"] for (n,k),r in rows.items()}))
        if stage in {"deadline","partial","complete"}:
            break
        time.sleep(3)
    if not (out/"progress.json").is_file() or len(previous) == 156:
        print(f"Validated existing checkpoints: {len(rows)}",flush=True)
    return 0 if len(rows)==156 else 1


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("refs","bundle","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--deadline",type=int)
    parser.add_argument("--rate",type=float)
    parser.add_argument("--preflight",action="store_true")
    args=parser.parse_args()
    if args.preflight:
        preflight(args.refs,args.bundle,args.out)
    else:
        with output_lock(args.out/"campaign.lock"):
            raise SystemExit(run(args.refs,args.bundle,args.out,args.deadline,args.rate))
