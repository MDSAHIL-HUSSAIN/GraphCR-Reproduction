"""Verify frozen V1 identities and load one downstream-only evaluation input."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parent
ARTIFACT_ROOT = Path(os.environ.get("GRAPHCR_ARTIFACT_ROOT", ROOT)).resolve()
RELEASE_DIR = Path("research/releases/GraphCR-Refinement-v1.0")
DEV_MANIFEST = Path("research/refinement_runs/manifest.json")
CONF_MANIFEST = Path("research/confirmation_runs/manifest.json")
CONFIG = Path("research/configs/partition_refinement.json")
# Trusted local frozen release descriptor, recorded independently of archive inputs.
RELEASE_SHA256 = "bb4c606b2966d2f7638cdaa8d828774aece1f12e41f8b1bfd5f4b4a4314a4991"

sys.path.insert(0, str(RESEARCH))
import partition_refinement as frozen
from run_confirmation import digest, load_gzip
from run_experiments import hash_value, input_hash, load


def _frozen_path(relative, expected):
    path = ARTIFACT_ROOT / relative
    if digest(path) != expected:
        raise ValueError(f"Frozen artifact checksum mismatch: {relative}")
    return path


@lru_cache(maxsize=1)
def release():
    descriptor = ROOT / RELEASE_DIR / "RELEASE_MANIFEST.json"
    if digest(descriptor) != RELEASE_SHA256:
        raise ValueError("Frozen release descriptor checksum mismatch")
    reference = load(descriptor)
    for name, checksum in reference["scientific_source"].items():
        if name != "vendor" and digest(RESEARCH / name) != checksum:
            raise ValueError(f"Frozen source in validation checkout differs: {name}")
    if digest(ROOT / CONFIG) != reference["partition_refinement_config_sha256"]:
        raise ValueError("Frozen configuration in validation checkout differs")
    return reference


def _release_file(relative):
    return _frozen_path(relative, release()["files"][relative.as_posix()]["sha256"])


@lru_cache(maxsize=1)
def jobs():
    reference = release()
    development = load(_frozen_path(DEV_MANIFEST, reference["development_campaign_manifest_sha256"]))
    confirmation = load(_frozen_path(CONF_MANIFEST, reference["confirmation_campaign_manifest_sha256"]))
    result = {}
    for job in development + confirmation["jobs"]:
        if (job["config_hash"] != hash_value({k: v for k, v in job.items() if k != "config_hash"})
                or job["code"] != reference["scientific_source"]
                or job["input_graph_checksum"] != reference["benchmark_graphs"][job["input_graph"]]):
            raise ValueError(f"Frozen job identity mismatch: {job['id']}")
        result[job["id"]] = job
    if len(result) != 52:
        raise ValueError("Expected 52 unique frozen graph-seed jobs")
    return result


def frozen_options(job):
    cfg = job["config"]
    opts = {k: cfg[k] for k in ("draws", "exact_limit", "restarts", "sweeps", "minimum_gain")}
    opts["models"] = tuple(frozen.EvidenceModel(**m) for m in cfg["models"])
    return opts


class InputUnavailable(RuntimeError):
    """An exact downstream input was omitted from the archived experiment."""


@dataclass(frozen=True)
class Inputs:
    job: dict
    regions: tuple
    baseline: dict
    partitions: dict
    provenance: dict
    oracle_labels: int
    bank_path: Path


def _pair_groups(regions):
    result = []
    for region in regions:
        groups = {}
        for u, label in zip(region.nodes, region.incumbent):
            groups.setdefault(label, []).append(u)
        result.extend(groups.values())
    return result


def same_groups(a, b):
    return sorted(tuple(sorted(group)) for group in a) == sorted(tuple(sorted(group)) for group in b)


def load_inputs(graph_id, input_cache=None):
    """Load trusted historical inputs without graph fitting or oracle requests."""
    from joblib import load as load_joblib

    job = jobs()[graph_id]
    cfg = job["config"]
    if cfg["seed"] == 31:
        raise InputUnavailable(
            "Seed 31 preserved partitions and bought labels but no frozen edge probabilities or "
            "regions. An exact downstream input needs a separately validated reconstruction."
        )
    result = Path("research/confirmation_runs/results") / graph_id
    cache = Path("research/confirmation_runs/checkpoints") / job["learning_cache_key"]
    idx = load(_release_file(result / "index.json"))
    cache_path = _release_file(cache / "index.json")
    checkpoint = load(cache_path)
    audit = load(_release_file(result / "audit.json"))
    if (idx["key"] != job["config_hash"] or checkpoint["key"] != job["learning_cache_key"]
            or idx["checkpoint_index_sha256"] != digest(cache_path)
            or checkpoint["input_graph_checksum"] != job["input_graph_checksum"]
            or audit["status"] != "verified" or audit["config_hash"] != idx["key"]):
        raise ValueError(f"Unverified frozen checkpoint linkage for {graph_id}")
    inputs_path = _release_file(cache / "region_inputs.joblib")
    if digest(inputs_path) != checkpoint["files"]["region_inputs.joblib"]:
        raise ValueError("Archived region input checksum disagrees with checkpoint")
    regions = tuple(load_joblib(inputs_path))
    membership = load_gzip(_release_file(cache / "incumbent.json.gz"))
    if not same_groups(membership, _pair_groups(regions)):
        raise ValueError("Regional inputs do not reproduce frozen GraphCR membership")
    oracle_path = _release_file(cache / "oracle.json.gz")
    ledger = load_gzip(oracle_path)["unique_answers"]
    labels = {tuple(sorted((u, v))): answer for u, v, answer in ledger}
    regional_labels = {}
    for region in regions:
        for i, j, label in region.labels:
            pair = tuple(sorted((region.nodes[i], region.nodes[j])))
            if pair in regional_labels:
                raise ValueError("Duplicate regional label")
            regional_labels[pair] = label
    if len(ledger) != len(labels) or labels != regional_labels or len(labels) != cfg["labeling_budget"]:
        raise ValueError("Regional label use differs from the verified frozen ledger")
    partitions = {"graphcr": membership, **{
        arm: load_gzip(_release_file(result / arm / "partition.json.gz"))
        for arm in ("single_model", "robust")
    }}
    banks = _release_file(result / "robust" / "bank_and_scores.jsonl.gz")
    return Inputs(job, regions, audit["arms"], partitions,
                  {"kind": "exact_frozen_confirmation_checkpoint",
                   "checkpoint_sha256": idx["checkpoint_index_sha256"],
                   "region_sha256": checkpoint["files"]["region_inputs.joblib"],
                   "observed_input_sha256": job["input_graph_checksum"],
                   "oracle_sha256": digest(oracle_path),
                   "frozen_banks_sha256": idx["files"]["robust/bank_and_scores.jsonl.gz"]},
                  len(labels), banks)


def load_gold(job):
    from reports.audit_partition_refinement import dataset_files

    graph = ARTIFACT_ROOT / job["input_graph"]
    if input_hash(graph) != job["input_graph_checksum"]:
        raise ValueError(f"Input graph checksum mismatch: {graph}")
    gold, *_ = dataset_files(graph, job["config"]["seed"])
    return gold


def independent_metrics(partition, gold):
    seen = set()
    tp = predicted = 0

    def choose2(n):
        return n * (n - 1) // 2

    for group in partition:
        if not group or len(set(group)) != len(group) or seen.intersection(group):
            raise ValueError("Partition has an empty group or duplicate cluster membership")
        seen.update(group)
        predicted += choose2(len(group))
        tp += sum(choose2(n) for n in Counter(gold[node] for node in group).values())
    if seen != gold.keys():
        raise ValueError("Partition record coverage differs from benchmark")
    positives = sum(choose2(n) for n in Counter(gold.values()).values())
    return {"tp": tp, "fp": predicted - tp, "fn": positives - tp,
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / positives if positives else 0.0,
            "f1": 2 * tp / (predicted + positives) if predicted + positives else 0.0}
