# GraphCR V2 handoff

The feasibility gate stopped the cloud campaign before launch. The retained VM was verified as TERMINATED. Seed 31 feasibility covered all 13 frozen configurations and built one verifier and evidence cache per configuration. No recovery arm ran on the benchmark. Keep the frozen V1 archive and the local V2 development directory.

## Local status

From the GraphCR-Reproduction directory in PowerShell

    $v2 = 'research/v2/development'
    Get-Content "$v2/campaign_status.json" -Raw | ConvertFrom-Json
    Get-Content "$v2/feasibility_summary.json" -Raw | ConvertFrom-Json |
      Select-Object passed,mean_eligible_pool_pair_precision,mean_per_graph_feasible_ceiling_pp,worker_seconds
    Import-Csv research/reports/GRAPHCR_V2_FEASIBILITY.csv |
      Format-Table graph,retrieval_recall,eligible_pool_pair_precision,above_09_pair_precision
    .\.venv\Scripts\python.exe -B -m unittest discover -s research/v2 -p test_recovery.py -v

## Cloud monitoring if a future authorized campaign is deployed

These commands refer to the existing VM, zone and project. They require the VM to be running and the services to be installed.

    $g = (Get-Command gcloud.cmd).Source
    $opts = '--project=graphcr-reproduction','--zone=us-central1-a'
    & $g compute instances describe graphcr-worker @opts --format='value(status)'
    & $g compute ssh sahil@graphcr-worker @opts --command='cd /home/sahil/GraphCR-Reproduction; jq "{phase,completed_by_seed,active_workers,queued_jobs,running_jobs,failed_jobs,cpu_pct,available_ram_bytes,eta_seconds,estimated_remaining_compute_usd}" research/v2/development/progress.json'
    & $g compute ssh sahil@graphcr-worker @opts --command='cd /home/sahil/GraphCR-Reproduction; jq ".partial_f1" research/v2/development/progress.json'
    & $g compute ssh sahil@graphcr-worker @opts --command='sudo journalctl -u graphcr-v2.service -u graphcr-v2-finalize.service -n 80 --no-pager; sudo systemctl list-timers graphcr-v2-deadline.timer --all --no-pager; cat /home/sahil/GraphCR-Reproduction/research/v2/development/shutdown.json'
    & $g compute ssh sahil@graphcr-worker @opts --command='cd /home/sahil/GraphCR-Reproduction; tail -n 20 research/v2/development/*/worker.log'

For a completed deployment, retrieve the retained output while the VM has authorized uptime.

    & $g compute scp --recurse 'sahil@graphcr-worker:/home/sahil/GraphCR-Reproduction/research/v2/development' '.\cloud-v2-copy' @opts
    & $g compute scp 'sahil@graphcr-worker:/home/sahil/GraphCR-Reproduction/research/reports/GRAPHCR_V2_COMPLETE_SCIENTIFIC_VALIDATION.md' '.\cloud-v2-copy' @opts

## Run boundaries and decisions

The feasibility runner admits only cross-filtered-component anchor pairs. It uses character 3–4 gram TF-IDF, capped identifier blocks and discarded edges. EAN/UPC matches require a valid checksum. Model identifiers are weaker exact-match evidence. The attribute-only regularized verifier uses record-disjoint groups for ledger cross-validation. Grouped scores measure the selected retained-edge population. They do not calibrate cross-component candidates. At inference the unscored fragment pairs have zero evidence. The strict consistency arms require all constituent fragment comparisons to clear the threshold, which can miss real bridges. Every verified fragment pair has complete pair scoring within a fixed verification cap. A recovered group may imply up to 100,000 pairs relative to its V1 fragments. Those budgets and the zero-evidence rule were selected before the full feasibility results.

Sparse attraction and merge ordering both operate without gold. Independent post-hoc truth reads evaluate the frozen input and score the candidate pool. The feasibility gate requires at least 50% macro-mean eligible-pair precision, at least +0.5 pp macro-mean optimistic F1 headroom and at least 0.05 mean AP lift on the selected ledger. This gate measures eligibility and evidence reliability. It does not measure the precision of accepted merges.

The dormant cloud preparation code refuses a failed feasibility gate or missing authorized deadline and budget. No guest systemd deployment was attempted. The original shutdown timer may fire on a future boot. Inspect the original service chain on the retained guest before installing a new service, and preserve its completed output. Cloud setup, deadline behavior and throughput remain unverified.

The local feasibility build used four concurrent workers for an initial measurement. The cloud scheduler admits up to 12 graph-and-seed workers with single-thread numerical execution and a 6 GiB physical RAM reserve. Each worker shares a verifier, retrieval bank and scores across its four matched arms. Repeated seeds use seed-specific ledgers and partitions. Model artifacts for original GraphCR are therefore unnecessary for the V2 worker and remain preserved in the V1 release. No seed-31 recovery results or V2 release were produced.

