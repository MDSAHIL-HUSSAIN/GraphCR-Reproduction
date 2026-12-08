#!/usr/bin/env bash
set -uo pipefail
python=$1
out=$2
commit=$3
deadline=$4
status=124
if (( $(date +%s) < deadline - 25 )); then
    view="$out/audit-input"
    install -d -o sahil -g sahil "$view" "$out/reports"
    for dataset in settlements cora; do
        for seed in 31 41 59 71; do
            name="${dataset}_${seed}"
            job="$out/benchmark-${dataset}-${seed}"
            if [[ -s "$job/receipt.json" ]]; then
                ln -sfn "$job/results" "$view/$name"
            fi
        done
    done
    sudo -u sahil "$python" -B research/v1_validation/benchmark/summarize.py --results "$view" --out "$out/audit" >"$out/finalization.log" 2>&1
    status=$?
    if [[ -f "$out/audit/summary.json" ]]; then
        cp "$out/audit/summary.json" "$out/reports/V1_INDEPENDENT_BENCHMARK_VALIDATION.json"
        cp "$out/audit/summary.json" "$out/reports/independent_benchmark_audit.json"
        cp "$out/progress.json" "$out/reports/independent_benchmark_progress.json"
        if [[ -s "$out/audit/comparison.csv" ]]; then
            cp "$out/audit/comparison.csv" "$out/reports/V1_INDEPENDENT_BENCHMARK_VALIDATION.csv"
        fi
        cat research/reports/V1_INDEPENDENT_BENCHMARK_VALIDATION.md "$out/audit/benchmark_results.md" >"$out/reports/V1_INDEPENDENT_BENCHMARK_VALIDATION.md"
        cp RESEARCH_STATUS.md "$out/reports/RESEARCH_STATUS.md"
        printf '\n## Independent benchmark results\n\nSee the [independently audited benchmark results](research/reports/V1_INDEPENDENT_BENCHMARK_VALIDATION.md).\n' >>"$out/reports/RESEARCH_STATUS.md"
        if [[ -f "$HOME/.ssh/graphcr-v1-publish" ]]; then
            echo "Unexpected root-scoped publishing key" >>"$out/finalization.log"
        fi
        if [[ -f /home/sahil/.ssh/graphcr-v1-publish ]]; then
            timeout 90 sudo -u sahil env GIT_SSH_COMMAND='ssh -i /home/sahil/.ssh/graphcr-v1-publish -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=/home/sahil/.ssh/graphcr-v1-known-hosts -o StrictHostKeyChecking=yes' \
                "$python" -B -m research.v1_validation.publish "$commit" results/v1-independent-benchmarks "$out/reports" --remote git@github.com:MDSAHIL-HUSSAIN/GraphCR-Reproduction.git >>"$out/finalization.log" 2>&1
            printf 'publish_exit=%d\n' "$?" >>"$out/finalization.log"
        fi
    fi
fi
printf '{"commit":"%s","audit_report_status":%d,"shutdown_epoch":%d,"authorized_deadline_epoch":%d,"trigger":"scheduler_terminal"}\n' \
    "$commit" "$status" "$(date +%s)" "$deadline" >"$out/shutdown.json.tmp"
mv "$out/shutdown.json.tmp" "$out/shutdown.json"
sync
systemctl --no-block poweroff