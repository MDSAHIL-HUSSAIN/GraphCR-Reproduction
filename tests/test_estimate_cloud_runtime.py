import json

import yaml

from scripts import estimate_cloud_runtime as estimator


def test_invalid_and_auxiliary_observations():
    graphcr = {"dataset": "dexter_c0", "baseline_method": "graphcr", "labeling_budget": 500}
    assert estimator.timing_ratio(graphcr, {"elapsed_seconds": 199.1325798034668}) == (1.0, None)
    for value in (0, -1, None, "bad", float("inf"), float("nan")):
        assert estimator.timing_ratio({**graphcr, "labeling_budget": value}, {}) == (
            None, "invalid_prediction"
        )
    for value in (0, -5, "bad", float("inf"), float("nan")):
        assert estimator.timing_ratio(graphcr, {"elapsed_seconds": value}) == (None, "invalid_elapsed_seconds")
    assert estimator.timing_ratio(graphcr, {}) == (None, "missing_elapsed_seconds")
    assert estimator.timing_ratio(graphcr, {"elapsed_seconds": 1e308})[1] is None
    assert estimator.timing_ratio({**graphcr, "labeling_budget": 1e-308}, {"elapsed_seconds": 1e308}) == (
        None, "invalid_ratio"
    )
    for method in ("input_graph", "err_louvain", "err_louvain_sim"):
        assert estimator.timing_ratio({**graphcr, "baseline_method": method, "labeling_budget": 0}, {}) == (
            None, "auxiliary_observation"
        )


def test_completed_campaign_and_empty_observations(tmp_path, monkeypatch):
    monkeypatch.setattr(estimator, "ROOT", tmp_path)
    monkeypatch.setattr(estimator, "BENCHMARK", tmp_path / "missing.json")
    output = tmp_path / "estimate.json"
    monkeypatch.setattr(estimator, "OUTPUT", output)
    configs = tmp_path / "configs"
    configs.mkdir()
    rows = [{"experiment_id": "g", "dataset": "wdc", "baseline_method": "graphcr",
             "status": "pending", "labeling_budget": 1000}]
    (configs / "experiment_manifest_audited.yaml").write_text(yaml.safe_dump({"experiments": rows}))
    (configs / "execution_assignments.json").write_text(json.dumps({"g": "cloud", "post": "cloud_postprocess"}))
    estimator.main()
    pending = json.loads(output.read_text())
    assert pending["remaining_cloud_experiments"] == 2
    assert pending["estimated_remaining_cloud_hours"] > 0
    for filename, content in {
        "cloud/shards/g.json": '{"execution_status":"completed"}',
        "aggregated/paper_results.csv": "f1_mean\n.95\n",
        "comparisons/e06_status.json": '{"status":"blocked_partial"}',
    }.items():
        path = tmp_path / "results" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    estimator.main()
    complete = json.loads(output.read_text())
    assert complete["remaining_cloud_experiments"] == 0
    assert complete["estimated_remaining_cloud_hours"] == 0
    assert complete["estimated_remaining_cost_usd_before_credits_disk_tax"] == 0
    assert complete["excluded_graphcr_timing_observations"] == {"missing_elapsed_seconds": 1}
