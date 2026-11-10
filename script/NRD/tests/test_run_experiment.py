"""Check orchestration order and failure propagation without starting training."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.NRD import run_experiment as pipeline


def test_dry_run_has_frozen_search_before_pde_verification_and_creates_nothing(tmp_path):
    root = tmp_path / "absent"
    result = pipeline.run_experiment(root, dry_run=True)
    assert not root.exists()
    assert result["models"] == 40 and result["epochs_per_model"] == 500
    assert result["scales"] == [.25, .5, 1, 2]
    assert Path(result["paths"]["subsets"]) == root / "subsets"
    names = [stage["name"] for stage in result["stages"]]
    assert names == ["training", "ensemble_evaluation", "surrogate_MAP_search",
                     "true_PDE_verification", "member_predictions", "comparison_figures", "inversion_figure"]
    assert "--maxiter" in result["stages"][2]["command"]
    for index, mode in ((2, "search"), (3, "verify")):
        command = result["stages"][index]["command"]
        assert command[command.index("-m") + 1:command.index("-m") + 3] == ["script.NRD.optimize_risk", mode]
        assert "--output-root" in command
        assert "script.NRD.surrogate_inverse" not in command


def test_x1_cohort_reuses_training_protocol_but_limits_jobs_and_separates_results(tmp_path):
    result = pipeline.run_experiment(tmp_path, scales=[1], dry_run=True)
    assert result["models"] == 10 and result["scales"] == [1]
    assert result["epochs_per_model"] == 500
    stages = {stage["name"]: stage["command"] for stage in result["stages"]}
    train = stages["training"]
    assert train[train.index("--scale") + 1] == "1"
    assert train[train.index("--config") + 1] == str(pipeline.DEFAULT_CONFIG)
    assert Path(train[train.index("--output-root") + 1]) == tmp_path / "training"
    for name in ("ensemble_evaluation", "surrogate_MAP_search", "comparison_figures"):
        command = stages[name]
        assert command[command.index("--scales") + 1:] == ["1"]
        assert "--allow-incomplete-training" not in command
    inversion = stages["inversion_figure"]
    assert inversion[inversion.index("--scale") + 1] == "1"
    assert inversion[inversion.index("--scales") + 1:] == ["1"]
    predictions = stages["member_predictions"]
    prediction_root = tmp_path / "member_predictions_at_ensemble_map_x1"
    assert Path(predictions[predictions.index("--output-root") + 1]) == prediction_root
    assert Path(predictions[predictions.index("--results-dirs") + 1]) == tmp_path / "optimization_map_x1_8starts"
    assert Path(inversion[inversion.index("--member-predictions-dir") + 1]) == prediction_root
    reference = tmp_path / "optimize_risk_newton_cg_8starts"
    for name in ("comparison_figures","inversion_figure"):
        command = stages[name]
        assert Path(command[command.index("--results-dir") + 1]) == reference
    assert Path(result["paths"]["experiment"]) == tmp_path / "experiment_x1"
    assert Path(result["paths"]["evaluation"]).name == "ensemble_metrics_x1.json"
    assert Path(result["paths"]["optimization"]).name == "optimization_map_x1_8starts"
    assert Path(result["paths"]["figures"]).name == "x1"


@pytest.mark.parametrize("scales", [[], [1, 1], [3], [True], [float('nan')], [float('inf')]])
def test_invalid_cohort_is_rejected(tmp_path, scales):
    with pytest.raises(ValueError, match="Choose unique scales"):
        pipeline.run_experiment(tmp_path, scales=scales, dry_run=True)


def test_subset_pipeline_finishes_after_its_own_plots(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "authenticate_dataset", lambda _: ({}, {}, {"test": "fingerprint"}))
    calls = []

    class Process:
        def __init__(self, command, **kwargs):
            self.pid = 1000 + len(calls)
            calls.append(command)

        def wait(self):
            return 0

    monkeypatch.setattr(pipeline.subprocess, "Popen", Process)
    result = pipeline.run_experiment(tmp_path, scales=[1])
    assert result["status"] == "complete" and result["models"] == 10
    assert len(calls) == 7
    assert [stage["name"] for stage in result["stages"]][-1] == "inversion_figure"
    assert not (tmp_path / "experiment").exists()
    protocol = json.loads((tmp_path / "experiment_x1/protocol.json").read_text())["protocol"]
    assert protocol["selected_scales"] == [1]
    assert protocol["config"]["scales"] == [.25, .5, 1, 2]
    assert {"optimize_risk.py", "data_utility.py"}.issubset(protocol["source_sha256"])
    assert not {"inverse.py", "newton_cg.py", "surrogate_inverse.py", "completed_results.py",
                "scale_utility.py"}.intersection(protocol["source_sha256"])


@pytest.mark.parametrize("failure_stage", [None, 2])
def test_stage_failure_is_persisted_and_stops_dependent_work(tmp_path, monkeypatch, failure_stage):
    monkeypatch.setattr(pipeline, "authenticate_dataset", lambda _: ({}, {}, {"test": "fingerprint"}))
    calls = []

    class Process:
        def __init__(self, command, **kwargs):
            self.index = len(calls)
            self.pid = 1000 + self.index
            calls.append(command)

        def wait(self):
            return 7 if self.index == failure_stage else 0

    monkeypatch.setattr(pipeline.subprocess, "Popen", Process)
    if failure_stage is None:
        result = pipeline.run_experiment(tmp_path)
        assert result["status"] == "complete"
        assert len(calls) == 7
    else:
        with pytest.raises(RuntimeError, match="exited with code 7"):
            pipeline.run_experiment(tmp_path)
        assert len(calls) == failure_stage + 1
    status = json.loads((tmp_path / "experiment_x0.25_x0.5_x1_x2/status.json").read_text())
    assert status["status"] == ("complete" if failure_stage is None else "failed")
    assert status["stages"][-1]["returncode"] == (0 if failure_stage is None else 7)


def half_config(tmp_path):
    config = json.loads(pipeline.DEFAULT_CONFIG.read_text())
    config["scales"] = [0.5]
    path = tmp_path / "half.json"
    path.write_text(json.dumps(config))
    return path


def test_half_only_training_then_comparison_reads_existing_x1(tmp_path):
    result = pipeline.run_experiment(tmp_path / "data", half_config(tmp_path),
        scales=[0.5], compare_with_scales=[1.0], dry_run=True)
    assert result["models"] == 10 and result["scales"] == [0.5]
    assert result["compare_with_scales"] == [1]
    assert Path(result["paths"]["experiment"]).name == "experiment_x0.5"
    assert Path(result["paths"]["comparison_evaluation"]).name == "ensemble_metrics_x0.5_x1.json"
    assert Path(result["paths"]["comparison_figures"]).name == "x0.5_vs_x1"
    stages = result["stages"]
    assert len(stages) == 9
    train = stages[0]["command"]
    assert train[train.index("--scale") + 1] == "0.5"
    search = stages[2]["command"]
    assert search[search.index("--scales") + 1:] == ["0.5"]
    assert stages[7]["name"] == "comparison_ensemble_evaluation"
    assert stages[7]["command"][-3:] == ["--scales", "0.5", "1"]
    plot = stages[8]["command"]
    assert Path(plot[plot.index("--results-dir") + 1]) == tmp_path / "data/optimize_risk_newton_cg_8starts"
    assert "--additional-surrogate-results-dir" in plot
    assert Path(plot[plot.index("--additional-surrogate-results-dir") + 1]).name == "optimization_map_x1_8starts"
    assert all("--allow-incomplete-training" not in stage["command"] for stage in stages)


def test_pipeline_rejects_comparison_overlap_and_unconfigured_half(tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        pipeline.run_experiment(tmp_path, scales=[1], compare_with_scales=[1], dry_run=True)
    config = json.loads(pipeline.DEFAULT_CONFIG.read_text())
    config["scales"] = [1]
    path = tmp_path / "x1_only.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="configured scales"):
        pipeline.run_experiment(tmp_path, config=path, scales=[0.5], dry_run=True)


def test_custom_subset_directory_reaches_training_and_both_evaluations(tmp_path):
    subsets = tmp_path / "materialized_splits"
    result = pipeline.run_experiment(tmp_path / "data", half_config(tmp_path),
        scales=[.5], compare_with_scales=[1], subsets_dir=subsets, dry_run=True)
    for stage in result["stages"]:
        command = stage["command"]
        if any(module in command for module in ("script.NRD.train_fno", "script.NRD.evaluate_ensembles")):
            assert Path(command[command.index("--subsets-dir") + 1]) == subsets
    assert Path(result["paths"]["subsets"]) == subsets
    assert not subsets.exists()


def test_missing_completed_baseline_stops_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "authenticate_dataset", lambda _: ({}, {}, {"test": "fingerprint"}))
    def missing(*args):
        raise FileNotFoundError("No completed x1 baseline")
    monkeypatch.setattr(pipeline, "comparison_sources", missing)
    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda *a, **k: pytest.fail("Training must not start"))
    with pytest.raises(FileNotFoundError, match="completed x1"):
        pipeline.run_experiment(tmp_path, half_config(tmp_path), scales=[0.5], compare_with_scales=[1])
    assert not (tmp_path / "experiment_x0.5").exists()


def test_baseline_changes_stop_following_stages(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "authenticate_dataset", lambda _: ({}, {}, {"test": "fingerprint"}))
    baseline = tmp_path / "baseline.json"
    baseline.write_text('{}')
    monkeypatch.setattr(pipeline, "comparison_sources", lambda *args: {str(baseline): pipeline.file_sha256(baseline)})
    calls = []

    class Process:
        def __init__(self, command, **kwargs):
            self.pid = 1
            calls.append(command)
        def wait(self):
            baseline.write_text('{"changed":true}')
            return 0

    monkeypatch.setattr(pipeline.subprocess, "Popen", Process)
    with pytest.raises(ValueError, match="baseline changed"):
        pipeline.run_experiment(tmp_path, half_config(tmp_path), scales=[0.5], compare_with_scales=[1])
    assert len(calls) == 1
    status = json.loads((tmp_path / "experiment_x0.5/status.json").read_text())
    assert status["status"] == "failed"


def test_quarter_pipeline_only_trains_and_optimizes_new_scale_then_compares_three_baselines(tmp_path):
    config = json.loads(pipeline.DEFAULT_CONFIG.read_text())
    config["scales"] = [.25]
    path = tmp_path / "quarter.json"
    path.write_text(json.dumps(config))
    root = tmp_path / "data"
    result = pipeline.run_experiment(root, path, scales=[.25], compare_with_scales=[2., .5, 1.], dry_run=True)
    assert not root.exists()
    assert result["models"] == 10 and result["epochs_per_model"] == 500
    assert result["scales"] == [.25] and result["compare_with_scales"] == [.5, 1, 2]
    assert Path(result["paths"]["experiment"]).name == "experiment_x0.25"
    assert Path(result["paths"]["evaluation"]).name == "ensemble_metrics_x0.25.json"
    assert Path(result["paths"]["optimization"]).name == "optimization_map_x0.25_8starts"
    assert Path(result["paths"]["comparison_evaluation"]).name == "ensemble_metrics_x0.25_x0.5_x1_x2.json"
    assert Path(result["paths"]["comparison_figures"]).name == "x0.25_vs_x0.5_vs_x1_vs_x2"
    stages = result["stages"]
    assert len(stages) == 9
    training = [stage["command"] for stage in stages if "script.NRD.train_fno" in stage["command"]]
    searches = [stage["command"] for stage in stages if "search" in stage["command"]]
    assert len(training) == len(searches) == 1
    assert training[0][training[0].index("--scale") + 1] == "0.25"
    assert searches[0][searches[0].index("--scales") + 1:] == ["0.25"]
    for stage in stages[-2:]:
        assert stage["command"][-5:] == ["--scales", "0.25", "0.5", "1", "2"]
    plot = stages[-1]["command"]
    extra = [Path(plot[index + 1]).name for index, arg in enumerate(plot)
             if arg == "--additional-surrogate-results-dir"]
    assert extra == ["optimization_map_x0.5_8starts", "optimization_map_x1_8starts", "optimization_map_x2_8starts"]
    assert all("--allow-incomplete-training" not in stage["command"] for stage in stages)
