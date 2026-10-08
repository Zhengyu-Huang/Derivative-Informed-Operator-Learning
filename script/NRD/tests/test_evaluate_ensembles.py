import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from script.NRD import evaluate_ensembles as evaluation
from script.NRD.data_utility import atomic_write_json, canonical_hash, file_sha256, scale_label
from script.NRD.train_utility import FEML2, PhysicalFNO2d
from src.fno2d import FNO2d


def checkpoint_run(root, seed, arm, fingerprint, *, epochs=2, training_forward_labels=3, scale=1):
    torch.manual_seed(seed)
    core = FNO2d(modes_x=2, modes_y=2, width=2, layers=1, padding=1, projection_width=3)
    normalization = {"input_mean": .2, "input_scale": .8, "output_mean": .1, "output_scale": 1.2}
    model = PhysicalFNO2d(core, normalization)
    normalization = model.normalization
    protocol = {"schema_version": 1, "kind": "NRD_FNO_training", "scale": scale, "arm": arm,
                "seed": seed, "epochs": epochs, "dataset_fingerprint": fingerprint,
                "training_config": {"test": True, "base_diol_triples": int(training_forward_labels / (3 * scale)),
                                    "scales": [scale], "model": core.config(), "dtype": "float32",
                                    "validation_triples": 512 if epochs == 500 else 2,
                                    "test_triples": 64 if epochs == 500 else 2,
                                    "batch_triples": 1, "batch_points": 3},
                "normalization": normalization, "steps_per_epoch": training_forward_labels // 3,
                "training_samples": training_forward_labels // 3 if arm == "diol" else training_forward_labels,
                "training_forward_labels": training_forward_labels}
    directory = root / f"x{scale_label(scale)}" / arm / f"seed{seed}"
    directory.mkdir(parents=True)
    checkpoint = {"schema_version": 1, "kind": "NRD_FNO2d", "model_config": core.config(),
                  "normalization": normalization, "model_state": model.state_dict(),
                  "protocol": protocol, "protocol_hash": canonical_hash(protocol), "epoch": 1, "validation": {"total": .5}}
    torch.save(checkpoint, directory / "best.pt")
    atomic_write_json(directory / "protocol.json", {"protocol": protocol, "protocol_hash": checkpoint["protocol_hash"]})
    metrics = {"status": "complete", "completed_epochs": epochs, "epochs": epochs,
               "best_epoch": 1, "best_validation_total": .5,
               "best_checkpoint": "best.pt", "best_checkpoint_sha256": file_sha256(directory / "best.pt"),
               "protocol_hash": checkpoint["protocol_hash"]}
    atomic_write_json(directory / "metrics.json", metrics)
    atomic_write_json(directory / "history.json", [{"epoch": epoch, "train_total": 1., "validation_total": .5 + (epoch - 1) / epochs}
                                                 for epoch in range(1, epochs + 1)])
    return model, directory


def fake_metrics():
    return {"test_metrics": {key: value for key, value in zip(evaluation.METRIC_KEYS, (.1, .2))},
            "test_member_prediction_std": {key: value for key, value in zip(evaluation.METRIC_KEYS, (.03, .04))}}


def mock_subset_binding(monkeypatch, *, base=1024, heldout=(512, 64)):
    def bind(root, plan, scales, fingerprint):
        normalization = {key: float(np.float32(value)) for key, value in
                         {"input_mean": .2, "input_scale": .8, "output_mean": .1, "output_scale": 1.2}.items()}
        bindings = {(scale, arm): {"source_fingerprint": fingerprint, "normalization": normalization,
                    "training_samples": int(base * scale * (1 if arm == "diol" else 3)),
                    "training_forward_labels": int(3 * base * scale), "base_diol_triples": base,
                    "validation_triples": heldout[0], "test_triples": heldout[1]}
                    for scale in scales for arm in evaluation.ARMS}
        return bindings, {f"x{scale_label(scale)}/{arm}/test.npz": "a" * 64
                          for scale in scales for arm in evaluation.ARMS}
    monkeypatch.setattr(evaluation, "_authenticate_materialized_groups", bind)


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    mock_subset_binding(monkeypatch, base=1, heldout=(2, 2))
    fingerprint = {"protocol_hash": "test-protocol", "protocol_sha256": "protocol-bytes", "manifest_sha256": "manifest-bytes"}
    for arm in evaluation.ARMS:
        for seed in evaluation.SEEDS:
            checkpoint_run(tmp_path, seed, arm, fingerprint)
    return tmp_path, fingerprint


def test_physical_mean_is_formed_before_state_or_jvp_error():
    class Scale(nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.register_buffer("scale", torch.tensor(scale, dtype=torch.float64))
        def forward(self, x):
            return self.scale * x
    models = [Scale(value) for value in (0., 0., 1., 2., 2.)]
    ensemble = evaluation.PhysicalEnsemble(models)
    fields = torch.randn(2, 3, 5, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(78))
    result = evaluation.evaluate_ensemble(ensemble, fields, fields, FEML2(5), beta=.1)
    assert all(value < 1e-15 for value in result["test_metrics"].values())
    # Each nodal sample std is |input| here. The consistent FE mass matrix
    # makes norm(abs(input)) different from norm(input) on sign-changing data.
    metric = FEML2(5)
    for key, targets in zip(evaluation.METRIC_KEYS, (fields.flatten(0, 1), (fields[:, 2] - fields[:, 1]) / .1)):
        expected = float((metric.norm(targets.abs()) / metric.norm(targets)).mean())
        assert result["test_member_prediction_std"][key] == pytest.approx(expected)
        assert expected > 1.05
    assert set(result) == {"test_metrics", "test_member_prediction_std"}
    assert all(set(value) == set(evaluation.METRIC_KEYS) for value in result.values())


def test_authenticated_smoke_evaluation_and_physical_predictions(inventory, tmp_path, monkeypatch):
    root, fingerprint = inventory
    rng = np.random.default_rng(62)
    fields = rng.standard_normal((2, 3, 5, 5)).astype(np.float32)
    states = rng.standard_normal((2, 3, 5, 5)).astype(np.float32)
    config = {"data": {"triple_dataset": {"test_time": .005}}}
    monkeypatch.setattr(evaluation, "authenticate_subsets", lambda *a, **k:
                        ({"fixture": True, "plan_hash": "f" * 64}, config, fingerprint))
    monkeypatch.setattr(evaluation, "load_subset_arrays", lambda *a: (fields, states))
    output = tmp_path / "smoke_metrics.json"
    report = evaluation.run_evaluation(tmp_path, root, output, device="cpu", scales=(1,), allow_incomplete_training=True)
    assert report["mode"] == "smoke" and report["checkpoint_count"] == 10 and report["pde_solves"] == 0
    assert report["test"]["endpoint_count"] == 6 and len(report["results"]) == 2
    assert report["schema_version"] == 2 and report["definition"]["member_std_denominator"] == 4
    assert all(set(row["test_metrics"]) == set(evaluation.METRIC_KEYS)
               and set(row["test_member_prediction_std"]) == set(evaluation.METRIC_KEYS)
               and "metrics" not in row for row in report["results"])
    assert json.loads(output.read_text()) == report
    ensemble, records = evaluation.load_ensemble_members(root, 1, "diol", dataset_fingerprint=fingerprint,
                                                          allow_incomplete_training=True)
    assert len(records) == 5 and all("history_sha256" in row for row in records)
    value = torch.as_tensor(fields[:, 0])
    torch.testing.assert_close(ensemble(value), torch.stack([m(value) for m in ensemble.members]).mean(0), rtol=2e-6, atol=1e-7)


def test_default_formal_evaluation_still_requires_all_forty_and_subset_only_requests_its_cohort(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing required training"):
        evaluation.run_evaluation(tmp_path, device="cpu")
    assert not (tmp_path / "ensemble_metrics.json").exists()
    assert not (tmp_path / "training_cache").exists()
    with pytest.raises(FileNotFoundError, match="Missing required training") as error:
        evaluation.run_evaluation(tmp_path, device="cpu", scales=(1,))
    assert "x1" in str(error.value) and "x2" not in str(error.value)
    assert not (tmp_path / "ensemble_metrics_x1.json").exists()


@pytest.mark.parametrize("scale,budget", [(1.0, 3072), (.5, 1536), (.25, 768)])
def test_formal_cohort_keeps_500_epochs_five_seeds_and_actual_labels(tmp_path, monkeypatch, scale, budget):
    mock_subset_binding(monkeypatch)
    fingerprint = {"protocol_hash": "formal-fixture", "protocol_sha256": "protocol", "manifest_sha256": "manifest"}
    training_root = tmp_path / "training"
    for arm in evaluation.ARMS:
        for seed in evaluation.SEEDS:
            checkpoint_run(training_root, seed, arm, fingerprint, epochs=500, training_forward_labels=budget, scale=scale)
    fields = np.zeros((64, 3, 65, 65), dtype=np.float32)
    config = {"data": {"triple_dataset": {"test_time": .005}}}
    monkeypatch.setattr(evaluation, "authenticate_subsets", lambda *a, **k:
                        ({"fixture": True, "plan_hash": "f" * 64}, config, fingerprint))
    monkeypatch.setattr(evaluation, "load_subset_arrays", lambda *a: (fields, fields))
    def evaluated(model, *args, **kwargs):
        assert next(model.parameters()).device.type == "cpu"
        return fake_metrics()
    monkeypatch.setattr(evaluation, "evaluate_ensemble", evaluated)
    report = evaluation.run_evaluation(tmp_path, training_root, device="cpu", scales=(scale,))
    assert report["mode"] == "formal" and report["scales"] == [scale] and report["checkpoint_count"] == 10
    assert all(row["training_forward_labels"] == budget for row in report["results"])
    assert all(member["training_samples"] == (budget // 3 if row["arm"] == "diol" else budget)
               for row in report["results"] for member in row["members"])
    assert all(member["epochs"] == 500 for row in report["results"] for member in row["members"])
    assert (tmp_path / f"ensemble_metrics_x{scale_label(scale)}.json").is_file()
    assert not (tmp_path / "ensemble_metrics_x1.0.json").exists()
    assert "data_utility.py" in report["code_sha256"] and "scale_utility.py" not in report["code_sha256"]
    assert not (tmp_path / "ensemble_metrics.json").exists()
    with pytest.raises(ValueError, match="cohort output"):
        evaluation.run_evaluation(tmp_path, training_root, tmp_path / "ensemble_metrics.json", device="cpu", scales=(1,))
    with pytest.raises(ValueError, match="frozen training seeds"):
        evaluation.run_evaluation(tmp_path, training_root, device="cpu", scales=(1,), seeds=(1, 2, 3, 4, 5))
    destination = tmp_path / "different_cohort.json"
    atomic_write_json(destination, {"mode": "formal", "scales": [2]})
    with pytest.raises(ValueError, match="different mode or scale cohort"):
        evaluation.run_evaluation(tmp_path, training_root, destination, device="cpu", scales=(1,))


@pytest.mark.parametrize("scales", [(.5, 1), (.25, .5, 1, 2)])
def test_joint_evaluation_keeps_old_report_and_rejects_wrong_budget(tmp_path, monkeypatch, scales):
    mock_subset_binding(monkeypatch)
    fingerprint = {"protocol_hash": "shared-test"}
    for scale in scales:
        for arm in evaluation.ARMS:
            for seed in evaluation.SEEDS:
                checkpoint_run(tmp_path / "training", seed, arm, fingerprint, scale=scale,
                               epochs=500, training_forward_labels=int(3072 * scale))
    fields = np.zeros((64, 3, 65, 65), dtype=np.float32)
    monkeypatch.setattr(evaluation, "authenticate_subsets", lambda *a, **k:
                        ({"fixture": True, "plan_hash": "f" * 64},
                         {"data": {"triple_dataset": {"test_time": .005}}}, fingerprint))
    monkeypatch.setattr(evaluation, "load_subset_arrays", lambda *a: (fields, fields))
    monkeypatch.setattr(evaluation, "evaluate_ensemble", lambda *a, **k:
                        fake_metrics())
    previous = tmp_path / "ensemble_metrics_x1.json"
    atomic_write_json(previous, {"mode": "formal", "scales": [1], "sentinel": "unchanged"})
    digest = file_sha256(previous)
    report = evaluation.run_evaluation(tmp_path, device="cpu", scales=tuple(float(s) for s in scales))
    assert report["scales"] == list(scales)
    assert isinstance(report["scales"][list(scales).index(1)], int)
    assert report["checkpoint_count"] == 10 * len(scales) and report["test"]["endpoint_count"] == 192
    cohort = "_".join(f"x{scale_label(s)}" for s in scales)
    filename = "ensemble_metrics.json" if set(scales) == set(evaluation.SCALES) else f"ensemble_metrics_{cohort}.json"
    assert (tmp_path / filename).is_file()
    assert {row["training_forward_labels"] for row in report["results"]} == {int(3072 * s) for s in scales}
    assert file_sha256(previous) == digest
    with pytest.raises(ValueError, match="different mode or scale cohort"):
        evaluation.run_evaluation(tmp_path, output_path=previous, device="cpu", scales=scales)
    bad = tmp_path / "bad-training"
    for seed in evaluation.SEEDS:
        checkpoint_run(bad, seed, "diol", fingerprint, scale=scales[0], epochs=500, training_forward_labels=3072)
    with pytest.raises(ValueError, match="budget mismatch"):
        evaluation.load_ensemble_members(bad, scales[0], "diol", dataset_fingerprint=fingerprint)


def test_in_progress_or_short_training_cannot_be_formal(inventory):
    root, fingerprint = inventory
    with pytest.raises(ValueError, match="required epoch"):
        evaluation.load_ensemble_members(root, 1, "output", dataset_fingerprint=fingerprint)
    path = root / "x1/output" / f"seed{evaluation.SEEDS[0]}" / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["status"] = "training"
    atomic_write_json(path, metrics)
    with pytest.raises(ValueError, match="not complete"):
        evaluation.load_ensemble_members(root, 1, "output", dataset_fingerprint=fingerprint, allow_incomplete_training=True)


def test_checkpoint_corruption_or_dataset_mismatch_is_rejected(inventory):
    root, fingerprint = inventory
    wrong = copy.deepcopy(fingerprint)
    wrong["protocol_hash"] = "different"
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        evaluation.load_ensemble_members(root, 1, "diol", dataset_fingerprint=wrong, allow_incomplete_training=True)
    path = root / "x1/diol" / f"seed{evaluation.SEEDS[0]}" / "best.pt"
    with path.open("ab") as stream:
        stream.write(b"damaged")
    with pytest.raises(ValueError, match="checksum mismatch"):
        evaluation.load_ensemble_members(root, 1, "diol", dataset_fingerprint=fingerprint, allow_incomplete_training=True)


def test_explicit_subset_root_is_authenticated_and_only_shared_test_arrays_are_read(inventory, tmp_path, monkeypatch):
    training_root, fingerprint = inventory
    subsets = tmp_path / "custom_subsets"
    reads = []
    plan = {"test_fixture": "explicit_materialized_data", "plan_hash": "f" * 64}
    def authenticate(path, **kwargs):
        assert path == subsets.resolve() and kwargs["data_dir"] == tmp_path.resolve()
        assert kwargs["scales"] == (1,)
        return plan, {"data": {"triple_dataset": {"test_time": .005}}}, fingerprint
    def arrays(path, scale, arm, split):
        reads.append((path, scale, arm, split))
        assert split == "test"
        values = np.ones((2, 3, 5, 5), dtype=np.float32)
        return values, values
    monkeypatch.setattr(evaluation, "authenticate_subsets", authenticate)
    monkeypatch.setattr(evaluation, "load_subset_arrays", arrays)
    monkeypatch.setattr(evaluation, "evaluate_ensemble", lambda *a, **k:
                        fake_metrics())
    report = evaluation.run_evaluation(tmp_path, training_root, tmp_path / "explicit_smoke.json",
                                       device="cpu", scales=[1], subsets_dir=subsets, allow_incomplete_training=True)
    assert reads == [(subsets.resolve(), 1, "diol", "test")]
    assert report["subsets"]["directory"] == str(subsets.resolve())
    assert report["subsets"]["plan_hash"] == plan["plan_hash"]
    assert len(report["subsets"]["test_files_sha256"]) == 2
    assert report["subsets"]["plan_hash"] != canonical_hash(plan)
    assert report["dataset_fingerprint"] == fingerprint


def test_evaluation_does_not_create_missing_subsets_or_fall_back_to_cache(inventory, tmp_path):
    training_root, _ = inventory
    output = tmp_path / "missing_subset_report.json"
    with pytest.raises(FileNotFoundError):
        evaluation.run_evaluation(tmp_path, training_root, output, device="cpu", scales=[1], allow_incomplete_training=True)
    assert not (tmp_path / "subsets").exists() and not (tmp_path / "training_cache").exists() and not output.exists()


def rewrite_member_training_config(directory, change):
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    change(checkpoint["protocol"]["training_config"])
    checkpoint["protocol_hash"] = canonical_hash(checkpoint["protocol"])
    torch.save(checkpoint, directory / "best.pt")
    atomic_write_json(directory / "protocol.json", {"protocol": checkpoint["protocol"], "protocol_hash": checkpoint["protocol_hash"]})
    metrics = json.loads((directory / "metrics.json").read_text())
    metrics.update(protocol_hash=checkpoint["protocol_hash"], best_checkpoint_sha256=file_sha256(directory / "best.pt"))
    atomic_write_json(directory / "metrics.json", metrics)


def test_mixed_completed_seed_schedules_preserve_same_actual_training(inventory):
    root, fingerprint = inventory
    directory = root / "x1/diol" / f"seed{evaluation.SEEDS[-1]}"
    rewrite_member_training_config(directory, lambda config: config.update(scales=[.25, .5, 1, 2]))
    snapshot = {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    ensemble, members = evaluation.load_ensemble_members(root, 1, "diol", dataset_fingerprint=fingerprint,
                                                         allow_incomplete_training=True)
    assert len(ensemble.members) == len(members) == 5
    assert snapshot == {path: Path(path).read_bytes() for path in snapshot}


@pytest.mark.parametrize("change", ["missing_actual_scale", "network", "optimizer"])
def test_ensemble_schedule_exception_does_not_allow_scientific_changes(inventory, change):
    root, fingerprint = inventory
    directory = root / "x1/diol" / f"seed{evaluation.SEEDS[-1]}"
    def alter(config):
        if change == "missing_actual_scale":
            config["scales"] = [.25, .5]
        elif change == "network":
            config["model"] = {"width": 128}
        else:
            config["optimizer"] = {"base_lr": .5}
    rewrite_member_training_config(directory, alter)
    with pytest.raises(ValueError, match="actual scale|different training configurations|architecture"):
        evaluation.load_ensemble_members(root, 1, "diol", dataset_fingerprint=fingerprint, allow_incomplete_training=True)


@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_predictive_spread_uses_five_physical_fields_ddof_one_without_standard_error(batch_size):
    class Scale(nn.Module):
        def __init__(self, coefficient):
            super().__init__()
            self.register_buffer("coefficient", torch.tensor(coefficient, dtype=torch.float64))
        def forward(self, value):
            return self.coefficient * value
    coefficients = (-1., 0., 1., 2., 3.)
    fields = torch.arange(1., 1 + 4*3*4*4, dtype=torch.float64).reshape(4, 3, 4, 4)
    ensemble = evaluation.PhysicalEnsemble([Scale(c) for c in coefficients])
    result = evaluation.evaluate_ensemble(ensemble, fields, fields, FEML2(4), .1, batch_size=batch_size)
    for key in evaluation.METRIC_KEYS:
        assert result["test_metrics"][key] == pytest.approx(0., abs=1e-14)
        assert result["test_member_prediction_std"][key] == pytest.approx(np.sqrt(2.5))
    # Equal members can have substantial bias with exactly zero disagreement.
    same = evaluation.PhysicalEnsemble([Scale(2.) for _ in coefficients])
    biased = evaluation.evaluate_ensemble(same, fields, fields, FEML2(4), .1, batch_size=batch_size)
    assert set(biased["test_member_prediction_std"].values()) == {0.}
    assert all(value == pytest.approx(1.) for value in biased["test_metrics"].values())


def test_evaluation_uses_every_endpoint_and_center_with_equal_sample_weights():
    class Square(nn.Module):
        def forward(self, value):
            return value.square()
    fields = torch.arange(1., 1 + 2*3*3*3, dtype=torch.float64).reshape(2, 3, 3, 3) / 30
    states = fields + .4
    metric, beta = FEML2(3), .1
    model = evaluation.PhysicalEnsemble([Square() for _ in range(5)])
    result = evaluation.evaluate_ensemble(model, fields, states, metric, beta, batch_size=1)
    point_reference = states.flatten(0, 1)
    state_error = metric.relative_values(fields.flatten(0, 1).square(), point_reference).mean()
    direction = (fields[:, 2] - fields[:, 1]) / beta
    jvp_reference = (states[:, 2] - states[:, 1]) / beta
    jvp_error = metric.relative_values(2 * fields[:, 0] * direction, jvp_reference).mean()
    assert result["test_metrics"][evaluation.METRIC_KEYS[0]] == pytest.approx(float(state_error))
    assert result["test_metrics"][evaluation.METRIC_KEYS[1]] == pytest.approx(float(jvp_error))


@pytest.mark.parametrize("change", ["protocol_file", "missing_protocol", "history", "best_epoch", "normalization"])
def test_own_protocol_history_and_normalization_are_authenticated(inventory, change):
    root, fingerprint = inventory
    directory = root / "x1/diol" / f"seed{evaluation.SEEDS[0]}"
    if change == "protocol_file":
        saved = json.loads((directory / "protocol.json").read_text())
        saved["protocol"]["seed"] += 1
        saved["protocol_hash"] = canonical_hash(saved["protocol"])
        atomic_write_json(directory / "protocol.json", saved)
    elif change == "missing_protocol":
        (directory / "protocol.json").unlink()
    elif change == "history":
        atomic_write_json(directory / "history.json", [{"epoch": 1, "validation_total": .5}])
    elif change == "best_epoch":
        saved = json.loads((directory / "metrics.json").read_text())
        saved["best_epoch"] = 2
        atomic_write_json(directory / "metrics.json", saved)
    else:
        saved = torch.load(directory / "best.pt", weights_only=True)
        saved["protocol"]["normalization"]["input_mean"] += 1
        saved["protocol_hash"] = canonical_hash(saved["protocol"])
        torch.save(saved, directory / "best.pt")
        atomic_write_json(directory / "protocol.json", {"protocol": saved["protocol"], "protocol_hash": saved["protocol_hash"]})
        metrics = json.loads((directory / "metrics.json").read_text())
        metrics.update(protocol_hash=saved["protocol_hash"], best_checkpoint_sha256=file_sha256(directory / "best.pt"))
        atomic_write_json(directory / "metrics.json", metrics)
    with pytest.raises((ValueError, FileNotFoundError), match="protocol|history|normalization|inputs"):
        evaluation.load_ensemble_members(root, 1, "diol", dataset_fingerprint=fingerprint, allow_incomplete_training=True)


@pytest.mark.parametrize("change", [None, "normalization", "count", "heldout", "steps"])
def test_historical_checkpoints_bind_to_materialized_training_evidence(inventory, change):
    root, fingerprint = inventory
    bindings, _ = evaluation._authenticate_materialized_groups(root, {}, (1,), fingerprint)
    binding = bindings[(1, "diol")]
    before = {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    if change == "normalization":
        binding["normalization"]["input_mean"] += .01
    elif change == "count":
        binding["training_samples"] += 1
    elif change == "heldout":
        binding["test_triples"] += 1
    elif change == "steps":
        directory = root / "x1/diol" / f"seed{evaluation.SEEDS[0]}"
        rewrite_member_training_config(directory, lambda cfg: cfg.update(batch_triples=2))
    if change is None:
        _, members = evaluation.load_ensemble_members(root, 1, "diol", dataset_fingerprint=fingerprint,
                                                       allow_incomplete_training=True, subset_binding=binding)
        assert all(member["subset_binding"] == binding for member in members)
        assert before == {path: Path(path).read_bytes() for path in before}
    else:
        with pytest.raises(ValueError, match="training subset|step count"):
            evaluation.load_ensemble_members(root, 1, "diol", dataset_fingerprint=fingerprint,
                                             allow_incomplete_training=True, subset_binding=binding)


def export_fixture(tmp_path, monkeypatch):
    from script.NRD.data_utility import atomic_write_npz
    rng = np.random.default_rng(51)
    triples = rng.normal(size=(24, 3, 3, 3)).astype(np.float32)
    def arrays(fields):
        return {"log_diffusivity": fields, "state": 2 * fields + .3,
                "ids": np.arange(len(fields), dtype=np.int64)}
    source = {"diol": arrays(triples[:8]), "centers": arrays(triples[:, 0]),
              "validation": arrays(triples[8:10]), "test": arrays(triples[10:12])}
    spec = {"source_fingerprint": {"protocol_hash": "historical-source"}, "base_diol_triples": 4,
            "validation_triples": 2, "test_triples": 2,
            "counts": {scale_label(s): {"diol_triples": int(4*s), "output_centers": int(12*s)}
                       for s in evaluation.SCALES}}
    plan = {"plan_hash": "c"*64, "specification": spec, "files": {}}
    shared = {}
    for scale in evaluation.SCALES:
        for arm in evaluation.ARMS:
            prefix = f"x{scale_label(scale)}/{arm}"
            for split in ("train", "validation", "test"):
                relative = f"{prefix}/{split}.npz"
                wanted = evaluation._subset_expected_arrays(source, spec, scale_label(scale), arm, split)
                if split in shared:
                    (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
                    (tmp_path / relative).write_bytes(shared[split])
                else:
                    atomic_write_npz(tmp_path / relative, **wanted)
                    if split != "train":
                        shared[split] = (tmp_path / relative).read_bytes()
                plan["files"][relative] = {"sha256": file_sha256(tmp_path / relative)}
            relative = f"{prefix}/config.json"
            configuration = {"training_samples": int(scale * (4 if arm == "diol" else 12)),
                             "training_forward_labels": int(12 * scale), "validation_triples": 2, "test_triples": 2}
            atomic_write_json(tmp_path / relative, configuration)
            plan["files"][relative] = {"sha256": file_sha256(tmp_path / relative)}
    monkeypatch.setattr(evaluation, "_read_subset_sources", lambda actual: source)
    def load_arrays(root, scale, arm, split):
        with np.load(root / f"x{scale_label(scale)}/{arm}/{split}.npz") as saved:
            return saved["log_diffusivity"], saved["state"]
    monkeypatch.setattr(evaluation, "load_subset_arrays", load_arrays)
    return plan, source


def test_eight_subsets_are_bound_to_source_prefixes_and_share_one_test_hash(tmp_path, monkeypatch):
    plan, source = export_fixture(tmp_path, monkeypatch)
    bindings, hashes = evaluation._authenticate_materialized_groups(
        tmp_path, plan, evaluation.SCALES, plan["specification"]["source_fingerprint"])
    assert len(bindings) == len(hashes) == 8 and len(set(hashes.values())) == 1
    for (scale, arm), binding in bindings.items():
        assert binding["binding_method"] == "verified_historical_source_prefix"
        assert binding["checkpoint_recorded_materialized_file_hashes"] is False
        assert binding["training_forward_labels"] == int(12 * scale)
        selected = source["diol" if arm == "diol" else "centers"]
        n = binding["training_samples"]
        expected = evaluation.normalization_statistics(selected["log_diffusivity"][:n], selected["state"][:n])
        assert binding["normalization"] == {key: float(np.float32(value)) for key, value in expected.items()}
        assert binding["config_sha256"] == file_sha256(tmp_path / binding["config_file"])


def test_rehashed_reordered_export_cannot_claim_historical_source_binding(tmp_path, monkeypatch):
    from script.NRD.data_utility import atomic_write_npz
    plan, _ = export_fixture(tmp_path, monkeypatch)
    relative = "x1/diol/train.npz"
    with np.load(tmp_path / relative) as saved:
        arrays = {key: saved[key] for key in saved.files}
    for key in ("log_diffusivity", "state"):
        arrays[key] = arrays[key][::-1].copy()
    atomic_write_npz(tmp_path / relative, **arrays)
    plan["files"][relative]["sha256"] = file_sha256(tmp_path / relative)
    with pytest.raises(ValueError, match="authenticated source prefix"):
        evaluation._authenticate_materialized_groups(
            tmp_path, plan, evaluation.SCALES, plan["specification"]["source_fingerprint"])
