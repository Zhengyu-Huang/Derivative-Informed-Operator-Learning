import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from script.NRD import evaluate_ensembles as evaluation
from script.NRD.data_utility import (
    MAIN_NAME, PROTOCOL, atomic_write_json, canonical_hash, file_sha256, scale_label,
)
from script.NRD.train_utility import FEML2, PhysicalFNO2d, centered_references, NORMALIZED_DATASET_CONTRACT
from src.fno2d import FNO2d


REFERENCE_LOSS = {"linearization_point": "gaussian_reference", "algorithm_version": "gaussian_reference_v2",
                  "derivative": "mean_per_edge_relative_FE_L2_of_gaussian_reference_JVP_vs_state_difference"}


def checkpoint_run(root, seed, arm, fingerprint, *, epochs=2, training_forward_labels=3, scale=1,
                   group_size=3):
    torch.manual_seed(seed)
    core = FNO2d(modes_x=2, modes_y=2, width=2, layers=1, padding=1, projection_width=3)
    normalization = {"input_mean": .2, "input_scale": .8, "output_mean": .1, "output_scale": 1.2}
    model = PhysicalFNO2d(core, normalization)
    normalization = model.normalization
    protocol = {"schema_version": 1, "kind": "NRD_FNO_training", "scale": scale, "arm": arm,
                "seed": seed, "epochs": epochs, "dataset_fingerprint": fingerprint,
                "training_config": {"test": True, "loss": REFERENCE_LOSS.copy(), "base_diol_triples": int(training_forward_labels / (group_size * scale)),
                                    "scales": [scale], "model": core.config(), "dtype": "float32",
                                    "validation_triples": 1536 // group_size if epochs == 500 else 2,
                                    "test_triples": 512 if epochs == 500 else 2,
                                    "batch_triples": 1, "batch_points": group_size},
                "normalization": normalization, "steps_per_epoch": training_forward_labels // group_size,
                "training_samples": training_forward_labels // group_size if arm == "diol" else training_forward_labels,
                "training_forward_labels": training_forward_labels}
    if group_size != 3:
        contract = dict(NORMALIZED_DATASET_CONTRACT, neighbors_per_center=group_size,
                        training_construction="OU_neighbors_without_base")
        protocol["training_config"].update(training_dataset_contract=contract,
                                           validation_output_triples=512 if epochs == 500 else 2)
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


def mock_subset_binding(monkeypatch, *, base=1024, heldout=(512, 512), group_size=3,
                        validation_output_triples=None):
    def bind(root, plan, scales, fingerprint):
        normalization = {key: float(np.float32(value)) for key, value in
                         {"input_mean": .2, "input_scale": .8, "output_mean": .1, "output_scale": 1.2}.items()}
        bindings = {(scale, arm): {"source_fingerprint": fingerprint, "normalization": normalization,
                    "training_samples": int(base * scale * (1 if arm == "diol" else group_size)),
                    "training_forward_labels": int(group_size * base * scale), "base_diol_triples": base,
                    "validation_triples": heldout[0], "test_triples": heldout[1]}
                    for scale in scales for arm in evaluation.ARMS}
        if validation_output_triples is not None:
            for binding in bindings.values():
                binding["validation_output_triples"] = validation_output_triples
        return bindings, {f"x{scale_label(scale)}/{arm}/test.npz": "a" * 64
                          for scale in scales for arm in evaluation.ARMS}
    monkeypatch.setattr(evaluation, "_authenticate_materialized_groups", bind)
    monkeypatch.setattr(evaluation, "load_test_references", lambda *args: None)


def formal_subset_plan(fingerprint, config, scales):
    """The authenticated plan records group counts, not just a plan hash."""
    group_size = config["data"].get("neighbors_per_center", 3)
    spec = {"source_fingerprint": fingerprint, "physical_config": config,
            "base_diol_triples": 3072 // group_size,
            "validation_triples": 1536 // group_size, "test_triples": 512,
            "counts": {scale_label(scale): {"diol_triples": int(3072 * scale) // group_size,
                                            "output_centers": int(3072 * scale)}
                       for scale in scales}}
    if group_size != 3:
        spec["validation_output_triples"] = 512
    return {"specification": spec, "plan_hash": "f" * 64}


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
    result = evaluation.evaluate_ensemble(ensemble, fields, fields, FEML2(5))
    assert all(value < 1e-15 for value in result["test_metrics"].values())
    # Each nodal sample std is |input| here. The consistent FE mass matrix
    # makes norm(abs(input)) different from norm(input) on sign-changing data.
    metric = FEML2(5)
    for key, targets in zip(evaluation.METRIC_KEYS, (fields[:,0], (fields[:, 2] - fields[:, 1]) / .1)):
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
    config = {"data": {"triple_dataset": {"heldout_protocol": PROTOCOL, "test_distance": .001}}}
    monkeypatch.setattr(evaluation, "authenticate_subsets", lambda *a, **k:
                        ({"fixture": True, "plan_hash": "f" * 64}, config, fingerprint))
    monkeypatch.setattr(evaluation, "load_subset_arrays", lambda *a: (fields, states))
    output = tmp_path / "smoke_metrics.json"
    report = evaluation.run_evaluation(tmp_path, root, output, device="cpu", scales=(1,), allow_incomplete_training=True)
    assert report["mode"] == "smoke" and report["checkpoint_count"] == 10 and report["pde_solves"] == 0
    assert report["test"]["endpoint_count"] == 2 and len(report["results"]) == 2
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
@pytest.mark.parametrize("group_size", [2, 3, 4])
def test_formal_cohort_keeps_500_epochs_five_seeds_and_actual_labels(tmp_path, monkeypatch, scale, budget, group_size):
    mock_subset_binding(monkeypatch, base=3072 // group_size, heldout=(1536 // group_size, 512),
                        group_size=group_size, validation_output_triples=512 if group_size != 3 else None)
    fingerprint = {"protocol_hash": "formal-fixture", "protocol_sha256": "protocol", "manifest_sha256": "manifest"}
    training_root = tmp_path / "training"
    for arm in evaluation.ARMS:
        for seed in evaluation.SEEDS:
            checkpoint_run(training_root, seed, arm, fingerprint, epochs=500, training_forward_labels=budget,
                           scale=scale, group_size=group_size)
    fields = np.zeros((512, 3, 65, 65), dtype=np.float32)
    config = {"data": {"neighbors_per_center": group_size,
                       "triple_dataset": {"heldout_protocol": PROTOCOL, "test_distance": .001}}}
    plan = formal_subset_plan(fingerprint, config, (scale,))
    monkeypatch.setattr(evaluation, "authenticate_subsets", lambda *a, **k:
                        (plan, config, fingerprint))
    monkeypatch.setattr(evaluation, "load_subset_arrays", lambda *a: (fields, fields))
    def evaluated(model, *args, **kwargs):
        assert next(model.parameters()).device.type == "cpu"
        return fake_metrics()
    monkeypatch.setattr(evaluation, "evaluate_ensemble", evaluated)
    report = evaluation.run_evaluation(tmp_path, training_root, device="cpu", scales=(scale,))
    assert report["mode"] == "formal" and report["scales"] == [scale] and report["checkpoint_count"] == 10
    assert all(row["training_forward_labels"] == budget for row in report["results"])
    assert all(member["training_samples"] == (budget // group_size if row["arm"] == "diol" else budget)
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


@pytest.mark.parametrize("group_size", [2, 4])
@pytest.mark.parametrize("damage", ["training", "diol_validation", "output_validation", "missing_output_count"])
def test_formal_variable_groups_reject_wrong_label_budgets_before_model_or_data_reads(
        tmp_path, monkeypatch, group_size, damage):
    fingerprint = {"protocol_hash": "wrong-budget-fixture"}
    config = {"data": {"neighbors_per_center": group_size,
                       "triple_dataset": {"heldout_protocol": PROTOCOL, "test_distance": .001}}}
    plan = formal_subset_plan(fingerprint, config, (1,))
    spec = plan["specification"]
    if damage == "training":
        spec["base_diol_triples"] = 1024  # The old M=3 group count is not the same label budget.
    elif damage == "diol_validation":
        spec["validation_triples"] = 512
    elif damage == "output_validation":
        spec["validation_output_triples"] = spec["validation_triples"]
    else:
        del spec["validation_output_triples"]
    training_root = tmp_path / "training"
    # Existence checks precede dataset authentication. Invalid budgets must be
    # rejected before any attempt to deserialize these deliberately empty files.
    for arm in evaluation.ARMS:
        for seed in evaluation.SEEDS:
            directory = training_root / "x1" / arm / f"seed{seed}"
            directory.mkdir(parents=True)
            for name in ("best.pt", "metrics.json", "protocol.json", "history.json"):
                (directory / name).touch()
    monkeypatch.setattr(evaluation, "authenticate_subsets", lambda *a, **k: (plan, config, fingerprint))
    monkeypatch.setattr(evaluation, "_authenticate_materialized_groups",
                        lambda *a, **k: pytest.fail("Invalid budgets reached materialized-array reads"))
    monkeypatch.setattr(evaluation, "load_ensemble_members",
                        lambda *a, **k: pytest.fail("Invalid budgets reached checkpoint reads"))
    with pytest.raises(ValueError, match="matched training and validation label budgets"):
        evaluation.run_evaluation(tmp_path, training_root, device="cpu", scales=(1,))
    assert not (tmp_path / "ensemble_metrics_x1.json").exists()


@pytest.mark.parametrize("group_size", [2, 4])
@pytest.mark.parametrize("damage", ["labels", "group_count"])
def test_formal_variable_groups_reject_wrong_checkpoint_budget(tmp_path, group_size, damage):
    fingerprint = {"protocol_hash": "wrong-checkpoint-budget"}
    seed = evaluation.SEEDS[0]
    if damage == "labels":
        checkpoint_run(tmp_path, seed, "diol", fingerprint, epochs=500,
                       training_forward_labels=1536, group_size=group_size)
    else:
        _, directory = checkpoint_run(tmp_path, seed, "diol", fingerprint,
                                       epochs=500, training_forward_labels=3072)
        rewrite_member_training_config(directory, lambda cfg: cfg.update(
            training_dataset_contract={"neighbors_per_center": group_size}))
    with pytest.raises(ValueError, match="training budget mismatch"):
        evaluation.load_ensemble_members(tmp_path, 1, "diol", dataset_fingerprint=fingerprint)


@pytest.mark.parametrize("scales", [(.5, 1), (.25, .5, 1, 2)])
def test_joint_evaluation_keeps_old_report_and_rejects_wrong_budget(tmp_path, monkeypatch, scales):
    mock_subset_binding(monkeypatch)
    fingerprint = {"protocol_hash": "shared-test"}
    for scale in scales:
        for arm in evaluation.ARMS:
            for seed in evaluation.SEEDS:
                checkpoint_run(tmp_path / "training", seed, arm, fingerprint, scale=scale,
                               epochs=500, training_forward_labels=int(3072 * scale))
    fields = np.zeros((512, 3, 65, 65), dtype=np.float32)
    config = {"data": {"triple_dataset": {"heldout_protocol": PROTOCOL, "test_distance": .001}}}
    plan = formal_subset_plan(fingerprint, config, scales)
    monkeypatch.setattr(evaluation, "authenticate_subsets", lambda *a, **k:
                        (plan, config, fingerprint))
    monkeypatch.setattr(evaluation, "load_subset_arrays", lambda *a: (fields, fields))
    monkeypatch.setattr(evaluation, "evaluate_ensemble", lambda *a, **k:
                        fake_metrics())
    previous = tmp_path / "ensemble_metrics_x1.json"
    atomic_write_json(previous, {"mode": "formal", "scales": [1], "sentinel": "unchanged"})
    digest = file_sha256(previous)
    report = evaluation.run_evaluation(tmp_path, tmp_path / "training", device="cpu", scales=tuple(float(s) for s in scales))
    assert report["scales"] == list(scales)
    assert isinstance(report["scales"][list(scales).index(1)], int)
    assert report["checkpoint_count"] == 10 * len(scales) and report["test"]["endpoint_count"] == 512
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
        return plan, {"data": {"triple_dataset": {"heldout_protocol": PROTOCOL, "test_distance": .001}}}, fingerprint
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
    result = evaluation.evaluate_ensemble(ensemble, fields, fields, FEML2(4), batch_size=batch_size)
    for key in evaluation.METRIC_KEYS:
        assert result["test_metrics"][key] == pytest.approx(0., abs=1e-14)
        assert result["test_member_prediction_std"][key] == pytest.approx(np.sqrt(2.5))
    # Equal members can have substantial bias with exactly zero disagreement.
    same = evaluation.PhysicalEnsemble([Scale(2.) for _ in coefficients])
    biased = evaluation.evaluate_ensemble(same, fields, fields, FEML2(4), batch_size=batch_size)
    assert set(biased["test_member_prediction_std"].values()) == {0.}
    assert all(value == pytest.approx(1.) for value in biased["test_metrics"].values())


def test_evaluation_uses_only_centers_with_equal_sample_weights():
    class Square(nn.Module):
        def forward(self, value):
            return value.square()
    fields = torch.arange(1., 1 + 2*3*3*3, dtype=torch.float64).reshape(2, 3, 3, 3) / 30
    states = fields + .4
    metric, beta = FEML2(3), .1
    model = evaluation.PhysicalEnsemble([Square() for _ in range(5)])
    result = evaluation.evaluate_ensemble(model, fields, states, metric, batch_size=1)
    point_reference = states[:,0]
    state_error = metric.relative_values(fields[:,0].square(), point_reference).mean()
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
    centers = triples[10:12, 0].astype(np.float64)
    directions = triples[10:12, 1].astype(np.float64)
    directions /= FEML2(3).norm(torch.from_numpy(directions)).numpy()[:, None, None]
    test = arrays(np.stack((centers, centers - .0005*directions, centers + .0005*directions), axis=1))
    test.update({key: value.numpy() for key, value in centered_references(
        test["log_diffusivity"], test["state"], FEML2(3)).items()})
    source = {"diol": arrays(triples[:8]), "centers": arrays(triples[:, 0]),
              "validation": arrays(triples[8:10]), "validation_output": arrays(triples[12:14]),
              "test": test}
    spec = {"source_fingerprint": {"protocol_hash": "historical-source"}, "base_diol_triples": 4,
            "validation_triples": 2, "test_triples": 2,
            "physical_config": {"data": {"triple_dataset": {"heldout_protocol": PROTOCOL, "test_distance": .001}}},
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
                shared_key = (split, arm) if split == "validation" else split
                if shared_key in shared:
                    (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
                    (tmp_path / relative).write_bytes(shared[shared_key])
                else:
                    atomic_write_npz(tmp_path / relative, **wanted)
                    if split != "train":
                        shared[shared_key] = (tmp_path / relative).read_bytes()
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
    for arm in evaluation.ARMS:
        validation_hashes = {binding["files"]["validation"]["sha256"]
                             for (_, current_arm), binding in bindings.items() if current_arm == arm}
        assert len(validation_hashes) == 1
    assert bindings[(1, "diol")]["files"]["validation"]["sha256"] != bindings[(1, "output")]["files"]["validation"]["sha256"]
    assert source["test"]["log_diffusivity"].dtype == np.float64
    np.testing.assert_allclose(source["test"]["endpoint_distance"], .001, rtol=1e-12)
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


@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_saved_pointwise_moments_match_numpy_and_keep_test_order_without_extra_calls(batch_size):
    class Polynomial(nn.Module):
        def __init__(self, coefficient, linear, offset):
            super().__init__()
            self.register_buffer("coefficient", torch.tensor(coefficient, dtype=torch.float64))
            self.linear, self.offset, self.calls = linear, offset, 0

        def forward(self, field):
            self.calls += 1
            return self.coefficient * field.square() + self.linear * field + self.offset

    coefficients = np.array([0., .25, 1., 1.75, 2.])
    linear = np.array([.2, .1, -.1, .4, -.3])
    offsets = np.arange(5) * .01
    models = [Polynomial(c, b, d) for c, b, d in zip(coefficients, linear, offsets)]
    ensemble = evaluation.PhysicalEnsemble(models)
    # Every triple, endpoint, and node is distinct. Five triples exercise a
    # short final batch as well as batches spanning different triples.
    fields = np.arange(5 * 3 * 4 * 4, dtype=np.float64).reshape(5, 3, 4, 4) / 100 + .2
    states = fields**2 + .5 * fields
    beta = .1
    result = evaluation.evaluate_ensemble(ensemble, fields, states, FEML2(4),
                                           batch_size=batch_size, save_predictions=True)
    arrays = result["prediction_statistics_arrays"]
    expected_state = (coefficients[:, None, None, None, None] * fields[None]**2
                      + linear[:, None, None, None, None] * fields[None]
                      + offsets[:, None, None, None, None])
    direction = centered_references(fields,states,FEML2(4))["direction_center"].numpy()
    expected_state = expected_state[:,:,0]
    expected_jvp = (2 * coefficients[:, None, None, None] * fields[None, :, 0]
                    + linear[:, None, None, None]) * direction[None]
    expected_names = {f"{kind}_{stat}" for kind in ("state", "jvp")
                      for stat in ("mean", "sample_variance", "sample_std")}
    assert set(arrays) == expected_names
    for kind, member_predictions in (("state", expected_state), ("jvp", expected_jvp)):
        for name, expected in (("mean", np.mean(member_predictions, axis=0)),
                               ("sample_variance", np.var(member_predictions, axis=0, ddof=1)),
                               ("sample_std", np.std(member_predictions, axis=0, ddof=1))):
            actual = arrays[f"{kind}_{name}"]
            np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
            assert actual.dtype == np.float64 and actual.flags.c_contiguous
    assert arrays["state_mean"].shape == (5, 4, 4)
    assert arrays["jvp_mean"].shape == (5, 4, 4)
    assert all(member.calls == 2 * int(np.ceil(5 / batch_size)) for member in models)
    baseline = evaluation.evaluate_ensemble(ensemble, fields, states, FEML2(4), batch_size=batch_size)
    assert result["test_metrics"] == baseline["test_metrics"]
    assert result["test_member_prediction_std"] == baseline["test_member_prediction_std"]
    assert set(baseline) == {"test_metrics", "test_member_prediction_std"}
    assert not np.allclose(arrays["state_sample_variance"],
                           result["test_member_prediction_std"][evaluation.METRIC_KEYS[0]]**2)


def test_saved_statistics_npz_metadata_authenticates_arrays_and_test_order(inventory, tmp_path, monkeypatch):
    from script.NRD.data_utility import atomic_write_npz, load_npz
    training_root, fingerprint = inventory
    rng = np.random.default_rng(701)
    fields = rng.normal(size=(3, 3, 5, 5)).astype(np.float32)
    states = rng.normal(size=fields.shape).astype(np.float32)
    config = {"data": {"triple_dataset": {"heldout_protocol": PROTOCOL, "test_distance": .001}}}
    monkeypatch.setattr(evaluation, "authenticate_subsets", lambda *a, **k:
                        ({"plan_hash": "f" * 64}, config, fingerprint))
    monkeypatch.setattr(evaluation, "load_subset_arrays", lambda *a: (fields, states))
    subset_root = tmp_path / "subsets"
    first = subset_root / "x1/diol/test.npz"
    atomic_write_npz(first, log_diffusivity=fields, state=states, ids=np.array([3, 9, 15], dtype=np.int64))
    second = subset_root / "x1/output/test.npz"
    second.parent.mkdir(parents=True); second.write_bytes(first.read_bytes())
    bind = evaluation._authenticate_materialized_groups
    def bindings(root, plan, scales, source):
        records, files = bind(root, plan, scales, source)
        return records, {name: file_sha256(subset_root / name) for name in files}
    monkeypatch.setattr(evaluation, "_authenticate_materialized_groups", bindings)
    target = tmp_path / "saved_statistics.json"
    report = evaluation.run_evaluation(tmp_path, training_root, target, device="cpu", scales=(1,),
        allow_incomplete_training=True, batch_size=2, save_predictions=True)
    for row in report["results"]:
        record = row["prediction_statistics"]
        path = Path(record["file"])
        assert path == tmp_path / "saved_statistics_predictions" / "x1" / row["arm"] / "prediction_statistics.npz"
        assert file_sha256(path) == record["sha256"]
        assert file_sha256(record["test_file"]) == record["test_file_sha256"] == file_sha256(first)
        assert record["ddof"] == 1 and record["member_count"] == 5
        assert record["state_member_order"] == ["center"] and record["jvp_input"] == "center"
        assert record["distance"] == report["test"]["distance"]
        arrays = load_npz(path)
        for key, value in arrays.items():
            assert record["arrays"][key] == {"shape": list(value.shape), "dtype": str(value.dtype)}
            assert np.isfinite(value).all() and value.dtype == np.float32
            assert value.shape == (3, 5, 5)
        for kind in ("state", "jvp"):
            np.testing.assert_allclose(arrays[f"{kind}_sample_std"]**2, arrays[f"{kind}_sample_variance"], rtol=3e-7, atol=1e-12)
        assert set(row["test_metrics"]) == set(row["test_member_prediction_std"]) == set(evaluation.METRIC_KEYS)
        assert "prediction_statistics_arrays" not in row
    assert report["definition"]["prediction_statistics"]["not_squared_aggregate_spread"] is True
    assert report["definition"]["prediction_statistics"]["additional_model_evaluations"] == 0
    assert json.loads(target.read_text()) == report


def test_save_predictions_cli_passes_the_optional_flag_without_changing_default(monkeypatch, capsys):
    calls = []
    def run(*args, save_predictions=False, **kwargs):
        calls.append(save_predictions)
        return {"status": "complete", "mode": "fixture", "checkpoint_count": 10, "test": {}, "pde_solves": 0}
    monkeypatch.setattr(evaluation, "run_evaluation", run)
    evaluation.main(["--scales", "1", "--device", "cpu"])
    evaluation.main(["--scales", "1", "--device", "cpu", "--save-predictions"])
    assert calls == [False, True]
    capsys.readouterr()


@pytest.fixture
def member_error_report(tmp_path):
    """Authenticated JSON metadata only: no weights, history, or NPZ exist."""
    fingerprint = {"manifest_sha256": "a" * 64, "protocol_sha256": "b" * 64, "protocol_hash": "c" * 64}
    report = {"kind": "NRD_five_member_physical_mean_evaluation", "status": "complete", "mode": "formal",
              "scales": [1], "seeds": list(evaluation.SEEDS), "checkpoint_count": 10,
              "dataset_fingerprint": fingerprint, "test": {"heldout_protocol": PROTOCOL, "endpoint_count":512, "evaluated_outputs":512, "generated_labels":1536, "triples":512}, "results": []}
    for arm in evaluation.ARMS:
        row = {"scale": 1, "arm": arm, "training_forward_labels": 3072, "members": [],
               "test_metrics": dict.fromkeys(evaluation.METRIC_KEYS, 98.),
               "test_member_prediction_std": dict.fromkeys(evaluation.METRIC_KEYS, 76.),
               "prediction_statistics": {"file": str(tmp_path / "nonexistent.npz"), "sha256": "d" * 64}}
        for index, seed in enumerate(evaluation.SEEDS):
            directory = tmp_path / "x1" / arm / f"seed{seed}"
            protocol = {"schema_version": 1, "kind": "NRD_FNO_training", "scale": 1, "arm": arm,
                        "seed": seed, "epochs": 500, "dataset_fingerprint": fingerprint,
                        "training_config": {"loss": REFERENCE_LOSS.copy()}, "training_forward_labels": 3072}
            protocol_hash = canonical_hash(protocol)
            means = ([.1, .2, .4, .8, 1.6][index], [1., .5, .25, .125, .0625][index]) if arm == "diol" else (.123456, .654321)
            metrics = {"status": "complete", "epochs": 500, "completed_epochs": 500,
                       "protocol_hash": protocol_hash, "best_checkpoint": "best.pt", "best_checkpoint_sha256": "e" * 64,
                       "best_epoch": 401, "best_validation_total": .4,
                       "test": {"endpoint_count": 512, "jvp_count": 512, **dict(zip(evaluation.METRIC_KEYS, means))}}
            atomic_write_json(directory / "protocol.json", {"protocol": protocol, "protocol_hash": protocol_hash})
            atomic_write_json(directory / "metrics.json", metrics)
            row["members"].append({"seed": seed, "scale": 1, "arm": arm, "epochs": 500,
                "dataset_fingerprint": fingerprint, "training_forward_labels": 3072,
                "metrics_file": str(directory / "metrics.json"), "metrics_sha256": file_sha256(directory / "metrics.json"),
                "protocol_file": str(directory / "protocol.json"), "protocol_file_sha256": file_sha256(directory / "protocol.json"),
                "protocol_hash": protocol_hash, "checkpoint": str(directory / "best.pt"), "checkpoint_sha256": "e" * 64,
                "best_epoch": 401, "best_validation_total": .4})
        report["results"].append(row)
    return report


def test_member_error_statistics_use_five_model_means_and_are_read_only(member_error_report, tmp_path, monkeypatch):
    before = {str(path): (path.read_bytes(), path.stat().st_mtime_ns) for path in tmp_path.rglob("*") if path.is_file()}
    def forbidden(*args, **kwargs):
        raise AssertionError("Statistics must not read predictions, load models, or write files")
    monkeypatch.setattr(evaluation, "load_checkpoint", forbidden)
    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(np, "load", forbidden)
    monkeypatch.setattr(evaluation, "evaluate_ensemble", forbidden)
    monkeypatch.setattr(evaluation, "atomic_write_json", forbidden)
    monkeypatch.setattr(evaluation, "atomic_write_npz", forbidden)
    result = evaluation.member_test_error_statistics(member_error_report)
    assert result["member_count"] == 5 and result["ddof"] == 1
    assert result["statistical_unit"] == "trained_model_test_mean_error"
    assert result["test"] == {"endpoint_count": 512, "jvp_count": 512}
    assert result["evaluation_report_hash"] == canonical_hash(member_error_report)
    assert len(result["sources"]) == 20
    assert result["definitions"]["pointwise_prediction_spread_used"] is False
    assert result["definitions"]["new_model_evaluations"] == result["definitions"]["new_PDE_solves"] == 0
    expected = ([.1, .2, .4, .8, 1.6], [1., .5, .25, .125, .0625])
    for key, values in zip(evaluation.METRIC_KEYS, expected):
        stats = result["results"][0]["statistics"][key]
        assert stats["values"] == values and stats["count"] == 5 and stats["ddof"] == 1
        assert stats["mean"] == pytest.approx(np.mean(values))
        assert stats["sample_variance"] == pytest.approx(np.var(values, ddof=1))
        assert stats["sample_std"] == pytest.approx(np.std(values, ddof=1))
        assert stats["sample_variance"] != pytest.approx(np.var(values, ddof=0))
        assert stats["sample_variance"] != 76. ** 2
        assert stats["mean"] != 98.
    for key, value in zip(evaluation.METRIC_KEYS, (.123456, .654321)):
        stats = result["results"][1]["statistics"][key]
        assert stats["mean"] == value
        assert stats["sample_variance"] == stats["sample_std"] == 0.
    assert before == {str(path): (path.read_bytes(), path.stat().st_mtime_ns) for path in tmp_path.rglob("*") if path.is_file()}


@pytest.mark.parametrize("change", ["hash", "missing", "duplicate_seed", "scale", "arm", "group", "protocol_hash"])
def test_member_error_statistics_reject_broken_authentication(member_error_report, change):
    row = member_error_report["results"][0]
    member = row["members"][0]
    if change == "hash":
        Path(member["metrics_file"]).write_text("{}", encoding="utf-8")
    elif change == "missing":
        row["members"].pop()
    elif change == "duplicate_seed":
        member["seed"] = row["members"][1]["seed"]
    elif change in {"scale", "arm"}:
        member[change] = .5 if change == "scale" else "output"
    elif change == "group":
        member_error_report["results"].pop()
        member_error_report["checkpoint_count"] = 5
    else:
        envelope = json.loads(Path(member["protocol_file"]).read_text())
        envelope["protocol_hash"] = "f" * 64
        atomic_write_json(member["protocol_file"], envelope)
        member["protocol_file_sha256"] = file_sha256(member["protocol_file"])
    with pytest.raises(ValueError):
        evaluation.member_test_error_statistics(member_error_report)


@pytest.mark.parametrize("change", ["status", "epoch", "checkpoint", "best_epoch", "endpoints", "jvp_count",
                                    "negative_error", "nonfinite_error", "boolean_error"])
def test_member_error_statistics_reject_rehashed_incompatible_metrics(member_error_report, change):
    member = member_error_report["results"][0]["members"][0]
    path = Path(member["metrics_file"])
    metrics = json.loads(path.read_text())
    if change == "status":
        metrics["status"] = "training"
    elif change == "epoch":
        metrics["completed_epochs"] = 499
    elif change == "checkpoint":
        metrics["best_checkpoint_sha256"] = "f" * 64
    elif change == "best_epoch":
        metrics["best_epoch"] = 400
    elif change == "endpoints":
        metrics["test"]["endpoint_count"] = 191
    elif change == "jvp_count":
        metrics["test"]["jvp_count"] = 63
    else:
        metrics["test"][evaluation.METRIC_KEYS[0]] = {"negative_error": -1., "nonfinite_error": float("inf"), "boolean_error": True}[change]
    # Deliberately allow malformed nonfinite JSON in this rejection fixture.
    path.write_text(json.dumps(metrics), encoding="utf-8")
    member["metrics_sha256"] = file_sha256(path)
    with pytest.raises(ValueError):
        evaluation.member_test_error_statistics(member_error_report)


def test_member_statistics_read_migrated_archives_without_changing_the_report(member_error_report, tmp_path):
    data = tmp_path / MAIN_NAME
    for group in member_error_report["results"]:
        arm = group["arm"]
        old = data / ("gaussian_reference_v2/training_gaussian_reference_v2" if arm == "diol" else "training")
        new = (data if arm == "diol" else tmp_path / "fno") / "training"
        for member in group["members"]:
            for key in ("protocol_file", "metrics_file", "checkpoint"):
                src = Path(member[key])
                relative = src.relative_to(tmp_path)
                member[key] = str(old / relative)
                if key != "checkpoint":
                    (new / relative).parent.mkdir(parents=True, exist_ok=True)
                    (new / relative).write_bytes(src.read_bytes())
    digest = canonical_hash(member_error_report)
    stats = evaluation.member_test_error_statistics(member_error_report)
    assert stats["evaluation_report_hash"] == digest == canonical_hash(member_error_report)
    assert all(Path(row["file"]).is_file() for row in stats["sources"])


def test_sensitivity_statistics_require_matching_tests_and_all_five_members(tmp_path, monkeypatch):
    from script.NRD import train_fno, train_utility, data_utility
    root = tmp_path / data_utility.case_name(4)
    baseline = tmp_path / data_utility.MAIN_NAME
    physical, plans = {}, {}
    for arm, data, size in (("diol", root, 4), ("output", baseline, 3)):
        config = train_fno.configure_sampling(evaluation._read_json(train_fno.DEFAULT_CONFIG), M=size)
        settings = dict(config["training_dataset_contract"], arms=["diol"] if arm == "diol" else ["diol", "output"])
        physical[data] = {"data": {"neighbors_per_center": size, "ou_time": settings["train_time"],
                                   "triple_dataset": settings}}
        files = {}
        plans[data] = {"status": "complete", "files": files,
                       "specification": {"source_root": str(data), "source_fingerprint": arm,
                                         "physical_config": physical[data], "test_triples": 512}}
        training = (root if arm == "diol" else tmp_path / "fno") / "training"
        for scale in evaluation.SCALES:
            group = f"x{scale_label(scale)}/{arm}"
            path = data_utility.subset_path(data / "subsets", group + "/test.npz")
            path.parent.mkdir(parents=True)
            path.write_bytes(b"test")
            files[group + "/test.npz"] = {"bytes": 4, "sha256": file_sha256(path)}
            for seed in evaluation.SEEDS:
                job = training / group / f"seed{seed}"
                atomic_write_json(job / "metrics.json", {"status": "complete"})
                atomic_write_json(job / "protocol.json", {"protocol": {"training_config": config}})
    monkeypatch.setattr(evaluation, "authenticate_dataset",
                        lambda data: (None, physical[data], "diol" if data == root else "output"))
    monkeypatch.setattr(evaluation, "_read_subset_plan", lambda folder: plans[folder.parent])
    calls = []
    def completed(path, expected):
        calls.append(path)
        assert expected["dataset_fingerprint"] == expected["arm"]
        assert expected["training_samples"] == expected["training_forward_labels"] // (4 if expected["arm"] == "diol" else 1)
        return {"test": {"endpoint_count": 512, "jvp_count": 512, "evaluated_outputs": 512, "generated_labels": 1536,
                         "parameter_norm": "consistent_P1_FE_L2", "reference_method": "centered_finite_difference",
                         **dict.fromkeys(evaluation.METRIC_KEYS, 0.12)}}
    monkeypatch.setattr(train_utility, "_read_completed_job", completed)
    stats = evaluation.sensitivity_member_statistics(root)
    assert len(calls) == 40 and len(stats["results"]) == 8
    assert not (root / "ensemble_metrics.json").exists()
    for name, record in plans[baseline]["files"].items():
        path = data_utility.subset_path(baseline / "subsets", name)
        path.write_bytes(b"diff")
        record["sha256"] = file_sha256(path)
    with pytest.raises(ValueError, match="different held-out test sets"):
        evaluation.sensitivity_member_statistics(root)
    atomic_write_json(calls[0] / "metrics.json", {"status": "running"})
    with pytest.raises(ValueError, match="four budgets and five complete"):
        evaluation.sensitivity_member_statistics(root)
    assert len(calls) == 40
