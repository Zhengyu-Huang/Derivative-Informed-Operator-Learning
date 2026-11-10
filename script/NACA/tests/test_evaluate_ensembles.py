"""Fast ensemble aggregation checks without training 60 models."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from script.NACA import evaluate_ensembles as evaluation
from script.NACA.evaluate_ensembles import DATA, DEFAULT_OUTPUT, MeanFNO


class ConstantPressure(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, geometry: torch.Tensor) -> torch.Tensor:
        return geometry[:, :2] * 0 + self.value


def test_default_result_path_is_in_data_directory():
    root = DATA / "data" / "m3_t2p5e-3"
    assert DEFAULT_OUTPUT == root / "ensemble_metrics.json"
    assert evaluation.DEFAULT_DATA_ROOT == root / "subsets"
    assert evaluation.DEFAULT_TRAINING_ROOT == root / "training"
    assert evaluation.ARMS == ("diol", "diol_dt", "output")


def test_mean_fno_averages_fields_before_forces():
    mean = MeanFNO([ConstantPressure(float(value)) for value in range(5)])
    geometry = torch.zeros(2, 3, 8)
    assert torch.equal(mean(geometry), torch.full((2, 2, 8), 2.0))


def test_mean_fno_requires_five_members():
    with pytest.raises(ValueError, match="five"):
        MeanFNO([ConstantPressure(0.0)])


def test_member_prediction_std_uses_sample_std_before_relative_aggregation():
    class ScaledGeometryPressure(torch.nn.Module):
        def __init__(self, scale: float):
            super().__init__()
            self.scale = scale

        def forward(self, geometry: torch.Tensor) -> torch.Tensor:
            return self.scale * geometry[:, :2]

    class OneTriple:
        def __init__(self):
            x = torch.linspace(0.1, 0.9, 8)
            upper = 0.1 * torch.sin(torch.pi * x)
            self.geometry = torch.stack([upper, -upper, x])
            self.pressure = self.geometry[:2]
            self.direction = torch.stack([torch.ones_like(x),
                                          torch.zeros_like(x), torch.zeros_like(x)])

        def __len__(self):
            return 1

        def __getitem__(self, index):
            assert index == 0
            row = {
                "direction_center": self.direction,
                "pressure_derivative_center": self.direction[:2],
            }
            for suffix in evaluation.SUFFIXES:
                row[f"geometry_{suffix}"] = self.geometry
                row[f"pressure_{suffix}"] = self.pressure
                row[f"drag_{suffix}"] = torch.tensor(1.0)
                row[f"lift_{suffix}"] = torch.tensor(1.0)
            return row

    test = OneTriple()
    members = [ScaledGeometryPressure(float(index)) for index in range(5)]
    result = evaluation._member_prediction_disagreement(
        members, test, batch_size=1, device=torch.device("cpu"), aoa_deg=1.25,
    )
    spread = torch.arange(5, dtype=torch.float32).std(correction=1).item()
    assert result["cp_surface_sample_relative_l1_mean"] == pytest.approx(spread)
    assert result["centered_jvp_surface_sample_relative_l1_mean"] == pytest.approx(spread)
    lift, drag = evaluation._pressure_force_coefficients_batch(
        test.geometry.unsqueeze(0), test.pressure.unsqueeze(0), 1.25,
    )
    assert result["drag_mean_sample_relative"] == pytest.approx(spread * abs(drag.item()))
    assert result["lift_mean_sample_relative"] == pytest.approx(spread * abs(lift.item()))


@pytest.mark.parametrize("arm", ["diol", "diol_dt"])
def test_evaluate_group_reads_generated_test_and_new_training_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str,
) -> None:
    data_root = tmp_path / "subsets"
    training_root = tmp_path / "training"
    test_path = data_root / "x2" / "diol" / "test.npz"
    test_path.parent.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        (test_path.parent / f"{split}.npz").write_bytes(f"fresh {split} split".encode())
    data_hashes = {
        split: hashlib.sha256((test_path.parent / f"{split}.npz").read_bytes()).hexdigest()
        for split in ("train", "validation", "test")
    }
    observed: list[Path] = []

    def fake_load_model(path: Path, device: torch.device):
        observed.append(path)
        seed = int(path.parent.parent.name.removeprefix("seed"))
        assert path == training_root / "x2" / arm / f"seed{seed}" / arm / "best.pt"
        return ConstantPressure(1.0), {"method": arm, "experiment_config": {"seed": seed}}

    def fake_metrics(model, dataset, *, batch_size, device, aoa_deg):
        assert isinstance(model, MeanFNO)
        assert dataset == test_path
        assert (batch_size, device, aoa_deg) == (4, torch.device("cpu"), 1.25)
        return {key: 0.125 for key in evaluation.METRIC_KEYS}

    def fake_disagreement(members, dataset, *, batch_size, device, aoa_deg):
        assert len(members) == 5
        assert dataset == test_path
        assert (batch_size, device, aoa_deg) == (4, torch.device("cpu"), 1.25)
        return {key: 0.05 for key in evaluation.DISAGREEMENT_KEYS}

    for seed in evaluation.SEEDS:
        checkpoint = training_root / "x2" / arm / f"seed{seed}" / arm / "best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(f"member {seed}".encode())
        checkpoint.with_name("metrics.json").write_text(json.dumps({
            "method": arm, "seed": seed,
            "data_sha256": data_hashes,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }), encoding="utf-8")
    monkeypatch.setattr(evaluation, "load_model", fake_load_model)
    monkeypatch.setattr(evaluation, "TripleDataset", lambda path: path)
    monkeypatch.setattr(evaluation, "_metrics", fake_metrics)
    monkeypatch.setattr(evaluation, "_member_prediction_disagreement", fake_disagreement)

    row = evaluation.evaluate_group(
        2, arm, torch.device("cpu"), data_root=data_root,
        training_root=training_root, batch_size=4,
    )
    assert len(observed) == 5
    assert row["arm"] == arm
    assert row["labels"] == 6144
    assert row["test_sha256"] == hashlib.sha256(test_path.read_bytes()).hexdigest()
    assert set(row["test_metrics"]) == set(evaluation.METRIC_KEYS)
    assert row["test_member_prediction_std"] == {
        key: 0.05 for key in evaluation.DISAGREEMENT_KEYS
    }


def test_evaluation_rejects_stale_checkpoint_data(tmp_path: Path) -> None:
    dataset = tmp_path / "subsets/x1/diol"
    dataset.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        (dataset / f"{split}.npz").write_bytes(split.encode())
    checkpoint = tmp_path / "training/x1/diol/seed20260920/diol/best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"stale model")
    checkpoint.with_name("metrics.json").write_text(json.dumps({
        "method": "diol", "seed": 20260920,
        "data_sha256": {split: "0" * 64 for split in ("train", "validation", "test")},
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="training data or identity differs"):
        evaluation.evaluate_group(1, "diol", torch.device("cpu"),
                                  data_root=tmp_path / "subsets",
                                  training_root=tmp_path / "training")


def test_evaluation_report_groups_twelve_fresh_ensembles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_group(scale, arm, device, *, data_root, training_root, batch_size):
        assert data_root == tmp_path / "subsets"
        assert training_root == tmp_path / "training"
        return {
            "scale": scale, "arm": arm, "labels": 3072 * scale,
            "test_sha256": "a" * 64,
            "member_checkpoint_sha256": ["b" * 64] * 5,
            "test_metrics": {key: 0.1 for key in evaluation.METRIC_KEYS},
        }

    monkeypatch.setattr(evaluation, "evaluate_group", fake_group)
    output = tmp_path / "ensemble_metrics.json"
    result = evaluation.main([
        "--device", "cpu", "--data-root", str(tmp_path / "subsets"),
        "--training-root", str(tmp_path / "training"), "--output", str(output),
    ])
    assert output.is_file()
    assert json.loads(output.read_text(encoding="utf-8")) == result
    assert result["test_sha256"] == "a" * 64
    assert set(result["groups"]) == {"1", "2", "4", "8"}
    assert all(set(group) == {"diol", "diol_dt", "output"} for group in result["groups"].values())
    assert sum(len(group) for group in result["groups"].values()) == 12


def test_evaluation_refuses_different_group_test_sets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_group(scale, arm, device, *, data_root, training_root, batch_size):
        return {
            "scale": scale, "arm": arm, "labels": 3072 * scale,
            "test_sha256": "a" * 64 if arm == "diol" else "b" * 64,
            "member_checkpoint_sha256": ["c" * 64] * 5,
            "test_metrics": {key: 0.1 for key in evaluation.METRIC_KEYS},
        }

    monkeypatch.setattr(evaluation, "evaluate_group", fake_group)
    output = tmp_path / "inconsistent.json"
    with pytest.raises(ValueError, match="different test set"):
        evaluation.main(["--device", "cpu", "--output", str(output)])
    assert not output.exists()
