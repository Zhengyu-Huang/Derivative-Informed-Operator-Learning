"""Fast ensemble aggregation checks without training 40 models."""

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
    assert DEFAULT_OUTPUT == DATA / "data" / "ensemble_metrics.json"
    assert evaluation.DEFAULT_DATA_ROOT == DATA / "data" / "subsets"
    assert evaluation.DEFAULT_TRAINING_ROOT == DATA / "data" / "training"
    assert evaluation.ARMS == ("diol", "output")


def test_mean_fno_averages_fields_before_forces():
    mean = MeanFNO([ConstantPressure(float(value)) for value in range(5)])
    geometry = torch.zeros(2, 3, 8)
    assert torch.equal(mean(geometry), torch.full((2, 2, 8), 2.0))


def test_mean_fno_requires_five_members():
    with pytest.raises(ValueError, match="five"):
        MeanFNO([ConstantPressure(0.0)])


def test_evaluate_group_reads_generated_test_and_new_training_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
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
        assert path == training_root / "x2" / "diol" / f"seed{seed}" / "diol" / "best.pt"
        return ConstantPressure(1.0), {"method": "diol", "experiment_config": {"seed": seed}}

    def fake_metrics(model, dataset, *, batch_size, device, aoa_deg):
        assert isinstance(model, MeanFNO)
        assert dataset == test_path
        assert (batch_size, device, aoa_deg) == (4, torch.device("cpu"), 1.25)
        return {key: 0.125 for key in evaluation.METRIC_KEYS}

    for seed in evaluation.SEEDS:
        checkpoint = training_root / "x2" / "diol" / f"seed{seed}" / "diol" / "best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(f"member {seed}".encode())
        checkpoint.with_name("metrics.json").write_text(json.dumps({
            "method": "diol", "seed": seed,
            "data_sha256": data_hashes,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }), encoding="utf-8")
    monkeypatch.setattr(evaluation, "load_model", fake_load_model)
    monkeypatch.setattr(evaluation, "TripleDataset", lambda path: path)
    monkeypatch.setattr(evaluation, "_metrics", fake_metrics)

    row = evaluation.evaluate_group(
        2, "diol", torch.device("cpu"), data_root=data_root,
        training_root=training_root, batch_size=4,
    )
    assert len(observed) == 5
    assert row["labels"] == 6144
    assert row["test_sha256"] == hashlib.sha256(test_path.read_bytes()).hexdigest()
    assert set(row["test_metrics"]) == set(evaluation.METRIC_KEYS)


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


def test_evaluation_report_groups_eight_fresh_ensembles(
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
    assert all(set(group) == {"diol", "output"} for group in result["groups"].values())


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
