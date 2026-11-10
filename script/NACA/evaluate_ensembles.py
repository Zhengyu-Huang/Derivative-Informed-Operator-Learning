"""Evaluate the newly trained NACA FNO ensembles on their generated test set.

The output contains errors of the arithmetic mean of five independently
initialized FNOs and their sample predictive disagreement on the same test
set for every scale and arm. This script reads the generated subsets and each
run's ``best.pt``; it never trains or invokes SU2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.func import jvp
from torch.utils.data import DataLoader

from src.fno1d import FNO1d, PhysicalFNO1d
from .train_utility import (
    SUFFIXES,
    TripleDataset,
    _device_batch,
    _metrics,
    _pressure_force_coefficients_batch,
    _surface_sample_relative_l1_values,
)


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "NACA"
RUN_ROOT = DATA / "data" / "m3_t2p5e-3"
DEFAULT_DATA_ROOT = RUN_ROOT / "subsets"
DEFAULT_TRAINING_ROOT = RUN_ROOT / "training"
DEFAULT_OUTPUT = RUN_ROOT / "ensemble_metrics.json"
SCALES = (1, 2, 4, 8)
ARMS = ("diol", "diol_dt", "output")
SEEDS = tuple(range(20260920, 20260925))
METRIC_KEYS = (
    "cp_surface_sample_relative_l1_mean",
    "cp_surface_relative_l2",
    "centered_jvp_surface_sample_relative_l1_mean",
    "centered_jvp_surface_relative_l2",
    "drag_mean_sample_relative_error",
    "lift_mean_sample_relative_error",
)
DISAGREEMENT_KEYS = (
    "cp_surface_sample_relative_l1_mean",
    "centered_jvp_surface_sample_relative_l1_mean",
    "drag_mean_sample_relative",
    "lift_mean_sample_relative",
)


def load_model(path: Path, device: torch.device) -> tuple[PhysicalFNO1d, dict[str, Any]]:
    """Rebuild a physical-unit FNO using normalization saved in ``best.pt``.

    Stored channel statistics preserve each member's training normalization.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload["state_dict"]
    model_kind = payload.get("model_kind", "fno")
    if model_kind != "fno":
        raise ValueError(f"Unsupported checkpoint model kind: {model_kind}")
    core = FNO1d(**payload["model_config"])
    model = PhysicalFNO1d(
        core,
        input_mean=state["input_mean"].reshape(-1),
        input_scale=state["input_scale"].reshape(-1),
        output_mean=state["output_mean"].reshape(-1),
        output_scale=state["output_scale"].reshape(-1),
    )
    model.load_state_dict(state)
    return model.to(device).eval(), payload


class MeanFNO(nn.Module):
    """Average Cp fields before calculating forces and directional JVPs."""

    def __init__(self, members: list[nn.Module]):
        super().__init__()
        if len(members) != 5:
            raise ValueError("The ensemble must have five members")
        self.members = nn.ModuleList(members)

    def forward(self, geometry: torch.Tensor) -> torch.Tensor:
        return torch.stack([member(geometry) for member in self.members]).mean(dim=0)


def _member_prediction_disagreement(
    members: list[nn.Module], dataset: TripleDataset, *, batch_size: int,
    device: torch.device, aoa_deg: float,
) -> dict[str, float]:
    """Aggregate pointwise five-member sample standard deviations on test.

    These are relative prediction spreads, not standard deviations of the
    members' test errors or error bars on the ensemble-mean error. Cp and JVP
    use the same per-airfoil surface-relative L1 normalization as ``_metrics``;
    CD and CL use the same per-airfoil true-coefficient denominator.
    """
    if len(members) != 5:
        raise ValueError("Prediction disagreement requires five members")
    cp_values: list[torch.Tensor] = []
    jvp_values: list[torch.Tensor] = []
    drag_values: list[torch.Tensor] = []
    lift_values: list[torch.Tensor] = []
    with torch.no_grad():
        for cpu_batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            batch = _device_batch(cpu_batch, device)
            for suffix in SUFFIXES:
                geometry = batch[f"geometry_{suffix}"]
                target = batch[f"pressure_{suffix}"]
                predictions = torch.stack([member(geometry) for member in members])
                cp_std = predictions.std(dim=0, correction=1)
                cp_values.append(
                    _surface_sample_relative_l1_values(cp_std, target, geometry).cpu()
                )
                forces = [
                    _pressure_force_coefficients_batch(geometry, prediction, aoa_deg)
                    for prediction in predictions
                ]
                lift_std = torch.stack([lift for lift, _ in forces]).std(dim=0, correction=1)
                drag_std = torch.stack([drag for _, drag in forces]).std(dim=0, correction=1)
                true_drag = batch[f"drag_{suffix}"]
                true_lift = batch[f"lift_{suffix}"]
                tiny = torch.finfo(true_drag.dtype).eps
                drag_values.append((drag_std / true_drag.abs().clamp_min(tiny)).cpu())
                lift_values.append((lift_std / true_lift.abs().clamp_min(tiny)).cpu())
            center = batch["geometry_center"]
            direction = batch["direction_center"]
            tangents = torch.stack([
                jvp(member, (center,), (direction,))[1] for member in members
            ])
            jvp_std = tangents.std(dim=0, correction=1)
            jvp_values.append(
                _surface_sample_relative_l1_values(
                    jvp_std, batch["pressure_derivative_center"], center
                ).cpu()
            )
    return {
        "cp_surface_sample_relative_l1_mean": float(torch.cat(cp_values).double().mean()),
        "centered_jvp_surface_sample_relative_l1_mean": float(
            torch.cat(jvp_values).double().mean()
        ),
        "drag_mean_sample_relative": float(torch.cat(drag_values).double().mean()),
        "lift_mean_sample_relative": float(torch.cat(lift_values).double().mean()),
    }


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evaluate_group(scale: int, arm: str, device: torch.device, *,
                   data_root: Path = DEFAULT_DATA_ROOT,
                   training_root: Path = DEFAULT_TRAINING_ROOT,
                   batch_size: int = 16) -> dict[str, object]:
    """Use the same held-out metric definitions for all three training methods."""
    if scale not in SCALES or arm not in ARMS:
        raise ValueError(f"Unknown group x{scale} {arm}")
    dataset_arm = "diol" if arm == "diol_dt" else arm
    dataset_dir = data_root / f"x{scale}" / dataset_arm
    test_path = dataset_dir / "test.npz"
    expected_data_hashes = {
        split: _sha256(dataset_dir / f"{split}.npz")
        for split in ("train", "validation", "test")
    }
    members = []
    checkpoint_hashes = []
    for seed in SEEDS:
        path = training_root / f"x{scale}" / arm / f"seed{seed}" / arm / "best.pt"
        checkpoint_sha256 = _sha256(path)
        metrics_path = path.with_name("metrics.json")
        metadata = json.loads(metrics_path.read_text(encoding="utf-8"))
        if (metadata.get("method") != arm or metadata.get("seed") != seed
                or metadata.get("data_sha256") != expected_data_hashes
                or metadata.get("checkpoint_sha256") != checkpoint_sha256):
            raise ValueError(f"Checkpoint training data or identity differs from x{scale} "
                             f"{arm} seed{seed}: {path}")
        model, payload = load_model(path, device)
        if payload.get("method") != arm or payload.get("experiment_config", {}).get("seed") != seed:
            raise ValueError(f"Checkpoint method or seed differs from x{scale} {arm} seed{seed}: {path}")
        members.append(model.requires_grad_(False))
        checkpoint_hashes.append(checkpoint_sha256)
    test = TripleDataset(test_path)
    mean_model = MeanFNO(members).to(device).eval()
    metrics = _metrics(mean_model, test, batch_size=batch_size,
                       device=device, aoa_deg=1.25)
    disagreement = _member_prediction_disagreement(
        members, test, batch_size=batch_size, device=device, aoa_deg=1.25,
    )
    return {
        "scale": scale, "arm": arm, "labels": 3072 * scale,
        "test_sha256": _sha256(test_path),
        "member_checkpoint_sha256": checkpoint_hashes,
        "test_metrics": {key: float(metrics[key]) for key in METRIC_KEYS},
        "test_member_prediction_std": {
            key: float(disagreement[key]) for key in DISAGREEMENT_KEYS
        },
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, choices=SCALES)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    chosen = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(chosen)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    scales = (args.scale,) if args.scale is not None else SCALES
    arms = (args.arm,) if args.arm is not None else ARMS
    groups: dict[str, dict[str, dict[str, object]]] = {}
    shared_test_hash: str | None = None
    for scale in scales:
        by_arm: dict[str, dict[str, object]] = {}
        for arm in arms:
            row = evaluate_group(scale, arm, device, data_root=args.data_root,
                                 training_root=args.training_root,
                                 batch_size=args.batch_size)
            test_hash = str(row["test_sha256"])
            if shared_test_hash is None:
                shared_test_hash = test_hash
            elif test_hash != shared_test_hash:
                raise ValueError(f"x{scale} {arm} uses a different test set")
            by_arm[arm] = row
            metrics = row["test_metrics"]
            print(f"x{scale} {arm}: Cp L1={metrics['cp_surface_sample_relative_l1_mean']:.6g}, "
                  f"JVP L1={metrics['centered_jvp_surface_sample_relative_l1_mean']:.6g}",
                  flush=True)
        groups[str(scale)] = by_arm
    result = {
        "schema_version": 1,
        "data_root": str(args.data_root.resolve()),
        "training_root": str(args.training_root.resolve()),
        "device": str(device),
        "test_sha256": shared_test_hash,
        "groups": groups,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {args.output}")
    return result


if __name__ == "__main__":
    main()
