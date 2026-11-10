"""Data, losses, evaluation, and training for the NACA FNO experiments.

This module contains data adapters, FNO normalization, surface-integral losses,
force coefficients, evaluation metrics, and the output-only and DIOL training
implementations. Pair and centered-triple metrics also support independent
evaluation runs; they are not additional training methods.

Numerical expressions are carried over unchanged from the original runs.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Iterator, Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.func import jvp
from torch.utils.data import DataLoader, Dataset

from src.fno1d import FNO1d, PhysicalFNO1d, channel_statistics


Method = Literal["output", "diol", "diol_dt"]
ModelKind = Literal["fno"]

# Serialized endpoint slots. For training they are neighbor 1/2/3; only the
# unchanged validation/test splits use a physical center in the first slot.
SUFFIXES = ("center", "minus", "plus")
# DIOL uses all three undirected neighbor-neighbor secants during training.
ALL_EDGES = (("center", "minus"), ("center", "plus"), ("minus", "plus"))
EDGE_MODES = {
    "one": ALL_EDGES[:1],
    "center_two": ALL_EDGES[:2],
    "all_three": ALL_EDGES,
}


# Pair-data diagnostics are kept for inspecting earlier experiments.
class PairDataset(Dataset[dict[str, Tensor]]):
    """In-memory OU pairs stored as float32 physical fields."""

    fields = (
        "geometry_0",
        "geometry_1",
        "pressure_0",
        "pressure_1",
        "direction_0",
        "direction_1",
        "lift_0",
        "lift_1",
        "drag_0",
        "drag_1",
    )

    def __init__(self, path: Path) -> None:
        with np.load(path) as loaded:
            self.data = {
                name: torch.from_numpy(loaded[name]).to(torch.float32)
                for name in self.fields
            }
            self.beta = float(loaded["beta"])
            self.rho = float(loaded["rho"])
        lengths = {value.shape[0] for value in self.data.values()}
        if len(lengths) != 1:
            raise ValueError(f"Inconsistent array lengths in {path}")

    def __len__(self) -> int:
        return self.data["geometry_0"].shape[0]

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {name: value[index] for name, value in self.data.items()}

# Surface discretization and pressure-force integrals are shared by
# training, validation, and the optimization constraints.
def _surface_quadrature_weights(geometry: Tensor) -> Tensor:
    """Mass-lumped arc-length weights for upper/lower surface samples.

    Geometry channels are upper y, lower y, and shared x/c.  Hicks--Henne
    perturbations vanish at x/c=0 and 1, so the two physical boundary points
    are (0, 0) and (1, 0).  The weights integrate a piecewise-linear surface
    and exactly integrate a constant on that polyline.
    """

    if geometry.ndim != 3 or geometry.shape[1] != 3:
        raise ValueError(f"Expected geometry [batch, 3, points], got {geometry.shape}")
    x = geometry[:, 2:3, :].expand(-1, 2, -1)
    y = geometry[:, :2, :]
    segment = torch.sqrt((x[..., 1:] - x[..., :-1]).square() + (y[..., 1:] - y[..., :-1]).square())
    weights = torch.zeros_like(y)
    weights[..., :-1] += 0.5 * segment
    weights[..., 1:] += 0.5 * segment
    weights[..., 0] += torch.sqrt(x[..., 0].square() + y[..., 0].square())
    weights[..., -1] += torch.sqrt((1.0 - x[..., -1]).square() + y[..., -1].square())
    return weights


def _surface_sample_relative_l1(
    error: Tensor,
    reference: Tensor,
    geometry: Tensor,
) -> Tensor:
    """Mean of per-airfoil surface-integral relative L1 errors.

    Each airfoil is normalized by its own true surface pressure magnitude
    before averaging; large-pressure samples therefore do not dominate the
    training objective solely because of their scale.
    """

    return _surface_sample_relative_l1_values(error, reference, geometry).mean()


def _surface_sample_relative_l1_values(
    error: Tensor,
    reference: Tensor,
    geometry: Tensor,
) -> Tensor:
    """Per-airfoil surface-integral relative L1 errors."""

    weights = _surface_quadrature_weights(geometry)
    numerator = (weights * error.abs()).sum(dim=(1, 2))
    denominator = (weights * reference.abs()).sum(dim=(1, 2))
    denominator = denominator.clamp_min(torch.finfo(reference.dtype).eps)
    return numerator / denominator


def _pressure_force_coefficients_batch(
    geometry: Tensor, pressure: Tensor, aoa_deg: float
) -> tuple[Tensor, Tensor]:
    """Differentiable pressure-force integral for a batch of airfoils.

    The lower branch is traversed backward and the upper branch forward to
    make a closed contour.  Pressure times each segment normal gives Cartesian
    force, which is rotated to lift and drag at the configured angle of attack.
    """

    if geometry.ndim != 3 or geometry.shape[1] != 3:
        raise ValueError(f"Expected geometry [batch, 3, points], got {geometry.shape}")
    if pressure.ndim != 3 or pressure.shape[1] != 2:
        raise ValueError(f"Expected pressure [batch, 2, points], got {pressure.shape}")
    x = torch.cat([geometry[:, 2].flip(-1), geometry[:, 2]], dim=-1)
    y = torch.cat([geometry[:, 1].flip(-1), geometry[:, 0]], dim=-1)
    cp = torch.cat([pressure[:, 1].flip(-1), pressure[:, 0]], dim=-1)
    delta_x = torch.roll(x, -1, dims=-1) - x
    delta_y = torch.roll(y, -1, dims=-1) - y
    cp_midpoint = 0.5 * (cp + torch.roll(cp, -1, dims=-1))
    twice_area = torch.sum(x * torch.roll(y, -1, dims=-1) - torch.roll(x, -1, dims=-1) * y, dim=-1)
    orientation = torch.sign(twice_area.detach())
    force_x = -orientation * torch.sum(cp_midpoint * delta_y, dim=-1)
    force_y = orientation * torch.sum(cp_midpoint * delta_x, dim=-1)
    angle = math.radians(aoa_deg)
    drag = force_x * math.cos(angle) + force_y * math.sin(angle)
    lift = -force_x * math.sin(angle) + force_y * math.cos(angle)
    return lift, drag

# Every member uses the same minibatch OneCycleLR schedule; changing this
# function changes the experiment, not just an implementation detail.
def _make_scheduler(
    optimizer: torch.optim.Optimizer,
    training_config: dict[str, Any],
    *,
    steps_per_epoch: int,
    epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Build the configured per-minibatch learning-rate scheduler."""

    scheduler_config = training_config.get("scheduler")
    if scheduler_config is None or scheduler_config == "none":
        return None
    if not isinstance(scheduler_config, dict):
        raise ValueError("training.scheduler must be an object or 'none'")
    kind = str(scheduler_config.get("kind", "one_cycle")).lower()
    if kind != "one_cycle":
        raise ValueError(f"Unsupported training scheduler: {kind}")
    if steps_per_epoch <= 0 or epochs <= 0:
        raise ValueError("OneCycleLR requires positive steps_per_epoch and epochs")
    base_lr = float(
        training_config.get("base_lr", training_config.get("learning_rate", 1.0e-3))
    )
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=base_lr,
        div_factor=float(scheduler_config.get("div_factor", 2.0)),
        final_div_factor=float(scheduler_config.get("final_div_factor", 100.0)),
        pct_start=float(scheduler_config.get("pct_start", 0.2)),
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
    )


def _global_test_metrics(
    model: nn.Module,
    dataset: PairDataset,
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, float | int]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    output_error = output_reference = 0.0
    output_weighted_error = output_weighted_reference = 0.0
    output_weighted_l1_error = output_weighted_l1_reference = 0.0
    jvp_error = jvp_reference = 0.0
    jvp_weighted_error = jvp_weighted_reference = 0.0
    jvp_weighted_l1_error = jvp_weighted_l1_reference = 0.0
    force_totals = {
        "drag_error_sq": 0.0,
        "drag_reference_sq": 0.0,
        "drag_error_l1": 0.0,
        "drag_reference_l1": 0.0,
        "lift_error_sq": 0.0,
        "lift_reference_sq": 0.0,
        "lift_error_l1": 0.0,
        "lift_reference_l1": 0.0,
    }
    drag_sample_relative_errors: list[Tensor] = []
    lift_sample_relative_errors: list[Tensor] = []
    sample_errors: list[Tensor] = []
    weighted_sample_errors: list[Tensor] = []
    weighted_sample_l1_errors: list[Tensor] = []
    jvp_weighted_sample_l1_errors: list[Tensor] = []
    model.eval()
    with torch.no_grad():
        for cpu_batch in loader:
            batch = _device_batch(cpu_batch, device)
            for suffix in ("0", "1"):
                prediction = model(batch[f"geometry_{suffix}"])
                target = batch[f"pressure_{suffix}"]
                weights = _surface_quadrature_weights(batch[f"geometry_{suffix}"])
                error = prediction - target
                output_error += float((prediction.double() - target.double()).square().sum())
                output_reference += float(target.double().square().sum())
                output_weighted_error += float((weights.double() * error.double().square()).sum())
                output_weighted_reference += float((weights.double() * target.double().square()).sum())
                output_weighted_l1_error += float((weights.double() * error.double().abs()).sum())
                output_weighted_l1_reference += float((weights.double() * target.double().abs()).sum())
                numerator = torch.linalg.vector_norm(
                    error.flatten(start_dim=1), dim=1
                )
                denominator = torch.linalg.vector_norm(target.flatten(start_dim=1), dim=1)
                sample_errors.append((numerator / denominator).cpu())
                weighted_sample_errors.append(
                    torch.sqrt(
                        (weights * error.square()).sum(dim=(1, 2))
                        / (weights * target.square()).sum(dim=(1, 2))
                    ).cpu()
                )
                weighted_sample_l1_errors.append(
                    _surface_sample_relative_l1_values(error, target, batch[f"geometry_{suffix}"])
                    .detach()
                    .cpu()
                )
                predicted_lift, predicted_drag = _pressure_force_coefficients_batch(
                    batch[f"geometry_{suffix}"], prediction, 1.25
                )
                true_drag = batch[f"drag_{suffix}"]
                true_lift = batch[f"lift_{suffix}"]
                drag_error = predicted_drag - true_drag
                lift_error = predicted_lift - true_lift
                force_totals["drag_error_sq"] += float(drag_error.double().square().sum())
                force_totals["drag_reference_sq"] += float(true_drag.double().square().sum())
                force_totals["drag_error_l1"] += float(drag_error.double().abs().sum())
                force_totals["drag_reference_l1"] += float(true_drag.double().abs().sum())
                force_totals["lift_error_sq"] += float(lift_error.double().square().sum())
                force_totals["lift_reference_sq"] += float(true_lift.double().square().sum())
                force_totals["lift_error_l1"] += float(lift_error.double().abs().sum())
                force_totals["lift_reference_l1"] += float(true_lift.double().abs().sum())
                drag_sample_relative_errors.append(
                    (drag_error.abs() / true_drag.abs().clamp_min(torch.finfo(true_drag.dtype).eps)).cpu()
                )
                lift_sample_relative_errors.append(
                    (lift_error.abs() / true_lift.abs().clamp_min(torch.finfo(true_lift.dtype).eps)).cpu()
                )

            target_jvp = (batch["pressure_1"] - batch["pressure_0"]) / dataset.beta
            for suffix, sign in (("0", 1.0), ("1", -1.0)):
                _, prediction_jvp = jvp(
                    model,
                    (batch[f"geometry_{suffix}"],),
                    (batch[f"direction_{suffix}"],),
                )
                reference = sign * target_jvp
                weights = _surface_quadrature_weights(batch[f"geometry_{suffix}"])
                error = prediction_jvp - reference
                jvp_error += float(
                    error.double().square().sum()
                )
                jvp_reference += float(reference.double().square().sum())
                jvp_weighted_error += float((weights.double() * error.double().square()).sum())
                jvp_weighted_reference += float((weights.double() * reference.double().square()).sum())
                jvp_weighted_l1_error += float((weights.double() * error.double().abs()).sum())
                jvp_weighted_l1_reference += float((weights.double() * reference.double().abs()).sum())
                jvp_weighted_sample_l1_errors.append(
                    _surface_sample_relative_l1_values(
                        error, reference, batch[f"geometry_{suffix}"]
                    )
                    .detach()
                    .cpu()
                )
    errors = torch.cat(sample_errors).to(torch.float64)
    weighted_errors = torch.cat(weighted_sample_errors).to(torch.float64)
    weighted_l1_errors = torch.cat(weighted_sample_l1_errors).to(torch.float64)
    jvp_weighted_l1_errors = torch.cat(jvp_weighted_sample_l1_errors).to(torch.float64)
    q25, median, q75 = torch.quantile(
        errors, torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)
    ).tolist()
    weighted_q25, weighted_median, weighted_q75 = torch.quantile(
        weighted_errors, torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)
    ).tolist()
    return {
        "cp_global_relative_l2": math.sqrt(output_error / output_reference),
        "cp_surface_relative_l2": math.sqrt(output_weighted_error / output_weighted_reference),
        "cp_surface_relative_l1": output_weighted_l1_error / output_weighted_l1_reference,
        "cp_surface_sample_relative_l1_mean": float(weighted_l1_errors.mean()),
        "cp_sample_relative_l2_q25": q25,
        "cp_sample_relative_l2_median": median,
        "cp_sample_relative_l2_q75": q75,
        "cp_surface_sample_relative_l2_q25": weighted_q25,
        "cp_surface_sample_relative_l2_median": weighted_median,
        "cp_surface_sample_relative_l2_q75": weighted_q75,
        "ou_secant_jvp_relative_l2_diagnostic": math.sqrt(jvp_error / jvp_reference),
        "ou_secant_jvp_surface_relative_l2_diagnostic": math.sqrt(
            jvp_weighted_error / jvp_weighted_reference
        ),
        "ou_secant_jvp_surface_relative_l1_diagnostic": (
            jvp_weighted_l1_error / jvp_weighted_l1_reference
        ),
        "ou_secant_jvp_surface_sample_relative_l1_mean": float(
            jvp_weighted_l1_errors.mean()
        ),
        "drag_relative_l2": math.sqrt(
            force_totals["drag_error_sq"] / force_totals["drag_reference_sq"]
        ),
        "drag_relative_l1": (
            force_totals["drag_error_l1"] / force_totals["drag_reference_l1"]
        ),
        "drag_mean_sample_relative_error": float(
            torch.cat(drag_sample_relative_errors).double().mean()
        ),
        "lift_relative_l2": math.sqrt(
            force_totals["lift_error_sq"] / force_totals["lift_reference_sq"]
        ),
        "lift_relative_l1": (
            force_totals["lift_error_l1"] / force_totals["lift_reference_l1"]
        ),
        "lift_mean_sample_relative_error": float(
            torch.cat(lift_sample_relative_errors).double().mean()
        ),
        "test_endpoint_count": 2 * len(dataset),
    }


def _finite_difference_metrics(
    model: nn.Module,
    path: Path,
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    with np.load(path) as loaded:
        geometry = torch.from_numpy(loaded["geometry"]).to(torch.float32)
        directions = torch.from_numpy(loaded["input_direction"]).to(torch.float32)
        references = torch.from_numpy(loaded["pressure_jvp"]).to(torch.float32)
        drag_references = (
            torch.from_numpy(loaded["drag_jvp"]).to(torch.float32)
            if "drag_jvp" in loaded
            else None
        )
        lift_references = (
            torch.from_numpy(loaded["lift_jvp"]).to(torch.float32)
            if "lift_jvp" in loaded
            else None
        )
        steps = loaded["steps"].tolist()
    results: dict[str, float] = {}
    weighted_results: dict[str, float] = {}
    weighted_l1_results: dict[str, float] = {}
    cosines: dict[str, float] = {}
    drag_results: dict[str, float] = {}
    drag_l1_results: dict[str, float] = {}
    lift_results: dict[str, float] = {}
    lift_l1_results: dict[str, float] = {}
    model.eval()
    for step_index, step in enumerate(steps):
        error_sq = reference_sq = prediction_sq = dot = 0.0
        weighted_error_sq = weighted_reference_sq = 0.0
        weighted_error_l1 = weighted_reference_l1 = 0.0
        drag_error_sq = drag_reference_sq = drag_error_l1 = drag_reference_l1 = 0.0
        lift_error_sq = lift_reference_sq = lift_error_l1 = lift_reference_l1 = 0.0
        for start in range(0, geometry.shape[0], batch_size):
            stop = min(start + batch_size, geometry.shape[0])
            inputs = geometry[start:stop].to(device)
            tangent_inputs = directions[start:stop, step_index].to(device)
            target = references[start:stop, step_index].to(device)
            with torch.no_grad():
                base_prediction, prediction = jvp(
                    model, (inputs,), (tangent_inputs,)
                )
            weights = _surface_quadrature_weights(inputs)
            prediction64 = prediction.double()
            target64 = target.double()
            error_sq += float((prediction64 - target64).square().sum())
            reference_sq += float(target64.square().sum())
            prediction_sq += float(prediction64.square().sum())
            dot += float((prediction64 * target64).sum())
            weighted_error_sq += float((weights.double() * (prediction64 - target64).square()).sum())
            weighted_reference_sq += float((weights.double() * target64.square()).sum())
            weighted_error_l1 += float((weights.double() * (prediction64 - target64).abs()).sum())
            weighted_reference_l1 += float((weights.double() * target64.abs()).sum())
            if drag_references is not None and lift_references is not None:

                def force_function(
                    local_geometry: Tensor, local_pressure: Tensor
                ) -> tuple[Tensor, Tensor]:
                    return _pressure_force_coefficients_batch(
                        local_geometry, local_pressure, 1.25
                    )

                _, force_tangent = jvp(
                    force_function,
                    (inputs, base_prediction),
                    (tangent_inputs, prediction),
                )
                predicted_lift_jvp, predicted_drag_jvp = force_tangent
                target_drag_jvp = drag_references[start:stop, step_index].to(device)
                target_lift_jvp = lift_references[start:stop, step_index].to(device)
                drag_difference = predicted_drag_jvp.double() - target_drag_jvp.double()
                lift_difference = predicted_lift_jvp.double() - target_lift_jvp.double()
                drag_error_sq += float(drag_difference.square().sum())
                drag_reference_sq += float(target_drag_jvp.double().square().sum())
                drag_error_l1 += float(drag_difference.abs().sum())
                drag_reference_l1 += float(target_drag_jvp.double().abs().sum())
                lift_error_sq += float(lift_difference.square().sum())
                lift_reference_sq += float(target_lift_jvp.double().square().sum())
                lift_error_l1 += float(lift_difference.abs().sum())
                lift_reference_l1 += float(target_lift_jvp.double().abs().sum())
        key = f"{float(step):.6g}"
        results[key] = math.sqrt(error_sq / reference_sq)
        weighted_results[key] = math.sqrt(weighted_error_sq / weighted_reference_sq)
        weighted_l1_results[key] = weighted_error_l1 / weighted_reference_l1
        cosines[key] = dot / math.sqrt(prediction_sq * reference_sq)
        if drag_references is not None and lift_references is not None:
            drag_results[key] = math.sqrt(drag_error_sq / drag_reference_sq)
            drag_l1_results[key] = drag_error_l1 / drag_reference_l1
            lift_results[key] = math.sqrt(lift_error_sq / lift_reference_sq)
            lift_l1_results[key] = lift_error_l1 / lift_reference_l1
    metrics: dict[str, Any] = {
        "central_difference_jvp_relative_l2_by_step": results,
        "central_difference_jvp_relative_l2_mean": float(np.mean(list(results.values()))),
        "central_difference_jvp_surface_relative_l2_by_step": weighted_results,
        "central_difference_jvp_surface_relative_l2_mean": float(
            np.mean(list(weighted_results.values()))
        ),
        "central_difference_jvp_surface_relative_l1_by_step": weighted_l1_results,
        "central_difference_jvp_surface_relative_l1_mean": float(
            np.mean(list(weighted_l1_results.values()))
        ),
        "central_difference_jvp_cosine_by_step_diagnostic": cosines,
        "finite_difference_case_count": int(geometry.shape[0]),
    }
    if drag_results:
        metrics.update(
            {
                "central_difference_drag_jvp_relative_l2_by_step": drag_results,
                "central_difference_drag_jvp_relative_l2_mean": float(
                    np.mean(list(drag_results.values()))
                ),
                "central_difference_drag_jvp_relative_l1_by_step": drag_l1_results,
                "central_difference_drag_jvp_relative_l1_mean": float(
                    np.mean(list(drag_l1_results.values()))
                ),
                "central_difference_lift_jvp_relative_l2_by_step": lift_results,
                "central_difference_lift_jvp_relative_l2_mean": float(
                    np.mean(list(lift_results.values()))
                ),
                "central_difference_lift_jvp_relative_l1_by_step": lift_l1_results,
                "central_difference_lift_jvp_relative_l1_mean": float(
                    np.mean(list(lift_l1_results.values()))
                ),
            }
        )
    return metrics

# The generated test has center/minus/plus fields plus independent central-
# difference labels. Those derivative labels are for evaluation only.
class TripleDataset(Dataset[dict[str, Tensor]]):
    """In-memory center/minus/plus triples stored in physical units."""

    fields = tuple(
        [f"geometry_{suffix}" for suffix in SUFFIXES]
        + [f"pressure_{suffix}" for suffix in SUFFIXES]
        + [f"lift_{suffix}" for suffix in SUFFIXES]
        + [f"drag_{suffix}" for suffix in SUFFIXES]
        + ["direction_center", "pressure_derivative_center"]
    )

    def __init__(self, path: Path) -> None:
        with np.load(path) as loaded:
            missing = set(self.fields) - set(loaded.files)
            if missing:
                raise KeyError(f"Missing triple fields in {path}: {sorted(missing)}")
            self.data = {
                name: torch.from_numpy(loaded[name]).to(torch.float32)
                for name in self.fields
            }
            self.beta = float(loaded["beta"])
            self.half_step = float(loaded["half_step"])
            self.sampling_kind = str(loaded["sampling_kind"].item())
            self.ou_time = -math.log(float(loaded["rho"]))
        lengths = {value.shape[0] for value in self.data.values()}
        if len(lengths) != 1:
            raise ValueError(f"Inconsistent triple lengths in {path}")

    def __len__(self) -> int:
        return self.data["geometry_center"].shape[0]

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {name: value[index] for name, value in self.data.items()}


def _make_model(config: dict[str, Any], train: TripleDataset, seed: int) -> PhysicalFNO1d:
    """Initialize one seeded FNO and fit normalization on training labels only."""
    torch.manual_seed(seed)
    model_config = config["model"]
    core = FNO1d(
        modes=int(model_config["modes"]),
        width=int(model_config["width"]),
        in_channels=int(model_config["input_channels"]),
        out_channels=int(model_config["output_channels"]),
        layers=int(model_config["layers"]),
        padding=int(model_config["padding"]),
        projection_width=int(model_config["projection_width"]),
    )
    input_mean, input_scale = channel_statistics(
        [train.data[f"geometry_{suffix}"] for suffix in SUFFIXES]
    )
    output_mean, output_scale = channel_statistics(
        [train.data[f"pressure_{suffix}"] for suffix in SUFFIXES]
    )
    return PhysicalFNO1d(
        core,
        input_mean=input_mean,
        input_scale=input_scale,
        output_mean=output_mean,
        output_scale=output_scale,
    )

def _metrics(
    model: nn.Module,
    dataset: TripleDataset,
    *,
    batch_size: int,
    device: torch.device,
    aoa_deg: float,
) -> dict[str, float | int]:
    """Report pressure, directional JVP, drag, and lift errors on locked test.

    The paper's L1 entries average each airfoil's surface-relative error.  L2
    entries aggregate squared surface errors and targets before taking the
    square root.  JVP uses the held-out central-difference direction/target.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    cp_error_sq = cp_reference_sq = 0.0
    cp_weighted_error_sq = cp_weighted_reference_sq = 0.0
    cp_weighted_error_l1 = cp_weighted_reference_l1 = 0.0
    jvp_error_sq = jvp_reference_sq = 0.0
    jvp_weighted_error_sq = jvp_weighted_reference_sq = 0.0
    jvp_weighted_error_l1 = jvp_weighted_reference_l1 = 0.0
    cp_sample_l1: list[Tensor] = []
    jvp_sample_l1: list[Tensor] = []
    drag_relative: list[Tensor] = []
    lift_relative: list[Tensor] = []
    model.eval()
    with torch.no_grad():
        for cpu_batch in loader:
            batch = _device_batch(cpu_batch, device)
            for suffix in SUFFIXES:
                geometry = batch[f"geometry_{suffix}"]
                target = batch[f"pressure_{suffix}"]
                prediction = model(geometry)
                error = prediction - target
                weights = _surface_quadrature_weights(geometry)
                cp_error_sq += float(error.double().square().sum())
                cp_reference_sq += float(target.double().square().sum())
                cp_weighted_error_sq += float(
                    (weights.double() * error.double().square()).sum()
                )
                cp_weighted_reference_sq += float(
                    (weights.double() * target.double().square()).sum()
                )
                cp_weighted_error_l1 += float(
                    (weights.double() * error.double().abs()).sum()
                )
                cp_weighted_reference_l1 += float(
                    (weights.double() * target.double().abs()).sum()
                )
                cp_sample_l1.append(
                    _surface_sample_relative_l1_values(error, target, geometry).cpu()
                )
                predicted_lift, predicted_drag = _pressure_force_coefficients_batch(
                    geometry, prediction, aoa_deg
                )
                true_drag = batch[f"drag_{suffix}"]
                true_lift = batch[f"lift_{suffix}"]
                tiny = torch.finfo(true_drag.dtype).eps
                drag_relative.append(
                    ((predicted_drag - true_drag).abs() / true_drag.abs().clamp_min(tiny)).cpu()
                )
                lift_relative.append(
                    ((predicted_lift - true_lift).abs() / true_lift.abs().clamp_min(tiny)).cpu()
                )
            center_prediction, center_tangent = jvp(
                model,
                (batch["geometry_center"],),
                (batch["direction_center"],),
            )
            del center_prediction
            reference = batch["pressure_derivative_center"]
            error = center_tangent - reference
            weights = _surface_quadrature_weights(batch["geometry_center"])
            jvp_error_sq += float(error.double().square().sum())
            jvp_reference_sq += float(reference.double().square().sum())
            jvp_weighted_error_sq += float(
                (weights.double() * error.double().square()).sum()
            )
            jvp_weighted_reference_sq += float(
                (weights.double() * reference.double().square()).sum()
            )
            jvp_weighted_error_l1 += float(
                (weights.double() * error.double().abs()).sum()
            )
            jvp_weighted_reference_l1 += float(
                (weights.double() * reference.double().abs()).sum()
            )
            jvp_sample_l1.append(
                _surface_sample_relative_l1_values(
                    error, reference, batch["geometry_center"]
                ).cpu()
            )
    cp_samples = torch.cat(cp_sample_l1).double()
    jvp_samples = torch.cat(jvp_sample_l1).double()
    return {
        "cp_global_relative_l2": math.sqrt(cp_error_sq / cp_reference_sq),
        "cp_surface_relative_l2": math.sqrt(
            cp_weighted_error_sq / cp_weighted_reference_sq
        ),
        "cp_surface_relative_l1": cp_weighted_error_l1 / cp_weighted_reference_l1,
        "cp_surface_sample_relative_l1_mean": float(cp_samples.mean()),
        "cp_surface_sample_relative_l1_median": float(cp_samples.median()),
        "centered_jvp_relative_l2": math.sqrt(jvp_error_sq / jvp_reference_sq),
        "centered_jvp_surface_relative_l2": math.sqrt(
            jvp_weighted_error_sq / jvp_weighted_reference_sq
        ),
        "centered_jvp_surface_relative_l1": (
            jvp_weighted_error_l1 / jvp_weighted_reference_l1
        ),
        "centered_jvp_surface_sample_relative_l1_mean": float(jvp_samples.mean()),
        "centered_jvp_surface_sample_relative_l1_median": float(jvp_samples.median()),
        "drag_mean_sample_relative_error": float(torch.cat(drag_relative).double().mean()),
        "lift_mean_sample_relative_error": float(torch.cat(lift_relative).double().mean()),
        "test_shape_count": 3 * len(dataset),
        "test_derivative_count": len(dataset),
    }

# Training triples expose the same three pressure endpoints but contain OU
# secants, not the held-out central-difference derivative target.
class LocalPairTripleDataset(Dataset[dict[str, Tensor]]):
    """Three nearby pressure fields in stable serialized endpoint slots.

    Training uses three OU neighbors without the generating base; validation
    retains its center and two neighbors. Only pressure endpoint arrays enter
    minibatches, so any stored latent/amplitude base is provenance, not input.
    """

    fields = tuple(
        [f"geometry_{suffix}" for suffix in SUFFIXES]
        + [f"pressure_{suffix}" for suffix in SUFFIXES]
        + [f"lift_{suffix}" for suffix in SUFFIXES]
        + [f"drag_{suffix}" for suffix in SUFFIXES]
    )

    def __init__(self, path: Path, *, dt_transport: dict | None = None) -> None:
        with np.load(path) as loaded:
            missing = set(self.fields) - set(loaded.files)
            if missing:
                raise KeyError(f"Missing local-triple fields in {path}: {sorted(missing)}")
            self.data = {
                name: torch.from_numpy(loaded[name]).to(torch.float32)
                for name in self.fields
            }
            self.beta = float(loaded["beta"])
            self.rho = float(loaded["rho"])
        if dt_transport is not None:
            from .transport import prepare_dt_edges

            self.data.update({name: torch.from_numpy(np.ascontiguousarray(values)).to(torch.float32)
                              for name, values in prepare_dt_edges(path, dt_transport).items()})
        lengths = {value.shape[0] for value in self.data.values()}
        if len(lengths) != 1:
            raise ValueError(f"Inconsistent local-triple lengths in {path}")

    def __len__(self) -> int:
        return self.data["geometry_center"].shape[0]

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {name: value[index] for name, value in self.data.items()}


def validate_training_layout(path: Path, config: dict[str, Any], arm: str) -> None:
    """Reject old base-containing data before starting the selected M=3 run."""
    settings = config.get("training_neighbors_without_base", {})
    if (settings.get("enabled") is not True or settings.get("count") != 3
            or settings.get("time") != 0.0025):
        raise ValueError("Training requires M=3 neighbors without base at t=0.0025; regenerate data")
    with np.load(path, allow_pickle=False) as archive:
        if arm in ("diol", "diol_dt"):
            required = {"training_layout", "endpoint_roles", "training_time", "rho", "beta"}
            if not required.issubset(archive.files):
                raise ValueError("DIOL training archive lacks no-base metadata; regenerate data")
            if (str(archive["training_layout"].item()) != "three_neighbors_without_base"
                    or archive["endpoint_roles"].tolist() != ["neighbor_1", "neighbor_2", "neighbor_3"]
                    or not math.isclose(float(archive["training_time"]), 0.0025, rel_tol=1e-12)
                    or not math.isclose(float(archive["rho"]), math.exp(-0.0025), rel_tol=1e-12)
                    or not math.isclose(float(archive["beta"]), math.sqrt(-math.expm1(-0.005)), rel_tol=1e-12)):
                raise ValueError("DIOL training archive does not match M=3 neighbors without base at t=0.0025")
        elif arm == "output":
            if (not {"sampling_kind", "endpoint_role"}.issubset(archive.files)
                    or str(archive["sampling_kind"].item()) != "independent_scrambled_sobol"
                    or str(archive["endpoint_role"].item()) != "independent_fno"):
                raise ValueError("FNO training requires the independent Sobol pool; regenerate data")
        else:
            raise ValueError(f"Unknown training arm: {arm}")


def _pairwise_midpoints(
    batch: dict[str, Tensor], edges: tuple[tuple[str, str], ...]
) -> tuple[Tensor, Tensor, Tensor]:
    """Stack midpoint geometries, geometry secants, and pressure secants.

    The model JVP is evaluated at each midpoint in the direction from the
    edge's left endpoint to its right endpoint.  The target is the matching
    SU2 pressure difference, so no SU2 derivative solve is needed.
    """

    midpoint = torch.cat(
        [
            0.5 * (batch[f"geometry_{left}"] + batch[f"geometry_{right}"])
            for left, right in edges
        ],
        dim=0,
    )
    geometry_delta = torch.cat(
        [
            batch[f"geometry_{right}"] - batch[f"geometry_{left}"]
            for left, right in edges
        ],
        dim=0,
    )
    pressure_delta = torch.cat(
        [
            batch[f"pressure_{right}"] - batch[f"pressure_{left}"]
            for left, right in edges
        ],
        dim=0,
    )
    return midpoint, geometry_delta, pressure_delta


def _relative_drag_l1(predicted: Tensor, target: Tensor, epsilon: float) -> Tensor:
    """Normalize each airfoil before averaging, never by a dataset statistic."""
    if predicted.shape != target.shape:
        raise ValueError(f"Drag shapes differ: {predicted.shape}, {target.shape}")
    return ((predicted - target).abs() / (target.abs() + epsilon)).mean()


def _drag_loss(
    predictions: tuple[Tensor, ...], batch: dict[str, Tensor],
    *, aoa_deg: float, epsilon: float,
) -> Tensor:
    return torch.stack([
        _relative_drag_l1(
            _pressure_force_coefficients_batch(
                batch[f"geometry_{suffix}"], prediction, aoa_deg
            )[1],
            batch[f"drag_{suffix}"], epsilon,
        )
        for suffix, prediction in zip(SUFFIXES, predictions, strict=True)
    ]).mean()


def _batch_losses(
    model: nn.Module,
    batch: dict[str, Tensor],
    *,
    method: Method,
    derivative_weight: float,
    edges: tuple[tuple[str, str], ...] = ALL_EDGES,
    drag_weight: float = 0.0,
    aoa_deg: float = 1.25,
    drag_epsilon: float = 1.0e-8,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Paper loss: pressure relative L1 plus weighted three-edge JVP loss.

    A drag term exists for other experiments, but the paper's wrapper always
    sets its weight to zero.  The output-only arm has zero JVP weight and is
    trained by the separate independent-point trainer.
    """
    predictions = model(
        torch.cat([batch[f"geometry_{suffix}"] for suffix in SUFFIXES], dim=0)
    ).chunk(len(SUFFIXES), dim=0)
    output_loss = torch.stack(
        [
            _surface_sample_relative_l1(
                prediction - batch[f"pressure_{suffix}"],
                batch[f"pressure_{suffix}"],
                batch[f"geometry_{suffix}"],
            )
            for suffix, prediction in zip(SUFFIXES, predictions, strict=True)
        ]
    ).mean()
    if method == "output":
        derivative_loss = output_loss.new_zeros(())
    else:
        if method == "diol_dt":
            midpoint, geometry_delta, pressure_delta = (
                torch.cat([batch[f"dt_{kind}_{left}_{right}"] for left, right in edges], dim=0)
                for kind in ("location", "direction", "target")
            )
        elif method == "diol":
            midpoint, geometry_delta, pressure_delta = _pairwise_midpoints(batch, edges)
        else:
            raise ValueError(f"Unsupported derivative method: {method}")
        # Differentiate the learned operator, not the SU2 solver.  torch.func
        # keeps the derivative path differentiable for optimizer updates.
        _, tangent = jvp(model, (midpoint,), (geometry_delta,))
        derivative_loss = _surface_sample_relative_l1(
            tangent - pressure_delta,
            pressure_delta,
            midpoint,
        )
    drag_loss = (
        _drag_loss(predictions, batch, aoa_deg=aoa_deg, epsilon=drag_epsilon)
        if drag_weight != 0.0 else output_loss.new_zeros(())
    )
    total = output_loss + derivative_weight * derivative_loss + drag_weight * drag_loss
    return total, output_loss, derivative_loss, drag_loss


def _device_batch(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {name: value.to(device, non_blocking=True) for name, value in batch.items()}


def _epoch(
    model: nn.Module,
    loader: DataLoader[dict[str, Tensor]],
    *,
    method: Method,
    derivative_weight: float,
    drag_weight: float,
    aoa_deg: float,
    drag_epsilon: float,
    edges: tuple[tuple[str, str], ...],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = np.zeros(4, dtype=np.float64)
    seen = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for cpu_batch in loader:
            batch = _device_batch(cpu_batch, device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            losses = _batch_losses(
                model,
                batch,
                method=method,
                derivative_weight=derivative_weight,
                edges=edges,
                drag_weight=drag_weight,
                aoa_deg=aoa_deg,
                drag_epsilon=drag_epsilon,
            )
            if optimizer is not None:
                losses[0].backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            batch_size = batch["geometry_center"].shape[0]
            totals += np.asarray([float(value.detach()) for value in losses]) * batch_size
            seen += batch_size
    if seen != len(loader.dataset):
        raise RuntimeError(f"Epoch consumed {seen}, expected {len(loader.dataset)}")
    totals /= seen
    return {
        "total": float(totals[0]),
        "output": float(totals[1]),
        "derivative": float(totals[2]),
        "drag": float(totals[3]),
    }


def _save_checkpoint(
    path: Path,
    model: PhysicalFNO1d,
    *,
    method: Method,
    model_kind: ModelKind,
    config: dict[str, Any],
    best_epoch: int,
    edge_mode: str,
    atomic: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
            "method": method,
            "model_kind": model_kind,
            "best_epoch": best_epoch,
            "model_config": model.core.config(),
            "state_dict": {
                name: value.detach().cpu() for name, value in model.state_dict().items()
            },
            "experiment_config": config,
            "training_data_kind": "three_neighbors_without_base",
            "local_secant_edge_mode": edge_mode,
    }
    if atomic:
        _save_torch_atomic(path, payload)
    else:
        torch.save(payload, path)


def _save_torch_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _capture_rng(generator: torch.Generator) -> dict[str, Any]:
    name, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, has_gauss, cached),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader_generator": generator.get_state(),
    }


def _restore_rng(state: dict[str, Any], generator: torch.Generator) -> None:
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    generator.set_state(state["loader_generator"])


def _cpu_state(model: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _fno_restart_plan(
    config: dict[str, Any], input_hashes: dict[str, str] | None,
    *, method: Method, device: torch.device, train_count: int,
    validation_count: int, test_count: int | None,
) -> dict[str, Any]:
    if input_hashes is None or set(input_hashes) != {"train", "validation", "test"}:
        raise ValueError("Restartable FNO requires train, validation, and test file hashes")
    encoded = json.dumps(config, sort_keys=True, allow_nan=False).encode("utf-8")
    return {
        "schema_version": 1,
        "model_kind": "fno",
        "method": method,
        "device": str(device),
        "config_sha256": hashlib.sha256(encoded).hexdigest(),
        "data_sha256": input_hashes,
        "train_triples": train_count,
        "validation_triples": validation_count,
        "test_triples": test_count,
    }


def _make_training_model(
    config: dict[str, Any], train: LocalPairTripleDataset, seed: int,
    model_kind: ModelKind,
) -> PhysicalFNO1d:
    if model_kind == "fno":
        return _make_model(config, train, seed)
    raise ValueError(f"Unsupported model kind: {model_kind}; this package contains the FNO experiment")

# Clear aliases for consumers that inspect centered-triple tests.
# The local-pair DIOL trainer reuses the same FNO constructor and locked-test
# metric implementation because both datasets expose center/minus/plus fields.
CenteredTripleDataset = TripleDataset
centered_metrics = _metrics



# Local-triple derivative-informed FNO training.
def _train_diol_method(
    method: Literal["diol", "diol_dt"],
    config: dict[str, Any],
    train: LocalPairTripleDataset,
    validation: LocalPairTripleDataset,
    test: CenteredTripleDataset | Path,
    *,
    output_dir: Path,
    device: torch.device,
    input_hashes: dict[str, str] | None = None,
    restartable_fno: bool = False,
) -> dict[str, Any]:
    if method not in ("diol", "diol_dt"):
        raise ValueError("The DIOL trainer supports only the three-point method")
    training_config = config["training"]
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model_kind = str(training_config.get("model_kind", "fno"))
    if model_kind != "fno":
        raise ValueError(f"Unsupported model kind: {model_kind}")
    restartable = restartable_fno
    model = _make_training_model(config, train, seed, model_kind).to(device)
    batch_size = int(training_config["batch_size_pairs"])
    epochs = int(training_config["epochs"])
    derivative_weight = float(training_config["lambda_df"])
    if not math.isfinite(derivative_weight) or derivative_weight < 0.0:
        raise ValueError("lambda_df must be finite and nonnegative")
    functional = training_config.get("functional_loss", {})
    drag_weight = float(functional.get("lambda_drag", 0.0))
    drag_epsilon = float(functional.get("drag_relative_epsilon", 1.0e-8))
    if not math.isfinite(drag_weight) or drag_weight < 0.0:
        raise ValueError("lambda_drag must be finite and nonnegative")
    if not math.isfinite(drag_epsilon) or drag_epsilon <= 0.0:
        raise ValueError("drag_relative_epsilon must be finite and positive")
    aoa_deg = float(config["su2"]["angle_of_attack_deg"])
    edge_mode = str(training_config.get("local_secant_edges", "all_three"))
    if edge_mode not in EDGE_MODES:
        raise ValueError(f"Unsupported local_secant_edges mode: {edge_mode}")
    edges = EDGE_MODES[edge_mode]
    base_lr = float(training_config["base_lr"])
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(training_config["weight_decay"]),
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    scheduler = _make_scheduler(
        optimizer,
        training_config,
        steps_per_epoch=len(train_loader),
        epochs=epochs,
    )
    history: list[dict[str, float]] = []
    best_value = math.inf
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    method_dir = output_dir / method
    start_epoch = 1
    elapsed_before = 0.0
    last_path = method_dir / "last.pt"
    if restartable:
        method_dir.mkdir(parents=True, exist_ok=True)
        plan_args = dict(
            method=method, device=device, train_count=len(train),
            validation_count=len(validation),
            test_count=None if isinstance(test, Path) else len(test),
        )
        plan = _fno_restart_plan(config, input_hashes, **plan_args)
        restart_label = "FNO"
        if last_path.exists():
            saved = torch.load(last_path, map_location="cpu", weights_only=True)
            if saved["plan"] != plan:
                raise ValueError(f"{restart_label} resume plan differs from last.pt; use a distinct output directory")
            completed_epoch = int(saved["completed_epoch"])
            if not 0 <= completed_epoch <= epochs:
                raise ValueError(f"{restart_label} resume epoch is outside the configured training run")
            model.load_state_dict(saved["model_state"])
            optimizer.load_state_dict(saved["optimizer_state"])
            if scheduler is None:
                if saved["scheduler_state"] is not None:
                    raise ValueError(f"{restart_label} resume scheduler differs from the configured scheduler")
            else:
                scheduler.load_state_dict(saved["scheduler_state"])
            _restore_rng(saved["rng_state"], generator)
            history = saved["history"]
            best_value = float(saved["best_validation_total"])
            best_epoch = int(saved["best_epoch"])
            best_state = saved["best_model_state"]
            elapsed_before = float(saved["elapsed_seconds"])
            if len(history) != completed_epoch or (
                completed_epoch and int(history[-1]["epoch"]) != completed_epoch
            ):
                raise ValueError(f"{restart_label} resume history does not match the completed epoch")
            start_epoch = completed_epoch + 1
        elif any((method_dir / name).exists() for name in ("best.pt", "history.json", "metrics.json")):
            raise RuntimeError(f"{restart_label} outputs exist without last.pt; inspect before restarting")
    started = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        train_values = _epoch(
            model,
            train_loader,
            method=method,
            derivative_weight=derivative_weight,
            drag_weight=drag_weight,
            aoa_deg=aoa_deg,
            drag_epsilon=drag_epsilon,
            edges=edges,
            device=device,
            optimizer=optimizer,
            scheduler=scheduler,
        )
        validation_values = _epoch(
            model,
            validation_loader,
            method=method,
            derivative_weight=derivative_weight,
            drag_weight=drag_weight,
            aoa_deg=aoa_deg,
            drag_epsilon=drag_epsilon,
            edges=edges,
            device=device,
            optimizer=None,
            scheduler=None,
        )
        if not all(math.isfinite(value) for value in [*train_values.values(), *validation_values.values()]):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        record = {
            "epoch": float(epoch),
            **{f"train_{key}": value for key, value in train_values.items()},
            **{f"validation_{key}": value for key, value in validation_values.items()},
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        if validation_values["total"] < best_value:
            best_value = validation_values["total"]
            best_epoch = epoch
            best_state = _cpu_state(model) if restartable else copy.deepcopy(
                {name: value.detach().cpu() for name, value in model.state_dict().items()}
            )
        if restartable:
            _save_torch_atomic(last_path, {
                "schema_version": 1,
                "plan": plan,
                "completed_epoch": epoch,
                "model_state": _cpu_state(model),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                "rng_state": _capture_rng(generator),
                "history": history,
                "best_validation_total": best_value,
                "best_epoch": best_epoch,
                "best_model_state": best_state,
                "elapsed_seconds": elapsed_before + time.perf_counter() - started,
            })
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"[{method}] epoch {epoch}/{epochs}: "
                f"train={train_values['total']:.5e} val={validation_values['total']:.5e} "
                f"val_Cp={validation_values['output']:.5e} "
                f"val_DF={validation_values['derivative']:.5e} "
                f"val_CD={validation_values['drag']:.5e}",
                flush=True,
            )
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    if isinstance(test, Path):
        test = CenteredTripleDataset(test)
    method_dir.mkdir(parents=True, exist_ok=True)
    _save_checkpoint(
        method_dir / "best.pt",
        model,
        method=method,
        model_kind=model_kind,
        config=config,
        best_epoch=best_epoch,
        edge_mode=edge_mode,
        atomic=restartable_fno,
    )
    if restartable_fno:
        _write_json_atomic(method_dir / "history.json", history)
    else:
        with (method_dir / "history.json").open("w", encoding="utf-8") as stream:
            json.dump(history, stream, indent=2)
            stream.write("\n")
    metrics: dict[str, Any] = {
        "method": method,
        "model_kind": model_kind,
        "seed": seed,
        "training_data_kind": "three_neighbors_without_base",
        "local_secant_edge_mode": edge_mode,
        "secants_per_triple": len(edges),
        "best_epoch": best_epoch,
        "validation_selection_loss": best_value,
        "training_wall_seconds": elapsed_before + time.perf_counter() - started,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "training_loss_kind": "surface_sample_relative_l1",
        "derivative_weight": derivative_weight,
        "drag_weight": drag_weight,
        "drag_loss_kind": "mean_per_airfoil_relative_l1_against_su2_CD",
        "drag_relative_epsilon": drag_epsilon,
        "drag_prediction": "differentiable_pressure_integral_from_predicted_Cp",
        "checkpoint_metric": "validation_total_loss",
        "optimizer": "Adam",
        "base_learning_rate": base_lr,
        "weight_decay": float(training_config["weight_decay"]),
        "scheduler": training_config["scheduler"],
        "steps_per_epoch": len(train_loader),
        "triples_per_epoch": len(train),
        "output_shapes_per_epoch": 3 * len(train),
        "secants_per_epoch": len(edges) * len(train),
        "beta": train.beta,
        "rho": train.rho,
        "test_sampling_kind": test.sampling_kind,
        "test_ou_time": test.ou_time,
        **centered_metrics(
            model,
            test,
            batch_size=batch_size,
            device=device,
            aoa_deg=aoa_deg,
        ),
    }
    metrics["test_cp_loss"] = metrics["cp_surface_sample_relative_l1_mean"]
    metrics["test_diol_loss"] = metrics[
        "centered_jvp_surface_sample_relative_l1_mean"
    ]
    # Report the exact training normalization in addition to the unchanged
    # locked-test CD metric (which uses a machine-epsilon denominator floor).
    drag_sum = 0.0
    with torch.no_grad():
        for cpu_batch in DataLoader(test, batch_size=batch_size, shuffle=False):
            batch = _device_batch(cpu_batch, device)
            predictions = model(torch.cat([
                batch[f"geometry_{suffix}"] for suffix in SUFFIXES
            ])).chunk(len(SUFFIXES))
            drag_sum += float(_drag_loss(
                predictions, batch, aoa_deg=aoa_deg, epsilon=drag_epsilon
            )) * batch["geometry_center"].shape[0]
    metrics["test_drag_loss"] = drag_sum / len(test)
    metrics["test_total_loss"] = (
        float(metrics["test_cp_loss"])
        + derivative_weight * float(metrics["test_diol_loss"])
        + drag_weight * float(metrics["test_drag_loss"])
    )
    if input_hashes is not None:
        # Bind a selected checkpoint to the exact local subset used for this
        # run. Downstream ensemble evaluation and optimization reject a stale
        # best.pt copied into a new data directory.
        metrics["data_sha256"] = input_hashes
        metrics["checkpoint_sha256"] = _sha256(method_dir / "best.pt")
    if restartable_fno:
        _write_json_atomic(method_dir / "metrics.json", metrics)
    else:
        with (method_dir / "metrics.json").open("w", encoding="utf-8") as stream:
            json.dump(metrics, stream, indent=2)
            stream.write("\n")
    return metrics


def train_diol_fno(args: argparse.Namespace) -> dict[str, Any]:
    """Run one DIOL training job, preserving epoch-level restart semantics."""
    with args.config.open(encoding="utf-8") as stream:
        config = json.load(stream)
    requested_methods = getattr(args, "methods", None)
    method = "diol" if requested_methods is None else requested_methods[0] if len(requested_methods) == 1 else None
    if method not in ("diol", "diol_dt"):
        raise ValueError("Choose exactly one DIOL method: diol (chord) or diol_dt")
    validate_training_layout(args.dataset_dir / "train.npz", config, method)
    config["training"]["methods"] = [method]
    if args.epochs is not None:
        config["training"]["epochs"] = int(args.epochs)
    if args.seed is not None:
        config["seed"] = int(args.seed)
    if args.edge_mode is not None:
        config["training"]["local_secant_edges"] = args.edge_mode
    if getattr(args, "model_kind", None) is not None:
        config["training"]["model_kind"] = args.model_kind
    if getattr(args, "lambda_df", None) is not None:
        config["training"]["lambda_df"] = args.lambda_df
    if args.lambda_drag is not None:
        config["training"].setdefault("functional_loss", {})["lambda_drag"] = args.lambda_drag
    model_kind = str(config["training"].get("model_kind", "fno"))
    if model_kind != "fno":
        raise ValueError(f"Unsupported model kind: {model_kind}")
    restartable_fno = bool(getattr(args, "restartable_fno", False))
    if restartable_fno and model_kind != "fno":
        raise ValueError("--restartable-fno requires --model-kind fno")
    transport = None
    config["training"]["derivative_geometry"] = {"method": "central_chord", "direction_scale": 1.0}
    if method == "diol_dt":
        from .transport import fit_geometry_transport

        transport, record = fit_geometry_transport(args.dataset_dir / "train.npz")
        record.update(method="central_dt", direction_scale=0.5,
                      implementation_sha256=_sha256(Path(__file__).with_name("transport.py")))
        config["training"]["derivative_geometry"] = record
    resolved_path = args.output_dir / "config.resolved.json"
    input_hashes = None
    if restartable_fno:
        dataset_dir = args.dataset_dir.resolve()
        output_dir = args.output_dir.resolve()
        if output_dir == dataset_dir or output_dir.is_relative_to(dataset_dir):
            raise ValueError("Restartable FNO output directory must be separate from the dataset")
        if resolved_path.exists():
            with resolved_path.open(encoding="utf-8") as stream:
                if json.load(stream) != config:
                    raise ValueError("Restartable FNO config differs; use a distinct output directory")
        input_hashes = {
            split: _sha256(args.dataset_dir / f"{split}.npz")
            for split in ("train", "validation", "test")
        }
    train = LocalPairTripleDataset(args.dataset_dir / "train.npz", dt_transport=transport)
    validation = LocalPairTripleDataset(args.dataset_dir / "validation.npz", dt_transport=transport)
    test = CenteredTripleDataset(args.dataset_dir / "test.npz")
    resolved_device = (
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if args.device == "auto" else args.device
    device = torch.device(resolved_device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not restartable_fno:
        with resolved_path.open("w", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2)
            stream.write("\n")
    elif not resolved_path.exists():
        _write_json_atomic(resolved_path, config)
    result = {
        "dataset_dir": str(args.dataset_dir.resolve()),
        "device": str(device),
        "seed": int(config["seed"]),
        "epochs": int(config["training"]["epochs"]),
        "edge_mode": str(config["training"]["local_secant_edges"]),
        "model_kind": str(config["training"].get("model_kind", "fno")),
        "methods": {
            method: _train_diol_method(
                method,
                config,
                train,
                validation,
                test,
                output_dir=args.output_dir,
                device=device,
                **({"input_hashes": input_hashes} if input_hashes is not None else {}),
                **({"restartable_fno": True} if restartable_fno else {}),
            )
        },
    }
    if restartable_fno:
        _write_json_atomic(args.output_dir / "comparison.json", result)
    else:
        with (args.output_dir / "comparison.json").open("w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


@contextlib.contextmanager
def _fno_training_lock(output_dir: Path) -> Iterator[None]:
    """Prevent concurrent restartable FNO processes from sharing an output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "training.lock").open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Another restartable FNO training process owns this output directory") from error
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Another restartable FNO training process owns this output directory") from error
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)



# Independent-point output-only FNO training.
EXPECTED_TRAIN_POINTS = 3072
SUPPORTED_TRAIN_POINTS = (3072, 6144, 12288, 24576)


class PointDataset(Dataset[dict[str, Tensor]]):
    """One geometry, pressure field, lift, and drag per independent sample."""

    fields = ("geometry", "pressure", "lift", "drag")

    def __init__(self, path: Path, *, expected_count: int = EXPECTED_TRAIN_POINTS) -> None:
        with np.load(path, allow_pickle=False) as loaded:
            missing = set(self.fields) - set(loaded.files)
            if missing:
                raise KeyError(f"Missing point fields in {path}: {sorted(missing)}")
            self.data = {
                name: torch.from_numpy(loaded[name]).to(torch.float32)
                for name in self.fields
            }
        geometry = self.data["geometry"]
        pressure = self.data["pressure"]
        count = int(geometry.shape[0])
        if count != expected_count:
            raise ValueError(f"Expected {expected_count} independent points, found {count}")
        if geometry.ndim != 3 or geometry.shape[1] != 3:
            raise ValueError("geometry must have shape [N, 3, surface_points]")
        if pressure.shape != (count, 2, geometry.shape[-1]):
            raise ValueError("pressure must have shape [N, 2, surface_points]")
        for name in ("lift", "drag"):
            if self.data[name].shape != (count,):
                raise ValueError(f"{name} must have shape [N]")
        if any(not torch.isfinite(value).all() for value in self.data.values()):
            raise ValueError("Point data contain a nonfinite value")

    def __len__(self) -> int:
        return self.data["geometry"].shape[0]

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {name: value[index] for name, value in self.data.items()}


def _write_output_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def _make_point_model(config: dict[str, Any], train: PointDataset, seed: int) -> PhysicalFNO1d:
    torch.manual_seed(seed)
    model_config = config["model"]
    core = FNO1d(
        modes=int(model_config["modes"]),
        width=int(model_config["width"]),
        in_channels=int(model_config["input_channels"]),
        out_channels=int(model_config["output_channels"]),
        layers=int(model_config["layers"]),
        padding=int(model_config["padding"]),
        projection_width=int(model_config["projection_width"]),
    )
    input_mean, input_scale = channel_statistics([train.data["geometry"]])
    output_mean, output_scale = channel_statistics([train.data["pressure"]])
    return PhysicalFNO1d(
        core,
        input_mean=input_mean,
        input_scale=input_scale,
        output_mean=output_mean,
        output_scale=output_scale,
    )


def _epoch_points(
    model: nn.Module,
    loader: DataLoader[dict[str, Tensor]],
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
) -> dict[str, float]:
    model.train(optimizer is not None)
    total = 0.0
    seen = 0
    context = torch.enable_grad() if optimizer is not None else torch.no_grad()
    with context:
        for cpu_batch in loader:
            batch = _device_batch(cpu_batch, device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            pressure = batch["pressure"]
            geometry = batch["geometry"]
            loss = _surface_sample_relative_l1(
                model(geometry) - pressure, pressure, geometry
            )
            if optimizer is not None:
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            size = geometry.shape[0]
            total += float(loss.detach()) * size
            seen += size
    if seen != len(loader.dataset):
        raise RuntimeError(f"Epoch consumed {seen}, expected {len(loader.dataset)}")
    value = total / seen
    return {"total": value, "output": value, "derivative": 0.0, "drag": 0.0}


def _epoch_validation(
    model: nn.Module,
    loader: DataLoader[dict[str, Tensor]],
    *,
    device: torch.device,
    aoa_deg: float,
) -> dict[str, float]:
    model.eval()
    total = 0.0
    seen = 0
    with torch.no_grad():
        for cpu_batch in loader:
            batch = _device_batch(cpu_batch, device)
            loss = _batch_losses(
                model, batch, method="output", derivative_weight=0.0,
                drag_weight=0.0, aoa_deg=aoa_deg,
            )[0]
            size = batch["geometry_center"].shape[0]
            total += float(loss) * size
            seen += size
    if seen != len(loader.dataset):
        raise RuntimeError(f"Validation consumed {seen}, expected {len(loader.dataset)}")
    value = total / seen
    return {"total": value, "output": value, "derivative": 0.0, "drag": 0.0}


def _save_output_best(
    path: Path, model: PhysicalFNO1d, *, config: dict[str, Any], best_epoch: int,
    train_points: int, point_batch_size: int, steps_per_epoch: int,
) -> None:
    _save_torch_atomic(path, {
        "method": "output",
        "model_kind": "fno",
        "best_epoch": best_epoch,
        "model_config": model.core.config(),
        "state_dict": _cpu_state(model),
        "experiment_config": config,
        "training_data_kind": "selected_single_points",
        "train_points": train_points,
        "point_batch_size": point_batch_size,
        "steps_per_epoch": steps_per_epoch,
    })


def _output_test_metrics(
    model: PhysicalFNO1d, test: CenteredTripleDataset, *,
    triple_batch_size: int, device: torch.device, aoa_deg: float,
) -> dict[str, Any]:
    metrics: dict[str, Any] = centered_metrics(
        model, test, batch_size=triple_batch_size, device=device, aoa_deg=aoa_deg,
    )
    metrics["test_cp_loss"] = metrics["cp_surface_sample_relative_l1_mean"]
    metrics["test_diol_loss"] = metrics["centered_jvp_surface_sample_relative_l1_mean"]
    drag_sum = 0.0
    model.eval()
    with torch.no_grad():
        for cpu_batch in DataLoader(test, batch_size=triple_batch_size, shuffle=False):
            batch = _device_batch(cpu_batch, device)
            predictions = model(torch.cat([
                batch[f"geometry_{suffix}"] for suffix in SUFFIXES
            ])).chunk(len(SUFFIXES))
            drag_sum += float(_drag_loss(
                predictions, batch, aoa_deg=aoa_deg, epsilon=1.0e-8,
            )) * batch["geometry_center"].shape[0]
    metrics["test_drag_loss"] = drag_sum / len(test)
    metrics["test_total_loss"] = float(metrics["test_cp_loss"])
    return metrics


def _train_output_method(
    config: dict[str, Any], train: PointDataset, validation: LocalPairTripleDataset,
    test_path: Path, *, output_dir: Path, device: torch.device,
    input_hashes: dict[str, str], expected_train_points: int = EXPECTED_TRAIN_POINTS,
) -> dict[str, Any]:
    training = config["training"]
    if len(train) != expected_train_points:
        raise ValueError(f"Expected {expected_train_points} training points, found {len(train)}")
    if str(training.get("model_kind", "fno")) != "fno":
        raise ValueError("The single-point trainer requires an FNO")
    if float(training.get("functional_loss", {}).get("lambda_drag", 0.0)) != 0.0:
        raise ValueError("The pointwise comparison requires lambda_drag=0")
    seed = int(config["seed"])
    epochs = int(training["epochs"])
    triple_batch_size = int(training["batch_size_pairs"])
    point_batch_size = 3 * triple_batch_size
    if epochs <= 0 or triple_batch_size <= 0 or len(train) % point_batch_size:
        raise ValueError("Positive epochs and an exact point batch partition are required")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = _make_point_model(config, train, seed).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(training["base_lr"]),
        weight_decay=float(training["weight_decay"]),
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train, batch_size=point_batch_size, shuffle=True, generator=generator,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation, batch_size=triple_batch_size, shuffle=False,
        pin_memory=device.type == "cuda",
    )
    scheduler = _make_scheduler(
        optimizer, training, steps_per_epoch=len(train_loader), epochs=epochs,
    )
    if len(train_loader) != expected_train_points // point_batch_size:
        raise ValueError("Optimizer steps do not match the fixed point count")
    plan = {
        "schema_version": 1,
        "method": "output",
        "model_kind": "fno",
        "device": str(device),
        "config_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest(),
        "data_sha256": input_hashes,
        "train_points": len(train),
        "validation_triples": len(validation),
        "point_batch_size": point_batch_size,
        "steps_per_epoch": len(train_loader),
        "epochs": epochs,
    }
    method_dir = output_dir / "output"
    method_dir.mkdir(parents=True, exist_ok=True)
    last_path = method_dir / "last.pt"
    history: list[dict[str, float]] = []
    best_value = math.inf
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    elapsed_before = 0.0
    start_epoch = 1
    if last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        if saved["plan"] != plan:
            raise ValueError("Resume plan differs from last.pt; use a distinct output directory")
        completed = int(saved["completed_epoch"])
        if not 0 <= completed <= epochs:
            raise ValueError("Saved epoch lies outside the configured run")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        if scheduler is None:
            if saved["scheduler_state"] is not None:
                raise ValueError("Saved scheduler differs from the configured scheduler")
        else:
            scheduler.load_state_dict(saved["scheduler_state"])
        _restore_rng(saved["rng_state"], generator)
        history = saved["history"]
        best_value = float(saved["best_validation_total"])
        best_epoch = int(saved["best_epoch"])
        best_state = saved["best_model_state"]
        elapsed_before = float(saved["elapsed_seconds"])
        if len(history) != completed or (
            completed and int(history[-1]["epoch"]) != completed
        ):
            raise ValueError("Resume history does not match the saved epoch")
        start_epoch = completed + 1
    elif any((method_dir / name).exists() for name in ("best.pt", "metrics.json")):
        raise RuntimeError("Output files exist without last.pt; inspect before restarting")
    aoa_deg = float(config["su2"]["angle_of_attack_deg"])
    started = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        train_values = _epoch_points(
            model, train_loader, device=device, optimizer=optimizer, scheduler=scheduler,
        )
        validation_values = _epoch_validation(
            model, validation_loader, device=device, aoa_deg=aoa_deg,
        )
        if not all(math.isfinite(v) for v in (*train_values.values(), *validation_values.values())):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        history.append({
            "epoch": float(epoch),
            **{f"train_{key}": value for key, value in train_values.items()},
            **{f"validation_{key}": value for key, value in validation_values.items()},
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        })
        if validation_values["total"] < best_value:
            best_value = validation_values["total"]
            best_epoch = epoch
            best_state = _cpu_state(model)
        _save_torch_atomic(last_path, {
            "schema_version": 1,
            "plan": plan,
            "completed_epoch": epoch,
            "model_state": _cpu_state(model),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "rng_state": _capture_rng(generator),
            "history": history,
            "best_validation_total": best_value,
            "best_epoch": best_epoch,
            "best_model_state": best_state,
            "elapsed_seconds": elapsed_before + time.perf_counter() - started,
        })
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"[output] epoch {epoch}/{epochs}: "
                f"train={train_values['total']:.5e} "
                f"val={validation_values['total']:.5e}", flush=True,
            )
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    _save_output_best(
        method_dir / "best.pt", model, config=config, best_epoch=best_epoch,
        train_points=len(train), point_batch_size=point_batch_size,
        steps_per_epoch=len(train_loader),
    )
    _write_output_json(method_dir / "history.json", history)
    test = CenteredTripleDataset(test_path)
    metrics: dict[str, Any] = {
        "method": "output",
        "model_kind": "fno",
        "seed": seed,
        "training_data_kind": "selected_single_points",
        "best_epoch": best_epoch,
        "validation_selection_loss": best_value,
        "training_wall_seconds": elapsed_before + time.perf_counter() - started,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "training_loss_kind": "surface_sample_relative_l1",
        "derivative_weight": 0.0,
        "drag_weight": 0.0,
        "checkpoint_metric": "validation_total_loss",
        "optimizer": "Adam",
        "base_learning_rate": float(training["base_lr"]),
        "weight_decay": float(training["weight_decay"]),
        "scheduler": training["scheduler"],
        "steps_per_epoch": len(train_loader),
        "points_per_epoch": len(train),
        "point_batch_size": point_batch_size,
        "validation_triples": len(validation),
        "validation_output_shapes": 3 * len(validation),
        "test_sampling_kind": test.sampling_kind,
        "test_ou_time": test.ou_time,
        "data_sha256": input_hashes,
        "checkpoint_sha256": _sha256(method_dir / "best.pt"),
        **_output_test_metrics(
            model, test, triple_batch_size=triple_batch_size, device=device,
            aoa_deg=aoa_deg,
        ),
    }
    _write_output_json(method_dir / "metrics.json", metrics)
    return metrics


def train_output_fno(args: argparse.Namespace) -> dict[str, Any]:
    expected_train_points = int(args.expected_train_points)
    if expected_train_points not in SUPPORTED_TRAIN_POINTS:
        raise ValueError(f"Supported point counts are {SUPPORTED_TRAIN_POINTS}")
    with args.config.open(encoding="utf-8") as stream:
        config = json.load(stream)
    validate_training_layout(args.train_npz, config, "output")
    config["training"]["methods"] = ["output"]
    config["training"]["model_kind"] = "fno"
    config["training"]["epochs"] = int(args.epochs)
    config["training"]["lambda_df"] = 0.0
    config["training"].setdefault("functional_loss", {})["lambda_drag"] = 0.0
    if args.seed is not None:
        config["seed"] = int(args.seed)
    train_path = args.train_npz.resolve()
    validation_path = args.validation_npz.resolve()
    test_path = args.test_npz.resolve()
    input_hashes = {
        "train": _sha256(train_path),
        "validation": _sha256(validation_path),
        "test": _sha256(test_path),
    }
    resolved_path = args.output_dir / "config.resolved.json"
    if resolved_path.exists():
        with resolved_path.open(encoding="utf-8") as stream:
            if json.load(stream) != config:
                raise ValueError("Resolved config differs; use a distinct output directory")
    else:
        _write_output_json(resolved_path, config)
    train = PointDataset(train_path, expected_count=expected_train_points)
    validation = LocalPairTripleDataset(validation_path)
    resolved_device = (
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if args.device == "auto" else args.device
    device = torch.device(resolved_device)
    metrics = _train_output_method(
        config, train, validation, test_path, output_dir=args.output_dir,
        device=device, input_hashes=input_hashes,
        expected_train_points=expected_train_points,
    )
    result = {
        "method": "output",
        "dataset_files": {
            "train": str(train_path),
            "validation": str(validation_path),
            "test": str(test_path),
        },
        "data_sha256": input_hashes,
        "device": str(device),
        "seed": int(config["seed"]),
        "epochs": int(config["training"]["epochs"]),
        "metrics": metrics,
    }
    _write_output_json(args.output_dir / "comparison.json", result)
    return result


