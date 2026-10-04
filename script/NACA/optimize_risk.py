"""Run the risk-only NACA0012 FNO design search on a fresh local experiment.

Run ``search`` to optimize all eight (scale, training arm) ensembles using
their newly trained five-member checkpoints. Each completed SLSQP start is saved,
so an interrupted search resumes at the next start. Only after every group's
search is complete are all eight candidate selections and search hashes frozen.
``verify`` can then run SU2 once for each selected candidate; its results never
change the surrogate selection. Neither command reads the held-out test split
or queries nearest training samples during optimization.

The search reads the generated configuration, source manifest, subset plan,
one DIOL geometry subset, and the 40 trained model weights from one run root.
An SU2 installation and case assets are needed only for ``verify``.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Callable, Iterator

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
import torch
from torch import Tensor, nn


# Direct script execution starts with script/NACA on sys.path. Add the repo
# root so imports use this portable package.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from script.NACA.data_utility import _read_numeric_csv, canonicalize_surface
from script.NACA.train_utility import _surface_quadrature_weights

DEFAULT_DATA_ROOT = REPOSITORY_ROOT / "data" / "NACA" / "data"
DEFAULT_OUTPUT_ROOT = DEFAULT_DATA_ROOT / "optimization_risk_8starts_3sigma"
SCALES = (1, 2, 4, 8)
ARMS = ("diol", "output")
SOURCE_TRAIN_TRIPLES = 24576
SOURCE_CANDIDATE_CAP = 32768
SEEDS = (20260920, 20260921, 20260922, 20260923, 20260924)
TRAINING_BOUND = 0.005
SEARCH_BOUND = 0.0025
NORMALIZED_BOUND = SEARCH_BOUND / TRAINING_BOUND
DIMENSION = 38
SOBOL_SEED = 20260921
SOBOL_STARTS = 7
HISTORICAL_IMPORTED_SOURCE_STARTS = 65
MAX_ITERATIONS = 100
FTOL = 1.0e-9
RISK_MULTIPLIER = 3.0
# A public, predeclared conditioning scale. It is not fitted to this run.
DRAG_SCALE = 0.02
FEASIBILITY_TOLERANCE = 1.0e-6
SCALAR_KEYS = (
    "mean_drag", "std_drag", "robust_drag", "mean_lift", "std_lift",
    "conservative_lift", "mean_moment_z", "std_moment_z",
    "conservative_moment_z", "maximum_thickness", "objective",
    "cp_surface_relative_l1_disagreement",
)


@dataclass(frozen=True)
class SearchSettings:
    sobol_starts: int = SOBOL_STARTS
    risk_multiplier: float = RISK_MULTIPLIER

    def __post_init__(self) -> None:
        if (isinstance(self.sobol_starts, bool)
                or not isinstance(self.sobol_starts, int)
                or self.sobol_starts != SOBOL_STARTS):
            raise ValueError(f"sobol_starts is fixed at {SOBOL_STARTS}")
        if self.risk_multiplier not in (2.0, 3.0):
            raise ValueError("risk_multiplier must be 2 or 3")


DEFAULT_SETTINGS = SearchSettings()


def _objective_label(settings: SearchSettings) -> str:
    return f"mean(CD)+{settings.risk_multiplier:g}*sample_std(CD)"


def fit_normalized_geometry_map(
    dataset_path: Path,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit geometry = baseline + normalized_coefficient @ basis."""
    with np.load(dataset_path) as data:
        if "xi_0" in data:
            coefficients = np.concatenate([data["xi_0"], data["xi_1"]], axis=0)
            geometry = np.concatenate(
                [data["geometry_0"], data["geometry_1"]], axis=0
            )
        elif "amplitude_center" in data:
            physical_bound = float(data["uniform_bound_chords"])
            coefficients = np.concatenate(
                [
                    data["amplitude_center"],
                    data["amplitude_minus"],
                    data["amplitude_plus"],
                ],
                axis=0,
            ) / physical_bound
            geometry = np.concatenate(
                [
                    data["geometry_center"],
                    data["geometry_minus"],
                    data["geometry_plus"],
                ],
                axis=0,
            )
        else:
            raise KeyError(
                "Expected either paired xi_0/xi_1 fields or centered-triple "
                "amplitude_center/minus/plus fields"
            )
        baseline = data["baseline_geometry"].copy()
    displacement = (geometry - baseline).reshape(coefficients.shape[0], -1)
    basis_flat, _, rank, _ = np.linalg.lstsq(coefficients, displacement, rcond=None)
    if rank != coefficients.shape[1]:
        raise RuntimeError("Geometry fit is rank deficient")
    residual = float(
        np.linalg.norm(coefficients @ basis_flat - displacement)
        / max(np.linalg.norm(displacement), np.finfo(float).tiny)
    )
    return baseline, basis_flat.reshape(coefficients.shape[1], *baseline.shape), residual


def pressure_functionals_torch(
    geometry: Tensor,
    pressure: Tensor,
    *,
    aoa_deg: float,
    moment_reference_x: float,
    moment_reference_y: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return pressure-integrated CL, CD and CMz on the canonical surface."""
    x = torch.cat([geometry[2].flip(0), geometry[2]])
    y = torch.cat([geometry[1].flip(0), geometry[0]])
    cp = torch.cat([pressure[1].flip(0), pressure[0]])
    next_x = torch.roll(x, -1)
    next_y = torch.roll(y, -1)
    next_cp = torch.roll(cp, -1)
    delta_x = next_x - x
    delta_y = next_y - y
    delta_cp = next_cp - cp
    orientation = torch.sign(
        torch.sum(x.detach() * next_y.detach() - next_x.detach() * y.detach())
    )

    cp_midpoint = 0.5 * (cp + next_cp)
    force_x = -orientation * torch.sum(cp_midpoint * delta_y)
    force_y = orientation * torch.sum(cp_midpoint * delta_x)
    angle = math.radians(aoa_deg)
    drag = force_x * math.cos(angle) + force_y * math.sin(angle)
    lift = -force_x * math.sin(angle) + force_y * math.cos(angle)

    radial_tangent_0 = (
        (x - moment_reference_x) * delta_x
        + (y - moment_reference_y) * delta_y
    )
    radial_tangent_slope = delta_x.square() + delta_y.square()
    moment_z = orientation * torch.sum(
        cp * radial_tangent_0
        + 0.5 * (cp * radial_tangent_slope + delta_cp * radial_tangent_0)
        + (1.0 / 3.0) * delta_cp * radial_tangent_slope
    )
    return lift, drag, moment_z


def ensemble_mean_std(values: Tensor) -> tuple[Tensor, Tensor]:
    """Sample spread with the optimizer's smooth numerical floor."""
    if values.shape[0] < 2:
        raise ValueError("At least two independent members are required")
    mean = values.mean(dim=0)
    variance = (values - mean).square().sum(dim=0) / (values.shape[0] - 1)
    return mean, torch.sqrt(variance + 1.0e-16)


class EnsembleProblem:
    """Differentiable five-member mean(CD) plus weighted sample-std(CD) search."""

    def __init__(
        self,
        models: list[nn.Module],
        baseline: np.ndarray,
        basis: np.ndarray,
        *,
        lift_min: float,
        moment_min: float,
        thickness_min: float,
        aoa_deg: float,
        drag_reference: float,
        device: torch.device,
        uncertainty_multiplier: float = RISK_MULTIPLIER,
    ) -> None:
        if len(models) != len(SEEDS):
            raise ValueError(f"Risk optimization requires {len(SEEDS)} ensemble members")
        self.models = [model.to(device).eval() for model in models]
        self.lift_min = lift_min
        self.moment_min = moment_min
        self.thickness_min = thickness_min
        self.aoa_deg = aoa_deg
        if not math.isfinite(drag_reference) or drag_reference <= 0:
            raise ValueError("Drag objective scale must be finite and positive")
        self.drag_reference = float(drag_reference)
        self.device = device
        if not math.isfinite(uncertainty_multiplier) or uncertainty_multiplier < 0:
            raise ValueError("Uncertainty multiplier must be finite and nonnegative")
        self.uncertainty_multiplier = float(uncertainty_multiplier)
        self._baseline = torch.as_tensor(baseline, dtype=torch.float32, device=device)
        self._basis = torch.as_tensor(basis, dtype=torch.float32, device=device)
        self._cache_x: np.ndarray | None = None
        self._cache: dict[str, Any] | None = None

    def _evaluate_uncached(self, normalized_dv: np.ndarray) -> dict[str, Any]:
        dv = torch.tensor(
            normalized_dv,
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        geometry = self._baseline + torch.einsum("d,dcn->cn", dv, self._basis)
        pressures = [model(geometry.unsqueeze(0))[0] for model in self.models]
        member_scalars = [
            pressure_functionals_torch(
                geometry,
                pressure,
                aoa_deg=self.aoa_deg,
                moment_reference_x=0.25,
                moment_reference_y=0.0,
            )
            for pressure in pressures
        ]
        lifts = torch.stack([values[0] for values in member_scalars])
        drags = torch.stack([values[1] for values in member_scalars])
        moments = torch.stack([values[2] for values in member_scalars])
        thickness = torch.max(geometry[0] - geometry[1])
        mean_drag = drags.mean()
        _, std_drag = ensemble_mean_std(drags)
        mean_lift, std_lift = ensemble_mean_std(lifts)
        mean_moment, std_moment = ensemble_mean_std(moments)
        robust_drag = mean_drag + self.uncertainty_multiplier * std_drag
        conservative_lift = mean_lift - self.uncertainty_multiplier * std_lift
        conservative_moment = mean_moment - self.uncertainty_multiplier * std_moment

        weights = _surface_quadrature_weights(geometry.unsqueeze(0))[0]
        pressure_stack = torch.stack(pressures)
        pressure_scale = pressure_stack.abs().mean(dim=0)
        pairwise_pressure_difference = torch.stack(
            [
                (pressures[first] - pressures[second]).abs()
                for first in range(len(pressures))
                for second in range(first + 1, len(pressures))
            ]
        ).mean(dim=0)
        pressure_disagreement = (
            (weights * pairwise_pressure_difference).sum()
            / (weights * pressure_scale).sum().clamp_min(torch.finfo(torch.float32).eps)
        )

        objective = robust_drag / self.drag_reference
        constraint_tensors = [
            (conservative_lift - self.lift_min) / self.lift_min,
            (conservative_moment - self.moment_min) / 0.03,
            (thickness - self.thickness_min) / self.thickness_min,
        ]
        objective_gradient = torch.autograd.grad(
            objective, dv, retain_graph=True
        )[0]
        constraint_gradients = [
            torch.autograd.grad(
                value,
                dv,
                retain_graph=index < len(constraint_tensors) - 1,
            )[0]
            for index, value in enumerate(constraint_tensors)
        ]
        return {
            "geometry": geometry.detach().cpu().numpy().astype(np.float64),
            "pressures": [
                pressure.detach().cpu().numpy().astype(np.float64)
                for pressure in pressures
            ],
            "member_lifts": lifts.detach().cpu().numpy().astype(np.float64),
            "member_drags": drags.detach().cpu().numpy().astype(np.float64),
            "member_moments": moments.detach().cpu().numpy().astype(np.float64),
            "mean_drag": float(mean_drag.detach()),
            "std_drag": float(std_drag.detach()),
            "mean_lift": float(mean_lift.detach()),
            "std_lift": float(std_lift.detach()),
            "mean_moment_z": float(mean_moment.detach()),
            "std_moment_z": float(std_moment.detach()),
            "robust_drag": float(robust_drag.detach()),
            "conservative_lift": float(conservative_lift.detach()),
            "conservative_moment_z": float(conservative_moment.detach()),
            "objective": float(objective.detach()),
            "objective_gradient": objective_gradient.detach().cpu().numpy().astype(np.float64),
            "maximum_thickness": float(thickness.detach()),
            "constraints": np.asarray(
                [float(value.detach()) for value in constraint_tensors], dtype=np.float64
            ),
            "constraint_jacobian": np.stack(
                [value.detach().cpu().numpy() for value in constraint_gradients]
            ).astype(np.float64),
            "cp_surface_relative_l1_disagreement": float(
                pressure_disagreement.detach()
            ),
        }

    def evaluate(self, normalized_dv: np.ndarray) -> dict[str, Any]:
        values = np.asarray(normalized_dv, dtype=np.float64)
        if self._cache_x is None or not np.array_equal(values, self._cache_x):
            self._cache_x = values.copy()
            self._cache = self._evaluate_uncached(values)
        assert self._cache is not None
        return self._cache

    def objective(self, normalized_dv: np.ndarray) -> float:
        return self.evaluate(normalized_dv)["objective"]

    def objective_jacobian(self, normalized_dv: np.ndarray) -> np.ndarray:
        return self.evaluate(normalized_dv)["objective_gradient"]

    def constraints(self, normalized_dv: np.ndarray) -> np.ndarray:
        return self.evaluate(normalized_dv)["constraints"]

    def constraints_jacobian(self, normalized_dv: np.ndarray) -> np.ndarray:
        return self.evaluate(normalized_dv)["constraint_jacobian"]


def _su2_surface_maximum_thickness(endpoint_dir: Path) -> float:
    """Resolve the official thickness constraint on the SU2 surface mesh."""
    surface = _read_numeric_csv(endpoint_dir / "surface_flow.csv")
    dense_geometry, _ = canonicalize_surface(surface, points_per_branch=8192)
    return float(np.max(dense_geometry[0] - dense_geometry[1]))


def _physical_margins(
    *,
    lift: float,
    moment_z: float,
    maximum_thickness: float,
    lift_min: float,
    moment_min: float,
    maximum_thickness_min: float,
) -> dict[str, float]:
    return {
        "lift": lift - lift_min,
        "moment_z": moment_z - moment_min,
        "maximum_thickness": maximum_thickness - maximum_thickness_min,
    }


def _is_feasible(margins: dict[str, float], tolerance: float = 1.0e-4) -> bool:
    return all(value >= -tolerance for value in margins.values())


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json_atomic(path: Path, document: dict[str, Any]) -> None:
    """Replace only a complete JSON document, keeping restart files valid."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False)
               + "\n")
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_once(path: Path, document: dict[str, Any]) -> None:
    """A frozen artifact is immutable even if the command is rerun."""
    if path.exists():
        if _read_json(path) != document:
            raise ValueError(f"Frozen file differs from current inputs: {path}")
        return
    _write_json_atomic(path, document)


@contextmanager
def _output_lock(root: Path) -> Iterator[None]:
    """Prevent two runs from modifying the same per-start progress files."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "search.lock").open("a+b") as stream:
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
                raise RuntimeError(f"Another run owns {root}") from error
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Another run owns {root}") from error
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


@dataclass(frozen=True)
class Inputs:
    root: Path
    manifest_sha256: str
    subset_plan_sha256: str
    generation_protocol_sha256: str
    generation_source_hashes: dict[str, str]
    geometry_fit: Path
    geometry_fit_sha256: str
    config: dict[str, Any]
    config_sha256: str
    heldout_sha256: dict[str, str]
    train_sha256: dict[tuple[int, str], str]
    checkpoints: dict[tuple[int, str], tuple[Path, ...]]
    checkpoint_sha256: dict[tuple[int, str], tuple[str, ...]]


def prepare_inputs(data_root: Path) -> Inputs:
    """Bind one generated source, its subsets, and all 40 trained weights."""
    data_root = data_root.resolve()
    config_path = data_root / "config.input.json"
    manifest_path = data_root / "manifest.json"
    protocol_path = data_root / "protocol.json"
    plan_path = data_root / "subsets" / "subset_plan.json"
    for path in (config_path, manifest_path, protocol_path, plan_path):
        if not path.is_file():
            raise FileNotFoundError(f"Generated input is missing: {path}")
    config_hash = _sha256(config_path)
    manifest_hash = _sha256(manifest_path)
    protocol_hash = _sha256(protocol_path)
    plan_hash = _sha256(plan_path)
    config = _read_json(config_path)
    manifest = _read_json(manifest_path)
    protocol = _read_json(protocol_path)
    plan = _read_json(plan_path)
    limits = config["optimization"]["constraints"]
    if (config["shape"]["dimension"] != DIMENSION
            or config["shape"]["primary_training_and_optimization_bounds_chords"]
            != [-TRAINING_BOUND, TRAINING_BOUND]
            or limits["CL_min"] != 0.327 or limits["CMz_min"] != 0
            or limits["maximum_thickness_over_chord_min"] != 0.12):
        raise ValueError("Generated configuration differs from NACA risk settings")
    source_hashes = plan["source_sha256"]
    splits = manifest["splits"]
    train_split = splits["train"]
    if (int(config["data"]["local_pair_triples"]["train"]) != SOURCE_TRAIN_TRIPLES
            or int(config["large_generation"]["candidate_pool_size"]) != SOURCE_CANDIDATE_CAP
            or int(manifest["training_triples"]) != SOURCE_TRAIN_TRIPLES
            or int(manifest["candidate_pool"]) != SOURCE_CANDIDATE_CAP
            or int(manifest["training_successful_endpoint_labels"]) != 3 * SOURCE_TRAIN_TRIPLES
            or int(train_split["triples"]) != SOURCE_TRAIN_TRIPLES
            or int(train_split["successful_endpoint_labels"]) != 3 * SOURCE_TRAIN_TRIPLES
            or not SOURCE_TRAIN_TRIPLES <= int(train_split["attempted_candidates"]) <= SOURCE_CANDIDATE_CAP
            or int(protocol["planned_training_triples"]) != SOURCE_TRAIN_TRIPLES
            or int(protocol["planned_endpoint_labels"]) != 3 * SOURCE_TRAIN_TRIPLES
            or int(protocol["candidate_pool"]) != SOURCE_CANDIDATE_CAP
            or plan["schema_version"] != 1
            or manifest["protocol_sha256"] != protocol_hash
            or protocol["config_sha256"] != config_hash
            or source_hashes["config"] != config_hash
            or source_hashes["full_triples"] != splits["train"]["sha256"]
            or any(source_hashes[split] != splits[split]["sha256"]
                   for split in ("validation", "test"))):
        raise ValueError("Source manifest, subset plan, and 24576-triple/32768-candidate run disagree")
    for label, path in (
        ("full_triples", data_root / "train.npz"),
        ("center_pool", data_root / "center_pool_24576.npz"),
        ("validation", data_root / "validation.npz"),
        ("test", data_root / "test.npz"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Generated source input is missing: {path}")
        if _sha256(path) != source_hashes[label]:
            raise ValueError(f"Generated {label} differs from subset plan: {path}")
    geometry_fit = data_root / "subsets" / "x1" / "diol" / "train.npz"
    if not geometry_fit.is_file():
        raise FileNotFoundError(f"DIOL geometry subset is missing: {geometry_fit}")
    geometry_hash = _sha256(geometry_fit)
    if geometry_hash != plan["scales"]["1"]["train_sha256"]["diol"]:
        raise ValueError("DIOL geometry subset differs from subset plan")
    train_hashes: dict[tuple[int, str], str] = {}
    checkpoints: dict[tuple[int, str], tuple[Path, ...]] = {}
    hashes: dict[tuple[int, str], tuple[str, ...]] = {}
    for scale in SCALES:
        expected_triples = 1024 * scale
        expected_points = 3 * expected_triples
        scale_plan = plan["scales"][str(scale)]
        if (int(scale_plan["diol_triples"]) != expected_triples
                or int(scale_plan["diol_su2_labels"]) != expected_points
                or int(scale_plan["output_points"]) != expected_points
                or int(scale_plan["output_su2_labels"]) != expected_points):
            raise ValueError(f"x{scale} equal-label subset counts differ from the protocol")
        for arm in ARMS:
            dataset_dir = data_root / "subsets" / f"x{scale}" / arm
            train_path = dataset_dir / "train.npz"
            dataset_config = dataset_dir / "config.input.json"
            validation_path = dataset_dir / "validation.npz"
            test_path = dataset_dir / "test.npz"
            if not all(path.is_file() for path in
                       (train_path, dataset_config, validation_path, test_path)):
                raise FileNotFoundError(f"Missing generated subset: {dataset_dir}")
            train_hash = _sha256(train_path)
            if (train_hash != plan["scales"][str(scale)]["train_sha256"][arm]
                    or _sha256(dataset_config) != config_hash
                    or _sha256(validation_path) != source_hashes["validation"]
                    or _sha256(test_path) != source_hashes["test"]):
                raise ValueError(f"x{scale} {arm} subset differs from source plan")
            train_hashes[scale, arm] = train_hash
            expected_data_hashes = {
                "train": train_hash,
                "validation": source_hashes["validation"],
                "test": source_hashes["test"],
            }
            paths: list[Path] = []
            digests: list[str] = []
            for seed in SEEDS:
                method_dir = data_root / "training" / f"x{scale}" / arm / f"seed{seed}" / arm
                path = method_dir / "best.pt"
                metrics_path = method_dir / "metrics.json"
                if not path.is_file():
                    raise FileNotFoundError(f"Trained model is missing: {path}")
                if not metrics_path.is_file():
                    raise FileNotFoundError(f"Training metrics are missing: {metrics_path}")
                digest = _sha256(path)
                metrics = _read_json(metrics_path)
                if (metrics.get("method") != arm or metrics.get("seed") != seed
                        or metrics.get("data_sha256") != expected_data_hashes
                        or metrics.get("checkpoint_sha256") != digest):
                    raise ValueError(f"x{scale} {arm} seed{seed} best.pt does not match its training data")
                paths.append(path)
                digests.append(digest)
            checkpoints[scale, arm] = tuple(paths)
            hashes[scale, arm] = tuple(digests)
    expected_asset_keys = {"template", "mesh", "SU2_DEF", "SU2_CFD"}
    generation_source_hashes = protocol["source_hashes"]
    if set(generation_source_hashes) != expected_asset_keys:
        raise ValueError("Generation protocol lacks the four SU2 asset hashes")
    return Inputs(data_root, manifest_hash, plan_hash, protocol_hash,
                  generation_source_hashes, geometry_fit, geometry_hash,
                  config, config_hash,
                  {split: source_hashes[split] for split in ("validation", "test")},
                  train_hashes, checkpoints, hashes)


def _fingerprint(inputs: Inputs, scale: int, arm: str,
                 settings: SearchSettings = DEFAULT_SETTINGS) -> dict[str, Any]:
    return {
        "schema_version": 1, "scale": scale, "arm": arm,
        "run_manifest_sha256": inputs.manifest_sha256,
        "subset_plan_sha256": inputs.subset_plan_sha256,
        "generation_protocol_sha256": inputs.generation_protocol_sha256,
        "geometry_fit_sha256": inputs.geometry_fit_sha256,
        "config_sha256": inputs.config_sha256,
        "heldout_sha256": inputs.heldout_sha256,
        "train_sha256": inputs.train_sha256[scale, arm],
        "checkpoint_sha256": list(inputs.checkpoint_sha256[scale, arm]),
        "physical_bounds": [-SEARCH_BOUND, SEARCH_BOUND],
        "normalized_bounds": [-NORMALIZED_BOUND, NORMALIZED_BOUND],
        "starts": 1 + settings.sobol_starts, "sobol_seed": SOBOL_SEED,
        "method": "SLSQP", "max_iterations": MAX_ITERATIONS, "ftol": FTOL,
        "strategy": "mean_std", "risk_multiplier": settings.risk_multiplier,
        "objective_normalization_scale": DRAG_SCALE,
        "constraints": (f"mean(CL)-{settings.risk_multiplier:g}*sample_std(CL)>=0.327; "
                        f"mean(CMz)-{settings.risk_multiplier:g}*sample_std(CMz)>=0; "
                        "maximum thickness>=0.12"),
        "selection": "lowest risk objective among converged feasible endpoints, then feasible nonconverged",
    }


def starts(sobol_starts: int = SOBOL_STARTS) -> np.ndarray:
    """One baseline and the first seven of the fixed 64 Sobol points."""
    SearchSettings(sobol_starts=sobol_starts)
    sobol = qmc.Sobol(d=DIMENSION, scramble=True, seed=SOBOL_SEED)
    unit = sobol.random_base2(6)  # Preserve the original 64-point parent sequence.
    return np.concatenate((np.zeros((1, DIMENSION), dtype=np.float64),
                           NORMALIZED_BOUND * (2.0 * unit[:sobol_starts] - 1.0)))


def select_record(records: list[dict[str, Any]]) -> int | None:
    """Choose by the FNO alone; a failed SU2 verification cannot replace it."""
    feasible = [row for row in records if row["surrogate"]["feasible"]]
    converged = [row for row in feasible if row["optimizer"]["success"]]
    pool = converged or feasible
    if not pool:
        return None
    return int(min(pool, key=lambda row: (row["surrogate"]["objective"],
                                      row["start_index"]))["start_index"])


def _validate_records(records: list[dict[str, Any]], *, complete: bool,
                      sobol_starts: int = SOBOL_STARTS) -> None:
    initial_points = starts(sobol_starts)
    if len(records) > len(initial_points) or (complete and len(records) != len(initial_points)):
        raise ValueError("Saved search has an invalid start count")
    for index, row in enumerate(records):
        initial = np.asarray(row["initial_normalized_design_variables"], dtype=np.float64)
        point = np.asarray(row["normalized_design_variables"], dtype=np.float64)
        physical = np.asarray(row["physical_design_variables"], dtype=np.float64)
        if (row["start_index"] != index or initial.shape != (DIMENSION,)
                or not np.array_equal(initial, initial_points[index])
                or point.shape != (DIMENSION,) or physical.shape != (DIMENSION,)
                or not np.isfinite(point).all() or not np.isfinite(physical).all()
                or np.max(np.abs(point)) > NORMALIZED_BOUND + 1.0e-8
                or not np.allclose(physical, TRAINING_BOUND * point,
                                   rtol=0.0, atol=1.0e-12)):
            raise ValueError(f"Saved start {index} has changed its design")
        margins = np.asarray(row["surrogate"]["scaled_margins"], dtype=np.float64)
        objective = float(row["surrogate"]["objective"])
        feasible = (margins.shape == (3,) and np.isfinite(margins).all()
                    and math.isfinite(objective)
                    and margins.min() >= -FEASIBILITY_TOLERANCE)
        if row["surrogate"]["feasible"] != bool(feasible):
            raise ValueError(f"Saved start {index} has changed feasibility")


def _validate_search(document: dict[str, Any], expected: dict[str, Any],
                     settings: SearchSettings = DEFAULT_SETTINGS) -> None:
    if (document.get("fingerprint") != expected
            or document.get("su2_calls_during_search") != 0
            or document.get("nearest_training_data_queries_during_search") != 0
            or document.get("strategy") != "mean_std"
            or document.get("objective") != _objective_label(settings)):
        raise ValueError("Search does not match frozen protocol and input hashes")
    records = document["records"]
    _validate_records(records, complete=True, sobol_starts=settings.sobol_starts)
    _validate_record_statistics(records, settings.risk_multiplier)
    if document["selected_start_index"] != select_record(records):
        raise ValueError("Saved surrogate selection changed")


def _validate_record_statistics(records: list[dict[str, Any]],
                                multiplier: float) -> None:
    """Check arithmetic from five ensemble coefficients and scaled margins."""
    for row in records:
        values = row["surrogate"]
        computed: dict[str, float] = {}
        for name, member_key in (("drag", "member_drag"),
                                 ("lift", "member_lift"),
                                 ("moment_z", "member_moment_z")):
            members = np.asarray(values[member_key], dtype=np.float64)
            if members.shape != (len(SEEDS),) or not np.isfinite(members).all():
                raise ValueError("Search record has invalid ensemble coefficients")
            computed[f"mean_{name}"] = float(members.mean())
            computed[f"std_{name}"] = float(np.sqrt(members.var(ddof=1) + 1.0e-16))
        computed["robust_drag"] = (computed["mean_drag"]
                                   + multiplier * computed["std_drag"])
        computed["conservative_lift"] = (computed["mean_lift"]
                                         - multiplier * computed["std_lift"])
        computed["conservative_moment_z"] = (
            computed["mean_moment_z"] - multiplier * computed["std_moment_z"]
        )
        computed["objective"] = computed["robust_drag"] / DRAG_SCALE
        thickness = float(values["maximum_thickness"])
        if not math.isfinite(thickness):
            raise ValueError("Search record has invalid thickness")
        margins = np.asarray(values["scaled_margins"], dtype=np.float64)
        expected_margins = np.asarray([
            (computed["conservative_lift"] - 0.327) / 0.327,
            computed["conservative_moment_z"] / 0.03,
            (thickness - 0.12) / 0.12,
        ])
        if (any(not math.isfinite(float(values[key])) for key in SCALAR_KEYS)
                or any(not math.isfinite(float(values[key]))
                or not np.isclose(values[key], result, rtol=2.0e-4, atol=3.0e-6)
                for key, result in computed.items())
                or margins.shape != (3,)
                or not np.allclose(margins, expected_margins,
                                   rtol=2.0e-4, atol=3.0e-6)):
            raise ValueError("Search record disagrees with its ensemble statistics")


def _group_dir(output_root: Path, scale: int, arm: str) -> Path:
    return output_root / f"x{scale}" / arm


def _search_start(problem: Any, initial: np.ndarray, index: int) -> dict[str, Any]:
    result = minimize(
        problem.objective, initial, method="SLSQP",
        jac=problem.objective_jacobian,
        bounds=[(-NORMALIZED_BOUND, NORMALIZED_BOUND)] * DIMENSION,
        constraints={"type": "ineq", "fun": problem.constraints,
                     "jac": problem.constraints_jacobian},
        options={"maxiter": MAX_ITERATIONS, "ftol": FTOL, "disp": False},
    )
    values = problem.evaluate(result.x)
    margins = np.asarray(values["constraints"], dtype=np.float64)
    feasible = (margins.shape == (3,) and np.isfinite(margins).all()
                and math.isfinite(float(values["objective"]))
                and margins.min() >= -FEASIBILITY_TOLERANCE
                and np.isfinite(result.x).all()
                and np.max(np.abs(result.x)) <= NORMALIZED_BOUND + 1.0e-8)
    row = {
        "start_index": index,
        "initial_normalized_design_variables": initial.tolist(),
        "normalized_design_variables": np.asarray(result.x, dtype=np.float64).tolist(),
        "physical_design_variables": (TRAINING_BOUND * result.x).tolist(),
        "optimizer": {"success": bool(result.success), "status": int(result.status),
                      "message": str(result.message), "iterations": int(result.nit),
                      "function_evaluations": int(result.nfev)},
        "surrogate": {
            **{key: float(values[key]) for key in SCALAR_KEYS},
            "member_drag": values["member_drags"].tolist(),
            "member_lift": values["member_lifts"].tolist(),
            "member_moment_z": values["member_moments"].tolist(),
            "scaled_margins": margins.tolist(), "feasible": bool(feasible),
        },
    }
    print(f"[risk/{index:02d}] success={result.success} feasible={feasible} "
          f"mean_CD={values['mean_drag']:.8f} std_CD={values['std_drag']:.8f}",
          flush=True)
    return row


def _search_group(output_root: Path, inputs: Inputs, scale: int, arm: str,
                  geometry: tuple[np.ndarray, np.ndarray, float],
                  device: torch.device,
                  settings: SearchSettings = DEFAULT_SETTINGS) -> dict[str, Any]:
    directory = _group_dir(output_root, scale, arm)
    expected = _fingerprint(inputs, scale, arm, settings)
    completed = directory / "search.json"
    if completed.exists():
        document = _read_json(completed)
        _validate_search(document, expected, settings)
        return document
    if (directory / "raw").exists() or (directory / "verification_progress.json").exists():
        raise RuntimeError(f"SU2 evidence exists before complete search: {directory}")
    progress_path = directory / "search_progress.json"
    progress = (_read_json(progress_path) if progress_path.exists() else {
        "fingerprint": expected,
        "geometry_basis_relative_residual": geometry[2],
        "completed_start_wall_seconds": 0.0,
        "records": [],
    })
    if progress["fingerprint"] != expected:
        raise ValueError(f"Saved progress has different inputs: {progress_path}")
    _validate_records(progress["records"], complete=False,
                      sobol_starts=settings.sobol_starts)
    if progress["records"]:
        _validate_record_statistics(progress["records"], settings.risk_multiplier)
    initial_points = starts(settings.sobol_starts)
    if len(progress["records"]) < len(initial_points):
        from script.NACA.evaluate_ensembles import load_model

        models = [load_model(path, device)[0].requires_grad_(False)
                  for path in inputs.checkpoints[scale, arm]]
        limits = inputs.config["optimization"]["constraints"]
        problem = EnsembleProblem(
            models, geometry[0], geometry[1],
            lift_min=float(limits["CL_min"]), moment_min=float(limits["CMz_min"]),
            thickness_min=float(limits["maximum_thickness_over_chord_min"]),
            aoa_deg=float(inputs.config["su2"]["angle_of_attack_deg"]),
            drag_reference=DRAG_SCALE, device=device,
            uncertainty_multiplier=settings.risk_multiplier,
        )
        for index in range(len(progress["records"]), len(initial_points)):
            started = time.perf_counter()
            progress["records"].append(_search_start(problem, initial_points[index], index))
            progress["completed_start_wall_seconds"] += time.perf_counter() - started
            _write_json_atomic(progress_path, progress)
        del problem, models
        if device.type == "cuda":
            torch.cuda.empty_cache()
    document = {
        "fingerprint": expected,
        "strategy": "mean_std",
        "objective": _objective_label(settings),
        "geometry_basis_relative_residual": geometry[2],
        "search_wall_seconds": progress["completed_start_wall_seconds"],
        "search_wall_seconds_scope": "sum of completed starts across restarts",
        "su2_calls_during_search": 0,
        "nearest_training_data_queries_during_search": 0,
        "candidate_selection": "lowest risk objective among converged feasible endpoints, then feasible nonconverged",
        "selected_start_index": select_record(progress["records"]),
        "records": progress["records"],
        **({"imported_prefix": progress["imported_prefix"]}
           if "imported_prefix" in progress else {}),
    }
    _validate_search(document, expected, settings)
    _write_once(completed, document)
    return document


def _selected(document: dict[str, Any]) -> dict[str, Any] | None:
    index = document["selected_start_index"]
    return None if index is None else document["records"][index]


def _validate_import_provenance(
    imported: dict[tuple[int, str], dict[str, Any]], settings: SearchSettings,
) -> dict[str, Any] | None:
    """Validate the embedded historical claim without opening the old source."""
    if not imported:
        return None
    if settings.risk_multiplier != 2.0 or len(imported) != len(SCALES) * len(ARMS):
        raise ValueError("Imported prefix is only valid for a complete eight-group 2σ run")
    expected_keys = {
        "source_root", "source_global_freeze_sha256", "source_search_sha256",
        "source_starts", "imported_start_indices",
    }
    roots: set[str] = set()
    freeze_hashes: set[str] = set()
    source_search_hashes: dict[str, dict[str, str]] = {}
    for (scale, arm), document in imported.items():
        provenance = document["imported_prefix"]
        if not isinstance(provenance, dict) or set(provenance) != expected_keys:
            raise ValueError(f"Invalid historical import provenance: x{scale} {arm}")
        root = provenance["source_root"]
        freeze_hash = provenance["source_global_freeze_sha256"]
        search_hash = provenance["source_search_sha256"]
        if (not isinstance(root, str) or not root
                or not isinstance(freeze_hash, str)
                or re.fullmatch(r"[0-9a-f]{64}", freeze_hash) is None
                or not isinstance(search_hash, str)
                or re.fullmatch(r"[0-9a-f]{64}", search_hash) is None
                or provenance["source_starts"] != HISTORICAL_IMPORTED_SOURCE_STARTS
                or provenance["imported_start_indices"] != list(range(8))):
            raise ValueError(f"Invalid historical import provenance: x{scale} {arm}")
        roots.add(root)
        freeze_hashes.add(freeze_hash)
        source_search_hashes.setdefault(str(scale), {})[arm] = search_hash
    if len(roots) != 1 or len(freeze_hashes) != 1:
        raise ValueError("Imported searches record inconsistent historical source identity")
    return {
        "source_root_recorded": next(iter(roots)),
        "source_global_freeze_sha256": next(iter(freeze_hashes)),
        "source_starts_recorded": HISTORICAL_IMPORTED_SOURCE_STARTS,
        "imported_start_indices": list(range(8)),
        "source_search_sha256_recorded": source_search_hashes,
        "source_files_required": False,
    }


def _expected_freeze(output_root: Path, inputs: Inputs,
                     settings: SearchSettings = DEFAULT_SETTINGS) -> dict[str, Any]:
    """Build the eight selections without reading any SU2 outcome."""
    searches: dict[str, Any] = {}
    imported: dict[tuple[int, str], dict[str, Any]] = {}
    for scale in SCALES:
        searches[str(scale)] = {}
        for arm in ARMS:
            path = _group_dir(output_root, scale, arm) / "search.json"
            document = _read_json(path)
            _validate_search(document, _fingerprint(inputs, scale, arm, settings), settings)
            if "imported_prefix" in document:
                imported[scale, arm] = document
            selected = _selected(document)
            searches[str(scale)][arm] = {
                "search_sha256": _sha256(path),
                "selected_candidate": None if selected is None else {
                    "start_index": selected["start_index"],
                    "physical_design_variables": selected["physical_design_variables"],
                },
            }
    _validate_import_provenance(imported, settings)
    return {
        "schema_version": 1,
        "run_manifest_sha256": inputs.manifest_sha256,
        "subset_plan_sha256": inputs.subset_plan_sha256,
        "generation_protocol_sha256": inputs.generation_protocol_sha256,
        "selection_role": "all eight risk-objective FNO selections before any SU2 verification",
        "strategy": "mean_std",
        "objective_normalization_scale": DRAG_SCALE,
        "searches": searches,
        "sobol_starts": settings.sobol_starts,
        "risk_multiplier": settings.risk_multiplier,
    }


def _load_frozen(output_root: Path, inputs: Inputs,
                 settings: SearchSettings = DEFAULT_SETTINGS) -> dict[str, Any]:
    path = output_root / "frozen_searches.json"
    if not path.is_file():
        raise FileNotFoundError("Run search to freeze all eight groups before verify")
    frozen = _read_json(path)
    if frozen != _expected_freeze(output_root, inputs, settings):
        raise ValueError("Frozen selections or one of the eight search hashes changed")
    return frozen


def search(output_root: Path, inputs: Inputs, device_name: str,
           settings: SearchSettings = DEFAULT_SETTINGS) -> dict[str, Any]:
    """Complete every surrogate search, then make the global freeze barrier."""
    with _output_lock(output_root):
        if (output_root / "frozen_searches.json").exists():
            return _load_frozen(output_root, inputs, settings)
        for scale in SCALES:
            for arm in ARMS:
                directory = _group_dir(output_root, scale, arm)
                if (directory / "raw").exists() or (directory / "verification_progress.json").exists():
                    raise RuntimeError("SU2 evidence exists before global search freeze")
        geometry = fit_normalized_geometry_map(inputs.geometry_fit)
        if geometry[1].shape[0] != DIMENSION:
            raise ValueError("Generated geometry fit does not have 38 directions")
        device = torch.device(device_name)
        for scale in SCALES:
            for arm in ARMS:
                _search_group(output_root, inputs, scale, arm, geometry, device,
                              settings)
        frozen = _expected_freeze(output_root, inputs, settings)
        _write_once(output_root / "frozen_searches.json", frozen)
        return frozen


def _next_attempt(directory: Path) -> Path:
    """Never erase evidence from an interrupted or rejected SU2 solve."""
    parent = directory / "raw"
    index = 0
    while (parent / f"attempt_{index:03d}").exists():
        index += 1
    return parent / f"attempt_{index:03d}"


def _quality_failure(error: RuntimeError, raw: Path) -> dict[str, Any]:
    match = re.match(r"^Flow residual ([-+0-9.eE]+) exceeds ", str(error))
    residual = float(match.group(1)) if match else None
    if residual is not None and not math.isfinite(residual):
        residual = None
    return {
        "quality_pass": False, "failure_reason": str(error),
        "residual_log10": residual, "iterations": None,
        "drag": None, "lift": None, "moment_z": None,
        "maximum_thickness": None, "feasible": None,
    }


def _is_candidate_quality_failure(error: RuntimeError) -> bool:
    """Distinguish a rejected design from a solver or environment fault."""
    message = str(error)
    return (message.startswith((
        "Mesh deformation did not converge in ",
        "Invalid mesh cell area in ",
        "Self-intersecting canonical airfoil in ",
    )) or re.match(r"^Flow residual [-+0-9.eE]+ exceeds ", message) is not None)


def _verify_group(output_root: Path, inputs: Inputs, frozen: dict[str, Any],
                  scale: int, arm: str, get_runner: Callable[[], Any],
                  verification_assets_sha256: dict[str, str] | None = None) -> dict[str, Any]:
    verification_assets_sha256 = verification_assets_sha256 or {}
    directory = _group_dir(output_root, scale, arm)
    frozen_group = frozen["searches"][str(scale)][arm]
    search_path = directory / "search.json"
    if _sha256(search_path) != frozen_group["search_sha256"]:
        raise ValueError(f"Frozen search changed: x{scale} {arm}")
    selected = _selected(_read_json(search_path))
    freeze_hash = _sha256(output_root / "frozen_searches.json")
    completed = directory / "verification.json"
    if completed.exists():
        document = _read_json(completed)
        if (document["global_freeze_sha256"] != freeze_hash
                or document["frozen_search_sha256"] != frozen_group["search_sha256"]
                or document["verification_assets_sha256"] != verification_assets_sha256
                or document["selected_by_fno"] != frozen_group["selected_candidate"]
                or document["result"]["start_index"]
                != (None if selected is None else selected["start_index"])):
            raise ValueError(f"Saved verification has different inputs: x{scale} {arm}")
        return document
    progress_path = directory / "verification_progress.json"
    progress = (_read_json(progress_path) if progress_path.exists() else {
        "global_freeze_sha256": freeze_hash,
        "search_sha256": frozen_group["search_sha256"], "result": None,
        "verification_assets_sha256": verification_assets_sha256,
    })
    if (progress["global_freeze_sha256"] != freeze_hash
            or progress["search_sha256"] != frozen_group["search_sha256"]
            or progress["verification_assets_sha256"] != verification_assets_sha256):
        raise ValueError(f"Saved verification progress has different inputs: {progress_path}")
    prior = progress["result"]
    if prior is not None and prior["start_index"] != (None if selected is None else selected["start_index"]):
        raise ValueError("Saved SU2 result no longer matches frozen candidate")
    if prior is None:
        if selected is None:
            result = {"verification_status": "no_surrogate_feasible_candidate",
                      "start_index": None, "su2": None}
        else:
            raw = _next_attempt(directory)
            # The runner is created only after _load_frozen validated all
            # groups. This call is the sole SU2 entry point in this script.
            try:
                actual = get_runner().run(
                    np.asarray(selected["physical_design_variables"], dtype=np.float64), raw
                )
                thickness = _su2_surface_maximum_thickness(raw)
                if not all(math.isfinite(float(value)) for value in (
                    actual.drag, actual.lift, actual.moment_z,
                    actual.residual_log10, thickness,
                )):
                    raise RuntimeError("Nonfinite SU2 coefficient, residual, or thickness")
            except RuntimeError as error:
                if not _is_candidate_quality_failure(error):
                    # The raw attempt remains for diagnosis. No result is
                    # committed, so the same frozen candidate may be retried.
                    raise
                result = {
                    "verification_status": "quality_failed",
                    "start_index": selected["start_index"],
                    "raw_path": raw.relative_to(output_root).as_posix(),
                    "su2": _quality_failure(error, raw),
                }
            else:
                limits = inputs.config["optimization"]["constraints"]
                margins = _physical_margins(
                    lift=actual.lift, moment_z=actual.moment_z,
                    maximum_thickness=thickness,
                    lift_min=float(limits["CL_min"]),
                    moment_min=float(limits["CMz_min"]),
                    maximum_thickness_min=float(limits["maximum_thickness_over_chord_min"]),
                )
                result = {
                    "verification_status": "verified",
                    "start_index": selected["start_index"],
                    "raw_path": raw.relative_to(output_root).as_posix(),
                    "su2": {
                        "quality_pass": True, "drag": actual.drag, "lift": actual.lift,
                        "moment_z": actual.moment_z, "maximum_thickness": thickness,
                        "margins": margins, "feasible": _is_feasible(margins),
                        "residual_log10": actual.residual_log10,
                        "iterations": actual.iterations,
                    },
                }
        progress["result"] = result
        _write_json_atomic(progress_path, progress)
    else:
        result = prior
    if _sha256(search_path) != frozen_group["search_sha256"]:
        raise ValueError("Search changed during SU2 verification")
    document = {
        "global_freeze_sha256": freeze_hash,
        "frozen_search_sha256": frozen_group["search_sha256"],
        "verification_assets_sha256": verification_assets_sha256,
        "selected_by_fno": frozen_group["selected_candidate"],
        "verification_scope": "only this group's frozen risk candidate",
        "su2_used_to_select_candidate": False,
        "result": result,
        "su2_forward_evaluations": int(result["verification_status"] in
                                       ("verified", "quality_failed")),
        "su2_forward_evaluations_scope": "completed recorded verification; interrupted raw attempts may contain additional solves",
        "raw_attempt_directories": len(list((directory / "raw").glob("attempt_*"))),
    }
    _write_once(completed, document)
    return document


def verify(output_root: Path, inputs: Inputs, *, template: Path | None = None,
           mesh: Path | None = None, binary_dir: Path | None = None,
           settings: SearchSettings = DEFAULT_SETTINGS) -> dict[str, Any]:
    """Verify at most eight previously frozen candidates with direct SU2."""
    with _output_lock(output_root):
        frozen = _load_frozen(output_root, inputs, settings)  # Validate all eight first.
        freeze_path = output_root / "frozen_searches.json"
        freeze_hash = _sha256(freeze_path)
        config = deepcopy(inputs.config)
        if template is not None:
            config["su2"]["template"] = str(template.resolve())
        if mesh is not None:
            config["su2"]["mesh"] = str(mesh.resolve())
        if binary_dir is not None:
            config["su2"]["binary_dir"] = str(binary_dir.resolve())
        runner: Any | None = None

        def get_runner() -> Any:
            """Initialize external SU2 assets only if a selected solve remains."""
            nonlocal runner
            if runner is None:
                from script.NACA.data_utility import SU2EndpointRunner

                runner = SU2EndpointRunner(config, REPOSITORY_ROOT)
            return runner

        verification_assets_sha256: dict[str, str] = {}
        if any(frozen["searches"][str(scale)][arm]["selected_candidate"] is not None
               for scale in SCALES for arm in ARMS):
            resolved_runner = get_runner()
            verification_assets_sha256 = {
                name: _sha256(path) for name, path in (
                    ("template", resolved_runner.template_path),
                    ("mesh", resolved_runner.mesh_path),
                    ("SU2_DEF", resolved_runner.su2_def),
                    ("SU2_CFD", resolved_runner.su2_cfd),
                )
            }
            if verification_assets_sha256 != inputs.generation_source_hashes:
                raise ValueError("SU2 verification assets differ from generation protocol")

        groups: dict[str, Any] = {}
        for scale in SCALES:
            groups[str(scale)] = {}
            for arm in ARMS:
                groups[str(scale)][arm] = _verify_group(
                    output_root, inputs, frozen, scale, arm, get_runner,
                    verification_assets_sha256,
                )
                if _sha256(freeze_path) != freeze_hash:
                    raise ValueError("Global freeze changed during SU2 verification")
        summary = {
            "global_freeze_sha256": _sha256(output_root / "frozen_searches.json"),
            "verification_assets_sha256": verification_assets_sha256,
            "verification_scope": "at most eight frozen risk candidates",
            "su2_used_to_select_candidate": False,
            "su2_forward_evaluations": sum(
                groups[str(scale)][arm]["su2_forward_evaluations"]
                for scale in SCALES for arm in ARMS
            ),
            "groups": {
                str(scale): {
                    arm: {"verification_sha256": _sha256(_group_dir(output_root, scale, arm)
                                                         / "verification.json"),
                          "result": groups[str(scale)][arm]["result"]}
                    for arm in ARMS
                } for scale in SCALES
            },
        }
        _write_once(output_root / "verification.json", summary)
        return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("search", "verify"):
        command = commands.add_parser(name)
        command.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
        command.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
        command.add_argument("--risk-multiplier", type=float, default=RISK_MULTIPLIER,
                             help="Sample standard-deviation multiplier: 3 by default, or 2")
        command.add_argument("--dry-run", action="store_true",
                             help="Validate inputs and show planned work without loading models or SU2")
        if name == "search":
            command.add_argument("--device", default="cpu",
                                 help="PyTorch device for FNO search, e.g. cpu or cuda")
        else:
            command.add_argument("--su2-template", type=Path,
                                 help="Override the generated SU2 case configuration path")
            command.add_argument("--su2-mesh", type=Path,
                                 help="Override the generated SU2 mesh path")
            command.add_argument("--su2-bin", type=Path,
                                 help="Directory containing SU2_DEF.exe and SU2_CFD.exe")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = SearchSettings(risk_multiplier=args.risk_multiplier)
    inputs = prepare_inputs(args.data_root)
    output_root = args.output_root.resolve()
    if args.dry_run:
        summary: dict[str, Any] = {
            "command": args.command, "groups": len(SCALES) * len(ARMS),
            "starts_per_group": 1 + settings.sobol_starts,
            "objective": _objective_label(settings),
            "objective_normalization_scale": DRAG_SCALE,
            "run_manifest_sha256": inputs.manifest_sha256,
            "subset_plan_sha256": inputs.subset_plan_sha256,
            "generation_protocol_sha256": inputs.generation_protocol_sha256,
            "output_root": str(output_root),
            "global_freeze_exists": (output_root / "frozen_searches.json").is_file(),
            "models_loaded": False, "su2_calls": 0,
        }
        if args.command == "verify" and summary["global_freeze_exists"]:
            _load_frozen(output_root, inputs, settings)
            summary["global_freeze_valid"] = True
            imported = {
                (scale, arm): document
                for scale in SCALES for arm in ARMS
                if "imported_prefix" in (document := _read_json(
                    _group_dir(output_root, scale, arm) / "search.json"))
            }
            provenance = _validate_import_provenance(imported, settings)
            if provenance is not None:
                summary["historical_import_provenance"] = provenance
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "search":
        frozen = search(output_root, inputs, args.device, settings)
        print(json.dumps({"frozen_searches": str(output_root / "frozen_searches.json"),
                          "groups": sum(len(row) for row in frozen["searches"].values())},
                         indent=2))
    else:
        result = verify(output_root, inputs, template=args.su2_template,
                        mesh=args.su2_mesh, binary_dir=args.su2_bin,
                        settings=settings)
        print(json.dumps({"verification": str(output_root / "verification.json"),
                          "su2_forward_evaluations": result["su2_forward_evaluations"]},
                         indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
