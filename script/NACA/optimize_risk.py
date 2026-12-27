"""Run the three-sigma NACA FNO search and direct SU2 reference optimization.

``search`` optimizes all twelve (scale, training arm) five-member ensembles.
Each completed SLSQP start is saved; all eight endpoints per group are frozen
before ``script.NACA.verify_all_candidates`` verifies all 96 with SU2 and
selects the minimum true feasible drag. Searches use neither held-out labels
nor nearest training samples. ``--reference`` runs direct SU2 optimization.

The search binds one generated configuration, source manifest, subset plan,
DIOL geometry subset, and all 60 trained model weights from one run root.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
import torch
from torch import Tensor, nn

# Direct script execution starts with script/NACA on sys.path. Add the repo
# root so imports use this portable package.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from script.NACA.data_utility import _read_json, _sha256, saved_path
from script.NACA.pressure_metrics import _surface_quadrature_weights
from script.NACA.transport import CHORD_POINT, LEGACY_DT_VERSION, canonical_algorithm
from script.NACA.evaluate_ensembles import (
    ALGORITHM_VERSIONS, LINEARIZATION_POINTS, arm_linearization_point,
    model_selection_metadata as model_selection_metadata,
)
from script.NACA.optimization_inputs import (
    ARMS, DEFAULT_DATA_ROOT, DEFAULT_REFERENCE_ROOT, DEFAULT_SETTINGS, DEFAULT_SU2_PYTHON,
    DIMENSION, DRAG_SCALE, FEASIBILITY_TOLERANCE, FTOL, Inputs, MAX_ITERATIONS, NORMALIZED_BOUND,
    RISK_MULTIPLIER, SCALAR_KEYS, SCALES, SEARCH_BOUND, SEEDS, SOBOL_SEED, SOBOL_STARTS,
    SearchSettings, TRAINING_BOUND, _output_lock, _write_json_atomic, _write_once,
    fit_normalized_geometry_map, prepare_inputs, starts,
    DEFAULT_OUTPUT_ROOT as DEFAULT_OUTPUT_ROOT,
    _heldout_split_names as _heldout_split_names,
    _is_candidate_quality_failure as _is_candidate_quality_failure,
    _is_feasible as _is_feasible,
    _next_attempt as _next_attempt,
    _physical_margins as _physical_margins,
    _quality_failure as _quality_failure,
    _su2_surface_maximum_thickness as _su2_surface_maximum_thickness,
)
from script.NACA.su2_reference import (
    reference,
    _select_reference_record as _select_reference_record,
    reference_starts as reference_starts,
)


def _objective_label(settings: SearchSettings) -> str:
    return f"mean(CD)+{settings.risk_multiplier:g}*sample_std(CD)"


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


def _fingerprint(inputs: Inputs, scale: int, arm: str,
                 settings: SearchSettings = DEFAULT_SETTINGS) -> dict[str, Any]:
    point = arm_linearization_point(arm, inputs.linearization_point)
    return {
        "schema_version": 1, "scale": scale, "arm": arm,
        "linearization_point": point,
        "algorithm_version": ALGORITHM_VERSIONS[point] if arm != "output" else "output_only",
        **({"training_root": inputs.model_selection["arms"][arm]["training_root"]}
           if inputs.model_selection is not None else {}),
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


def local_fingerprint(document: dict[str, Any]) -> dict[str, Any]:
    """Resolve the location of one archived arm without changing its signed record."""
    document = canonical_algorithm(document)
    if "training_root" not in document:
        return document
    arm = document.get("arm")
    root = Path(document["training_root"])
    local = saved_path(root, legacy=arm == "output")
    if local != root and arm in ARMS:
        # The two historical DIOL roots map to the same directory. Never
        # accept a swapped pair of roots as evidence for the same algorithm.
        if arm == "output":
            if root.name != "training":
                raise ValueError("Unexpected archived FNO training root")
        elif arm != "diol_dt" or root.name != "training_" + LEGACY_DT_VERSION:
            raise ValueError(f"Unexpected archived training root for {arm}")
    return {**document, "training_root": str(local)}


def local_model_selection(selection: dict[str, Any], *, methods=ARMS) -> dict[str, Any]:
    """Map the old per-method roots and require their nested identities to agree."""
    # The paper export preserves the original signed plan, but selects only
    # the two methods for which it retains checkpoint and optimizer evidence.
    result = {**selection, "arms": {}} if "diol" in methods else {"arms": {}}
    arms = selection["arms"]
    for arm, key in (("diol", "training_root"), ("diol_dt", "dt_training_root"),
                     ("output", "baseline_training_root")):
        if arm not in methods:
            continue
        if selection[key] != arms[arm]["training_root"]:
            raise ValueError(f"Model selection inputs differ for {arm}")
        result[key] = local_fingerprint({"arm": arm, "training_root": selection[key]})["training_root"]
        result["arms"][arm] = {**canonical_algorithm(arms[arm]), "training_root": result[key]}
    return result


def _validate_search(document: dict[str, Any], expected: dict[str, Any],
                     settings: SearchSettings = DEFAULT_SETTINGS) -> None:
    if (local_fingerprint(document.get("fingerprint", {})) != expected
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
    if local_fingerprint(progress["fingerprint"]) != expected:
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
    }
    _validate_search(document, expected, settings)
    _write_once(completed, document)
    return document


def _selected(document: dict[str, Any]) -> dict[str, Any] | None:
    index = document["selected_start_index"]
    return None if index is None else document["records"][index]


def _expected_freeze(output_root: Path, inputs: Inputs,
                     settings: SearchSettings = DEFAULT_SETTINGS) -> dict[str, Any]:
    """Build the twelve selections without reading any SU2 outcome."""
    searches: dict[str, Any] = {}
    for scale in SCALES:
        searches[str(scale)] = {}
        for arm in ARMS:
            path = _group_dir(output_root, scale, arm) / "search.json"
            document = _read_json(path)
            _validate_search(document, _fingerprint(inputs, scale, arm, settings), settings)
            selected = _selected(document)
            searches[str(scale)][arm] = {
                "search_sha256": _sha256(path),
                "selected_candidate": None if selected is None else {
                    "start_index": selected["start_index"],
                    "physical_design_variables": selected["physical_design_variables"],
                },
            }
    return {
        "schema_version": 1,
        "run_manifest_sha256": inputs.manifest_sha256,
        "subset_plan_sha256": inputs.subset_plan_sha256,
        "generation_protocol_sha256": inputs.generation_protocol_sha256,
        "selection_role": "all twelve risk-objective FNO selections before any SU2 verification",
        "strategy": "mean_std",
        "objective_normalization_scale": DRAG_SCALE,
        "searches": searches,
        "sobol_starts": settings.sobol_starts,
        "risk_multiplier": settings.risk_multiplier,
        **({"model_selection": inputs.model_selection} if inputs.model_selection is not None else {}),
    }


def _load_frozen(output_root: Path, inputs: Inputs,
                 settings: SearchSettings = DEFAULT_SETTINGS) -> dict[str, Any]:
    path = output_root / "frozen_searches.json"
    if not path.is_file():
        raise FileNotFoundError("Run search to freeze all twelve groups before all-candidate verification")
    frozen = _read_json(path)
    local = dict(frozen)
    if "model_selection" in frozen:
        local["model_selection"] = local_model_selection(frozen["model_selection"])
    if local != _expected_freeze(output_root, inputs, settings):
        raise ValueError("Frozen selections or one of the twelve search hashes changed")
    return frozen


def search(output_root: Path, inputs: Inputs, device_name: str,
           settings: SearchSettings = DEFAULT_SETTINGS) -> dict[str, Any]:
    """Complete every surrogate search, then make the global freeze barrier."""
    if (output_root / "frozen_searches.json").exists():
        return _load_frozen(output_root, inputs, settings)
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true",
                        help="Run direct SU2 CD optimization from eight shared starts in each of two boxes")
    parser.add_argument("--reference-dry-run", action="store_true",
                        help="Validate and describe the direct SU2 reference without running the solver")
    parser.add_argument("--reference-data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--reference-output-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--reference-su2-python", type=Path, default=DEFAULT_SU2_PYTHON,
                        help="Directory containing the locally installed SU2 Python package")
    commands = parser.add_subparsers(dest="command")
    command = commands.add_parser("search")
    command.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    command.add_argument("--training-root", type=Path,
                         help="Physical secant models (default: data-root/training)")
    command.add_argument("--baseline-training-root", type=Path,
                         help="Output-only FNO models (default for the published experiment: sibling fno/training)")
    command.add_argument("--dt-training-root", type=Path,
                         help="Gaussian-reference DT models (default: data-root/training)")
    command.add_argument("--linearization-point", choices=LINEARIZATION_POINTS, default=CHORD_POINT)
    command.add_argument("--output-root", type=Path)
    command.add_argument("--risk-multiplier", type=float, default=RISK_MULTIPLIER,
                         choices=(RISK_MULTIPLIER,), help="Sample standard-deviation multiplier (3)")
    command.add_argument("--dry-run", action="store_true",
                         help="Validate inputs and show planned work without loading models or SU2")
    command.add_argument("--device", default="cpu",
                         help="PyTorch device for FNO search, e.g. cpu or cuda")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.reference:
        if args.command is not None:
            parser.error("--reference is independent of search")
        result = reference(args.reference_data_root, args.reference_output_root,
                           args.reference_su2_python,
                           dry_run=args.reference_dry_run)
        if args.reference_dry_run:
            print(json.dumps(result, indent=2))
        else:
            print(json.dumps({"reference_report": str(
                args.reference_output_root.resolve() / "reference_report.json"),
                "boxes": list(result["boxes"])}, indent=2))
        return 0
    if args.command is None:
        parser.error("choose search or --reference")
    if args.reference_dry_run:
        parser.error("--reference-dry-run requires --reference")
    settings = SearchSettings(risk_multiplier=args.risk_multiplier)
    inputs = prepare_inputs(args.data_root, training_root=args.training_root,
                            baseline_training_root=args.baseline_training_root,
                            **({"dt_training_root": args.dt_training_root} if args.dt_training_root is not None else {}),
                            linearization_point=args.linearization_point)
    output_root = (args.output_root or args.data_root / "optimization_risk_8starts_3sigma").resolve()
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
            **({"model_selection": inputs.model_selection} if inputs.model_selection is not None else {}),
        }
        print(json.dumps(summary, indent=2))
        return 0
    frozen = search(output_root, inputs, args.device, settings)
    print(json.dumps({"frozen_searches": str(output_root / "frozen_searches.json"),
                      "groups": sum(len(row) for row in frozen["searches"].values())},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
