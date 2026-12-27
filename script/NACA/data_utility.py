"""Shared NACA data-generation and subset-extraction utilities.

Generation entry point: `python -m script.NACA.generate_data`.
Generation writes three-neighbor training groups and an independent FNO pool.
Create budget-matched prefixes with `python -m script.NACA.data_utility subsets`.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .archives import (
    HELDOUT_VERSION, MAIN_NAME, POOL_REQUIRED, POOL_ROW_FIELDS, POOL_SINGLETON_FIELDS,
    RUN_ROOT, SCALES, SOURCE_REQUIRED, SOURCE_ROW_FIELDS, SOURCE_SINGLETON_FIELDS, SUFFIXES,
    TRAINING_ENDPOINT_ROLES, TRAINING_LAYOUT, _candidate_prefix, _check_heldout_overlap,
    _check_independent_pool, _check_neighbor_source, _check_selected_quality,
    _read_json, _reject_count, _sha256, authenticate_training_source,
    baseline_training_root, fno_root, heldout_enabled, is_main, parameter_rows,
    raw_path, read_prefix, relocate_records, replace_with_retry, reuse_training,
    saved_path, subset_path, training_records, validate_disjoint, write_json,
    write_prefix_archive,
)
from .sampling import (
    EDGES, SINGLE_FIELDS, _generate_split as _generate_split,
    _three_neighbor_samples as _three_neighbor_samples, centered_samples,
    generate_centered_test, generate_independent_fno, independent_fno_samples,
    plan_digest, prepare_heldout, summarize_shard,
)

# Keep the public entry points used by the paper scripts and existing notebooks.
__all__ = [
    "SU2EndpointRunner", "EndpointResult", "SURFACE_FLAGS", "canonicalize_surface",
    "pressure_force_coefficients", "pressure_moment_coefficient", "load_config",
    "REPOSITORY_ROOT", "DATA_ROOT", "SUBSETS_ROOT", "RUN_ROOT", "MAIN_NAME", "SCALES",
    "TRIPLES_PER_SCALE", "EDGES", "SUFFIXES", "SINGLE_FIELDS", "HELDOUT_VERSION",
    "POOL_REQUIRED", "POOL_ROW_FIELDS", "POOL_SINGLETON_FIELDS", "SOURCE_REQUIRED",
    "SOURCE_ROW_FIELDS", "SOURCE_SINGLETON_FIELDS", "TRAINING_LAYOUT", "TRAINING_ENDPOINT_ROLES",
    "authenticate_training_source", "baseline_training_root", "fno_root", "heldout_enabled",
    "is_main", "parameter_rows", "raw_path", "read_prefix", "relocate_records",
    "replace_with_retry", "reuse_training", "saved_path", "subset_path", "training_records",
    "validate_disjoint", "write_json", "write_prefix_archive", "centered_samples",
    "generate_centered_test", "generate_independent_fno", "independent_fno_samples",
    "plan_digest", "prepare_heldout", "summarize_shard", "prepare", "subsets_main", "main",
]

SURFACE_FLAGS = {"upper": 1, "lower": 0}


def _resolve_path(workspace: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else workspace / path


def _read_numeric_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        rows = list(reader)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return {
        name.strip(): np.asarray([float(row[name]) for row in rows], dtype=np.float64)
        for name in reader.fieldnames or []
    }


def _set_option(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"(?m)^[ \t]*{re.escape(key)}[ \t]*=.*$")
    replacement = f"{key}= {value}"
    if pattern.search(text):
        return pattern.sub(replacement, text, count=1)
    return text.rstrip() + f"\n{replacement}\n"


def _deduplicated_sorted(x: np.ndarray, *values: np.ndarray) -> tuple[np.ndarray, ...]:
    order = np.argsort(x, kind="stable")
    x_sorted = x[order]
    values_sorted = [value[order] for value in values]
    unique_x, unique_indices = np.unique(x_sorted, return_index=True)
    return (unique_x, *(value[unique_indices] for value in values_sorted))


def canonicalize_surface(
    surface: dict[str, np.ndarray], points_per_branch: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return geometry [yu, yl, x] and Cp [upper, lower] on a fixed grid."""
    required = {"x", "y", "Pressure_Coefficient"}
    if missing := required.difference(surface):
        raise KeyError(f"Missing surface fields: {sorted(missing)}")
    x = surface["x"]
    y = surface["y"]
    cp = surface["Pressure_Coefficient"]
    if x.size < 5 or not np.all(np.isfinite(np.stack([x, y, cp]))):
        raise ValueError("Invalid surface solution")

    leading_edge = int(np.argmin(x))
    lower_x, lower_y, lower_cp = _deduplicated_sorted(
        x[: leading_edge + 1], y[: leading_edge + 1], cp[: leading_edge + 1]
    )
    upper_x, upper_y, upper_cp = _deduplicated_sorted(
        x[leading_edge:], y[leading_edge:], cp[leading_edge:]
    )

    # Cell-centred theta avoids the ambiguous duplicated leading/trailing nodes.
    theta = (np.arange(points_per_branch, dtype=np.float64) + 0.5) * (
        math.pi / points_per_branch
    )
    x_grid = 0.5 * (1.0 - np.cos(theta))
    y_upper = np.interp(x_grid, upper_x, upper_y)
    y_lower = np.interp(x_grid, lower_x, lower_y)
    cp_upper = np.interp(x_grid, upper_x, upper_cp)
    cp_lower = np.interp(x_grid, lower_x, lower_cp)

    geometry = np.stack([y_upper, y_lower, x_grid], axis=0)
    pressure = np.stack([cp_upper, cp_lower], axis=0)
    return geometry, pressure


def pressure_force_coefficients(surface: dict[str, np.ndarray], aoa_deg: float) -> tuple[float, float]:
    x = surface["x"]
    y = surface["y"]
    cp = surface["Pressure_Coefficient"]
    next_x = np.roll(x, -1)
    next_y = np.roll(y, -1)
    delta_x = next_x - x
    delta_y = next_y - y
    cp_midpoint = 0.5 * (cp + np.roll(cp, -1))
    orientation = np.sign(np.sum(x * next_y - next_x * y))
    force_x = -orientation * np.sum(cp_midpoint * delta_y)
    force_y = orientation * np.sum(cp_midpoint * delta_x)
    angle = math.radians(aoa_deg)
    drag = force_x * math.cos(angle) + force_y * math.sin(angle)
    lift = -force_x * math.sin(angle) + force_y * math.cos(angle)
    return float(lift), float(drag)


def pressure_moment_coefficient(
    surface: dict[str, np.ndarray], reference_x: float = 0.25, reference_y: float = 0.0
) -> float:
    """Integrate the pressure moment about a fixed reference point."""
    x = surface["x"]
    y = surface["y"]
    cp = surface["Pressure_Coefficient"]
    next_x = np.roll(x, -1)
    next_y = np.roll(y, -1)
    delta_x = next_x - x
    delta_y = next_y - y
    next_cp = np.roll(cp, -1)
    delta_cp = next_cp - cp
    orientation = np.sign(np.sum(x * next_y - next_x * y))
    # Exact segment integral when coordinates and pressure vary linearly.
    radial_tangent_0 = (x - reference_x) * delta_x + (y - reference_y) * delta_y
    radial_tangent_slope = delta_x**2 + delta_y**2
    moment_z = orientation * np.sum(
        cp * radial_tangent_0
        + 0.5 * (cp * radial_tangent_slope + delta_cp * radial_tangent_0)
        + (1.0 / 3.0) * delta_cp * radial_tangent_slope
    )
    return float(moment_z)


def _last_match(pattern: str, text: str) -> float | None:
    matches = re.findall(pattern, text, flags=re.IGNORECASE)
    return float(matches[-1].rstrip(".,;")) if matches else None


@dataclass(frozen=True)
class EndpointResult:
    geometry: np.ndarray
    pressure: np.ndarray
    lift: float
    drag: float
    moment_z: float
    maximum_thickness: float
    residual_log10: float
    iterations: int
    deformation_error: float
    minimum_cell_area: float
    wall_seconds: float


class SU2EndpointRunner:
    """Turn one 38-D Hicks--Henne design into a quality-checked SU2 label.

    The mesh and case template are external solver assets. Each call uses a
    candidate-specific directory, first runs mesh deformation, then Euler
    flow, and records pressure plus aerodynamic coefficients. Successful
    labels can be reused from the candidate cache; failed attempts remain on
    disk for diagnosis and are never silently counted as training labels.
    """

    def __init__(self, config: dict[str, Any], workspace: Path):
        self.config = config
        self.workspace = workspace
        self.experiment_dir = Path(__file__).resolve().parent
        su2 = config["su2"]
        self.template_path = _resolve_path(
            workspace,
            su2.get(
                "template",
                self.experiment_dir / "quickstart" / "inv_NACA0012.cfg",
            ),
        )
        self.mesh_path = _resolve_path(
            workspace,
            su2.get(
                "mesh",
                self.experiment_dir / "quickstart" / "mesh_NACA0012_inv.su2",
            ),
        )
        self.su2_bin = _resolve_path(
            workspace,
            su2.get("binary_dir", workspace / "tools" / "su2-8.5.0" / "runtime" / "bin"),
        )
        self.su2_def = self.su2_bin / "SU2_DEF.exe"
        self.su2_cfd = self.su2_bin / "SU2_CFD.exe"
        for path in (self.template_path, self.mesh_path, self.su2_def, self.su2_cfd):
            if not path.exists():
                raise FileNotFoundError(path)
        self.template = self.template_path.read_text(encoding="utf-8")
        shape = config["shape"]
        self.centers = [float(value) for value in shape["centers"]]
        self.surfaces = [str(value) for value in shape["surfaces"]]
        self.dimension = len(self.centers) * len(self.surfaces)
        if self.dimension != int(shape["dimension"]):
            raise ValueError("Shape dimension does not match centers and surfaces")
        self.points_per_branch = int(shape["surface_points_per_branch"])
        self.threads = int(su2["threads"])
        self.residual_limit = float(su2.get("dataset_acceptance_residual_log10", -8.0))
        self.aoa_deg = float(su2["angle_of_attack_deg"])
        self.dataset_overrides = {
            str(key): str(value) for key, value in su2.get("dataset_only_overrides", {}).items()
        }
        iterations = int(su2["maximum_inner_iterations"])
        if "ITER" in self.dataset_overrides and int(self.dataset_overrides["ITER"]) != iterations:
            raise ValueError("SU2 maximum_inner_iterations differs from dataset ITER override")
        # Do not merely describe the physical state in JSON while inheriting
        # potentially different values from a caller-supplied case template.
        self.physical_options = {
            "SOLVER": str(su2["solver"]),
            "MACH_NUMBER": f"{float(su2['mach']):.17g}",
            "AOA": f"{self.aoa_deg:.17g}",
            "FREESTREAM_PRESSURE": f"{float(su2['freestream_pressure_pa']):.17g}",
            "FREESTREAM_TEMPERATURE": f"{float(su2['freestream_temperature_k']):.17g}",
            "ITER": str(iterations),
        }
        self.cleanup_successful_endpoint_meshes = bool(
            su2.get("cleanup_successful_endpoint_meshes", False)
        )
        moment_reference = config.get("optimization", {}).get(
            "moment_reference", [0.25, 0.0, 0.0]
        )
        self.moment_reference_x = float(moment_reference[0])
        self.moment_reference_y = float(moment_reference[1])

    def _render_config(self, amplitudes: np.ndarray, *, flow: bool) -> str:
        if amplitudes.shape != (self.dimension,):
            raise ValueError(f"Expected {self.dimension} amplitudes")
        definitions = [
            (surface, center)
            for surface in self.surfaces
            for center in self.centers
        ]
        text = self.template
        for key, value in self.physical_options.items():
            text = _set_option(text, key, value)
        text = _set_option(
            text, "DV_KIND", ", ".join("HICKS_HENNE" for _ in definitions)
        )
        text = _set_option(
            text,
            "DV_PARAM",
            "; ".join(
                f"( {SURFACE_FLAGS[surface]}, {center:.12g} )"
                for surface, center in definitions
            ),
        )
        text = _set_option(
            text, "DV_VALUE", ", ".join(f"{value:.17g}" for value in amplitudes)
        )
        text = _set_option(text, "DEFORM_LINEAR_SOLVER", "CONJUGATE_GRADIENT")
        text = _set_option(text, "DEFORM_LINEAR_SOLVER_PREC", "JACOBI")
        text = _set_option(text, "DEFORM_LINEAR_SOLVER_ITER", "1000")
        text = _set_option(text, "DEFORM_LINEAR_SOLVER_ERROR", "1E-10")
        text = _set_option(text, "MESH_OUT_FILENAME", "mesh_deformed")
        text = _set_option(text, "HISTORY_OUTPUT", "(ITER, RMS_RES, AERO_COEFF)")
        text = _set_option(
            text, "VOLUME_OUTPUT", "(COORDINATES, SOLUTION, PRIMITIVE, PRESSURE_COEFF)"
        )
        text = _set_option(text, "WRT_RESTART_COMPACT", "NO")
        text = _set_option(text, "SCREEN_WRT_FREQ_INNER", "50")
        text = _set_option(text, "OUTPUT_FILES", "(SURFACE_CSV)")
        if flow:
            text = _set_option(text, "MESH_FILENAME", "mesh_deformed.su2")
            text = _set_option(text, "CONV_FILENAME", "history")
            text = _set_option(text, "SURFACE_FILENAME", "surface_flow")
            text = _set_option(text, "RESTART_FILENAME", "restart_flow")
        else:
            text = _set_option(text, "MESH_FILENAME", "mesh_baseline.su2")
        for key, value in self.dataset_overrides.items():
            text = _set_option(text, key, value)
        return text

    @staticmethod
    def _run(command: list[str], workdir: Path, log_path: Path) -> tuple[str, float]:
        started = time.perf_counter()
        completed = subprocess.run(
            command,
            cwd=workdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        elapsed = time.perf_counter() - started
        log_path.write_text(completed.stdout, encoding="utf-8")
        if completed.returncode != 0 or "Exit Success" not in completed.stdout:
            raise RuntimeError(
                f"Command failed ({completed.returncode}): {' '.join(command)}; "
                f"see {log_path}"
            )
        return completed.stdout, elapsed

    def run(self, amplitudes: np.ndarray, endpoint_dir: Path) -> EndpointResult:
        """Evaluate one physical coefficient vector (chord units).

        A previous successful result is accepted only when its stored design
        vector exactly equals the requested one. This guards restartability
        without accidentally assigning another shape's Cp field to a label.
        """
        result_path = endpoint_dir / "endpoint.npz"
        summary_path = endpoint_dir / "summary.json"
        if result_path.exists() and summary_path.exists():
            summary = _read_json(summary_path)
            cached_amplitudes = np.asarray(summary.get("amplitudes", []))
            if (
                summary.get("success")
                and cached_amplitudes.shape == amplitudes.shape
                and np.array_equal(cached_amplitudes, amplitudes)
            ):
                saved = np.load(result_path)
                return EndpointResult(
                    geometry=saved["geometry"],
                    pressure=saved["pressure"],
                    lift=float(summary["lift"]),
                    drag=float(summary["drag"]),
                    moment_z=float(summary.get("moment_z", float("nan"))),
                    maximum_thickness=float(
                        summary.get(
                            "maximum_thickness",
                            np.max(saved["geometry"][0] - saved["geometry"][1]),
                        )
                    ),
                    residual_log10=float(summary["residual_log10"]),
                    iterations=int(summary["iterations"]),
                    deformation_error=float(summary["deformation_error"]),
                    minimum_cell_area=float(summary["minimum_cell_area"]),
                    wall_seconds=float(summary["wall_seconds"]),
                )

        endpoint_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.mesh_path, endpoint_dir / "mesh_baseline.su2")
        deform_config = endpoint_dir / "deform.cfg"
        flow_config = endpoint_dir / "flow.cfg"
        deform_config.write_text(
            self._render_config(amplitudes, flow=False), encoding="utf-8"
        )
        flow_config.write_text(
            self._render_config(amplitudes, flow=True), encoding="utf-8"
        )

        deform_output, deform_seconds = self._run(
            [str(self.su2_def), deform_config.name],
            endpoint_dir,
            endpoint_dir / "deform.log",
        )
        deformation_error = _last_match(r"Error:\s*([+\-0-9.eE]+)", deform_output)
        minimum_cell_area = _last_match(
            r"Min\. area:\s*([+\-0-9.eE]+)", deform_output
        )
        if deformation_error is None or deformation_error > 1.0e-8:
            raise RuntimeError(f"Mesh deformation did not converge in {endpoint_dir}")
        if minimum_cell_area is None or minimum_cell_area <= 0.0:
            raise RuntimeError(f"Invalid mesh cell area in {endpoint_dir}")

        flow_output, flow_seconds = self._run(
            [str(self.su2_cfd), "-t", str(self.threads), flow_config.name],
            endpoint_dir,
            endpoint_dir / "flow.log",
        )
        del flow_output
        surface = _read_numeric_csv(endpoint_dir / "surface_flow.csv")
        history = _read_numeric_csv(endpoint_dir / "history.csv")
        for field in ("Inner_Iter", "rms[Rho]", "CL", "CD"):
            if field not in history:
                raise KeyError(f"Missing history field {field}")
        residual = float(history["rms[Rho]"][-1])
        if residual > self.residual_limit:
            raise RuntimeError(
                f"Flow residual {residual} exceeds {self.residual_limit} in {endpoint_dir}"
            )

        geometry, pressure = canonicalize_surface(surface, self.points_per_branch)
        if float(np.min(geometry[0] - geometry[1])) <= 0.0:
            raise RuntimeError(f"Self-intersecting canonical airfoil in {endpoint_dir}")
        lift_integrated, drag_integrated = pressure_force_coefficients(
            surface, self.aoa_deg
        )
        moment_integrated = pressure_moment_coefficient(
            surface, self.moment_reference_x, self.moment_reference_y
        )
        lift = float(history["CL"][-1])
        drag = float(history["CD"][-1])
        moment_z = float(history["CMz"][-1]) if "CMz" in history else float("nan")
        maximum_thickness = float(np.max(geometry[0] - geometry[1]))
        lift_error = abs(lift_integrated - lift) / max(abs(lift), np.finfo(float).eps)
        drag_error = abs(drag_integrated - drag) / max(abs(drag), np.finfo(float).eps)
        if max(lift_error, drag_error) > 1.0e-7:
            raise RuntimeError(f"Cp force integration mismatch in {endpoint_dir}")
        moment_error = (
            abs(moment_integrated - moment_z) / max(abs(moment_z), np.finfo(float).eps)
            if np.isfinite(moment_z)
            else float("nan")
        )
        moment_absolute_error = (
            abs(moment_integrated - moment_z) if np.isfinite(moment_z) else float("nan")
        )
        # SU2's surface moment accumulation is not identical to postprocessed
        # linear-panel integration.  Keep the SU2 history value as the label
        # and retain this tight audit to catch sign/reference mistakes.
        if (
            np.isfinite(moment_error)
            and moment_error > 5.0e-3
            and moment_absolute_error > 5.0e-5
        ):
            raise RuntimeError(f"Cp moment integration mismatch in {endpoint_dir}")

        np.savez_compressed(result_path, geometry=geometry, pressure=pressure)
        summary = {
            "success": True,
            "amplitudes": amplitudes.tolist(),
            "lift": lift,
            "drag": drag,
            "moment_z": moment_z,
            "maximum_thickness": maximum_thickness,
            "residual_log10": residual,
            "iterations": int(history["Inner_Iter"][-1]) + 1,
            "deformation_error": deformation_error,
            "minimum_cell_area": minimum_cell_area,
            "cp_lift_relative_error": lift_error,
            "cp_drag_relative_error": drag_error,
            "cp_moment_relative_error": moment_error,
            "cp_moment_absolute_error": moment_absolute_error,
            "wall_seconds": deform_seconds + flow_seconds,
        }
        write_json(summary_path, summary)
        if self.cleanup_successful_endpoint_meshes:
            for generated_mesh in (
                endpoint_dir / "mesh_baseline.su2",
                endpoint_dir / "mesh_deformed.su2",
            ):
                generated_mesh.unlink(missing_ok=True)
        return EndpointResult(
            geometry=geometry,
            pressure=pressure,
            lift=lift,
            drag=drag,
            moment_z=moment_z,
            maximum_thickness=maximum_thickness,
            residual_log10=residual,
            iterations=int(history["Inner_Iter"][-1]) + 1,
            deformation_error=deformation_error,
            minimum_cell_area=minimum_cell_area,
            wall_seconds=deform_seconds + flow_seconds,
        )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: Path) -> dict[str, Any]:
    current = _read_json(path)
    parent = current.get("extends")
    if parent is None:
        return current
    parent_path = Path(parent)
    if not parent_path.is_absolute():
        parent_path = path.parent / parent_path
    inherited = load_config(parent_path.resolve())
    return _deep_merge(inherited, current)


def _shape_basis(config: dict[str, Any]) -> np.ndarray:
    """Return the analytic Hicks--Henne geometry basis [d, 3, n]."""
    shape = config["shape"]
    centers = [float(value) for value in shape["centers"]]
    surfaces = [str(value) for value in shape["surfaces"]]
    points = int(shape["surface_points_per_branch"])
    theta = (np.arange(points, dtype=np.float64) + 0.5) * math.pi / points
    x_grid = 0.5 * (1.0 - np.cos(theta))
    basis = np.zeros((len(centers) * len(surfaces), 3, points), dtype=np.float64)
    index = 0
    for surface in surfaces:
        for center in centers:
            exponent = math.log10(0.5) / math.log10(center)
            bump = np.sin(math.pi * np.power(x_grid, exponent)) ** 3
            if surface == "lower":
                basis[index, 1] = -bump
            elif surface == "upper":
                basis[index, 0] = bump
            else:
                raise ValueError(f"Unsupported surface {surface!r}")
            index += 1
    if basis.shape[0] != int(shape["dimension"]):
        raise ValueError("Analytic basis dimension does not match configuration")
    return basis


# Budget-matched subsets.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPOSITORY_ROOT / "data" / "NACA" / "data"
SUBSETS_ROOT = RUN_ROOT / "subsets"
TRIPLES_PER_SCALE = 1024


def _copy_input(source: Path, destination: Path) -> None:
    """Copy a small shared file into a new output tree, retaining its bytes."""

    with source.open("rb") as input_stream, destination.open("xb") as output_stream:
        shutil.copyfileobj(input_stream, output_stream, length=8 * 1024 * 1024)


def prepare(*, source_triples: Path, fno_pool: Path, validation_npz: Path,
            test_npz: Path, config: Path, output_root: Path, fno_validation_npz: Path,
            scales: tuple[int, ...] = SCALES,
            triples_per_scale: int = TRIPLES_PER_SCALE) -> dict[str, Any]:
    """Publish matched label budgets from M3 neighbors and independent FNO points."""

    # Resolve the canonical FNO paths before validating the full set of inputs.
    fno_pool = saved_path(fno_pool.resolve())
    fno_validation_npz = saved_path(fno_validation_npz.resolve())
    inputs = (source_triples, fno_pool, validation_npz, test_npz, config, fno_validation_npz)
    inputs = tuple(path.resolve(strict=True) for path in inputs)
    source_triples, fno_pool, validation_npz, test_npz, config, fno_validation_npz = inputs
    if len(set(inputs)) != len(inputs):
        raise ValueError("Each source/held-out/config input must be a distinct file")
    if not scales or any(scale not in SCALES for scale in scales):
        raise ValueError(f"Scales must come from {SCALES}")
    if triples_per_scale <= 0:
        raise ValueError("Triples per scale must be positive")
    target = output_root.resolve()
    subsets_root = SUBSETS_ROOT.resolve()
    split_storage = target.name == "subsets" and is_main(target.parent)
    fno_target = fno_root(target.parent) / "subsets" if split_storage else target
    cohort_target = (target.name == "subsets" and target.is_relative_to(DATA_ROOT.resolve())
                     and all(path.parent == target.parent or
                             (split_storage and path in (fno_pool, fno_validation_npz)
                              and path.parent == fno_target.parent) for path in inputs))
    if target != subsets_root and not target.is_relative_to(subsets_root) and not cohort_target:
        raise ValueError(f"Output directory must be {SUBSETS_ROOT} or a child of it")
    if split_storage and not fno_target.resolve().is_relative_to(DATA_ROOT.resolve()):
        raise ValueError("The shared FNO subset directory must stay inside the generated data tree")
    destinations = (target, fno_target) if split_storage else (target,)
    for destination in destinations:
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {destination}")

    triple_rows = triples_per_scale * max(scales)
    pool_rows = 3 * triple_rows
    _check_neighbor_source(source_triples)
    _check_independent_pool(fno_pool)
    _check_selected_quality(source_triples, fno_pool,
                            triple_rows=triple_rows, pool_rows=pool_rows)
    _check_heldout_overlap(source_triples, fno_pool, validation_npz, test_npz,
                           triple_rows=triple_rows, pool_rows=pool_rows)
    source_config = _read_json(config)
    if not heldout_enabled(source_config):
        raise ValueError("Subset publication requires the v2 held-out protocol")
    validate_disjoint([source_triples, fno_pool, validation_npz, fno_validation_npz, test_npz])
    _check_independent_pool(fno_validation_npz)
    if len(read_prefix(fno_validation_npz, "amplitude")) != source_config["heldout_protocol"]["fno_validation_points"]:
        raise ValueError("FNO validation point count differs from configuration")
    if source_config["shape"]["dimension"] != 38:
        raise ValueError("The registered NACA experiment has 38 shape variables")
    neighbors = source_config.get("training_neighbors_without_base", {})
    if (neighbors.get("enabled") is not True or neighbors.get("count") != 3
            or neighbors.get("time") != 0.0025
            or neighbors.get("fno_seed") != int(read_prefix(fno_pool, "seed"))):
        raise ValueError("Configuration must match three OU neighbors and the independent FNO seed")
    if float(read_prefix(source_triples, "uniform_bound_chords")) != 0.005:
        raise ValueError("Expected the registered ±0.005 training box")

    # A staging directory prevents a partially written subset tree from
    # appearing at the published location if extraction is interrupted.
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".naca-subsets-", dir=DATA_ROOT) as temporary:
        stage = Path(temporary) / "experiment"
        staged = {"diol": stage, "output": Path(temporary) / "fno" if split_storage else stage}
        plan: dict[str, Any] = {
            "schema_version": 2,
            "source_sha256": {
                "full_triples": _sha256(source_triples),
                "fno_pool": _sha256(fno_pool),
                "validation": _sha256(validation_npz),
                "test": _sha256(test_npz),
                "config": _sha256(config),
            },
            "selection": "accepted-row prefix after SU2 quality filtering",
            "sobol_note": "Quality filtering means accepted rows need not form an exact Sobol net.",
            "training_layout": TRAINING_LAYOUT,
            "endpoint_roles": list(TRAINING_ENDPOINT_ROLES),
            "training_time": 0.0025,
            "fno_sampling": "independent_scrambled_sobol",
            "center_overlap": "The latent base has no training label; FNO uses its own independent Sobol stream.",
            "scales": {},
        }
        plan["source_sha256"]["fno_validation"] = _sha256(fno_validation_npz)
        for scale in scales:
            ou_count = triples_per_scale * scale
            output_count = 3 * ou_count
            ou_indices = _candidate_prefix(source_triples, ou_count)
            output_indices = _candidate_prefix(fno_pool, output_count)
            for arm, source, count in (
                ("diol", source_triples, ou_count),
                ("output", fno_pool, output_count),
            ):
                directory = staged[arm] / f"x{scale}" / arm
                directory.mkdir(parents=True)
                write_prefix_archive(
                    source, directory / "train.npz", rows=count,
                    singleton_fields=SOURCE_SINGLETON_FIELDS if arm == "diol" else POOL_SINGLETON_FIELDS,
                    rejection_count=_reject_count(ou_indices if arm == "diol" else output_indices),
                )
                arm_validation = fno_validation_npz if arm == "output" else validation_npz
                for name, path in (("validation.npz", arm_validation),
                                   ("test.npz", test_npz),
                                   ("config.input.json", config)):
                    _copy_input(path, directory / name)
            plan["scales"][str(scale)] = {
                "diol_triples": ou_count,
                "diol_su2_labels": 3 * ou_count,
                "output_points": output_count,
                "output_su2_labels": output_count,
                "shared_center_labels": 0,
                "diol_rejected_candidates_before_last": _reject_count(ou_indices),
                "output_rejected_candidates_before_last": _reject_count(output_indices),
                "train_sha256": {
                    arm: _sha256(staged[arm] / f"x{scale}" / arm / "train.npz")
                    for arm in ("diol", "output")
                },
            }
        (stage / "subset_plan.json").write_text(
            json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        # Publish the combined manifest last, so neither arm is visible to
        # consumers through the plan until both trees have been built.
        if split_storage:
            fno_target.parent.mkdir(parents=True, exist_ok=True)
            os.rename(staged["output"], fno_target)
        try:
            os.rename(stage, target)
        except OSError:
            if split_storage:
                os.rename(fno_target, staged["output"])
            raise
    return plan


def subsets_main(argv: list[str] | None = None) -> None:
    """Publish x1/x2/x4/x8 prefixes with equal labels in the two methods."""
    parser = argparse.ArgumentParser(description="Extract NACA training subsets.")
    parser.add_argument("--data-root", type=Path, help="Experiment directory (defaults to the published NACA case)")
    parser.add_argument("--source-triples", type=Path)
    parser.add_argument("--fno-pool", type=Path, help="Independent FNO training archive")
    parser.add_argument("--validation-npz", type=Path)
    parser.add_argument("--fno-validation-npz", type=Path, help="Independent FNO validation archive")
    parser.add_argument("--test-npz", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-root", type=Path, help="Defaults to the experiment's subsets directory")
    args = parser.parse_args(argv)
    root = args.data_root or SUBSETS_ROOT.parent
    args.output_root = args.output_root or root / "subsets"
    sources = {"source_triples": "train.npz", "fno_pool": "fno_train.npz",
               "validation_npz": "validation.npz", "fno_validation_npz": "fno_validation.npz",
               "test_npz": "test.npz", "config": "config.input.json"}
    # An explicit file list from a custom experiment cannot implicitly pick
    # up missing files from the published case (in particular FNO validation).
    supplied = [key for key in sources if getattr(args, key) is not None]
    if args.data_root is None and supplied and len(supplied) < len(sources):
        missing = ", ".join("--" + k.replace("_", "-") for k in sources if k not in supplied)
        parser.error(f"Provide --data-root or the missing inputs: {missing}")
    plan = prepare(
        **{key: getattr(args, key) or raw_path(root, filename) for key, filename in sources.items()},
        output_root=args.output_root,
    )
    print(json.dumps({"output_root": str(args.output_root.resolve()),
                      "scales": plan["scales"]}, indent=2))


def main(argv: list[str] | None = None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "subsets":
        subsets_main(arguments[1:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("command", choices=("subsets",))
        parser.parse_args(arguments)


if __name__ == "__main__":
    main()
