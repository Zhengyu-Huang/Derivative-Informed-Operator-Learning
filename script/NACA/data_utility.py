"""Shared NACA data-generation and subset-extraction utilities.

Generation entry point: `python -m script.NACA.generate_data`.
Generation writes three-neighbor training groups and an independent FNO pool.
Create budget-matched prefixes with `python -m script.NACA.data_utility subsets`.
"""

from __future__ import annotations

import argparse
import copy
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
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
from typing import Any, Callable
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc


SURFACE_FLAGS = {"upper": 1, "lower": 0}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _resolve_path(workspace: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else workspace / path


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
        self.residual_limit = float(
            su2.get("dataset_acceptance_residual_log10", su2.get("residual_log10_max", -8.0))
        )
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
        _write_json(summary_path, summary)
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


SUFFIXES = ("center", "minus", "plus")
EDGES = (("center", "minus"), ("center", "plus"), ("minus", "plus"))


def _local_pair_samples(
    *,
    count: int,
    dimension: int,
    bound: float,
    rho: float,
    beta: float,
    seed: int,
    secondary_seed: int,
) -> dict[str, np.ndarray]:
    """Return one uniform center and two conditionally independent OU neighbors."""

    exponent = math.ceil(math.log2(max(count, 1)))
    # The primary 2d engine exactly matches the existing centered-triple
    # construction, so both experiments share centers.  A separate scrambled
    # engine supplies the second independent direction without changing them.
    primary = qmc.Sobol(
        d=2 * dimension, scramble=True, seed=seed
    ).random_base2(exponent)[:count]
    secondary = qmc.Sobol(
        d=dimension, scramble=True, seed=secondary_seed
    ).random_base2(exponent)[:count]
    epsilon = np.finfo(np.float64).eps
    primary = np.clip(primary, epsilon, 1.0 - epsilon)
    secondary = np.clip(secondary, epsilon, 1.0 - epsilon)
    latent_center = ndtri(primary[:, :dimension])
    innovation_minus = ndtri(primary[:, dimension:])
    innovation_plus = ndtri(secondary)
    latent_minus = rho * latent_center + beta * innovation_minus
    latent_plus = rho * latent_center + beta * innovation_plus

    def amplitudes(latent: np.ndarray) -> np.ndarray:
        return bound * (2.0 * ndtr(latent) - 1.0)

    return {
        "latent_center": latent_center,
        "latent_minus": latent_minus,
        "latent_plus": latent_plus,
        "innovation_minus": innovation_minus,
        "innovation_plus": innovation_plus,
        "amplitude_center": amplitudes(latent_center),
        "amplitude_minus": amplitudes(latent_minus),
        "amplitude_plus": amplitudes(latent_plus),
    }


def _three_neighbor_samples(*, count: int, dimension: int, bound: float,
                            rho: float, beta: float, seed: int,
                            secondary_seed: int, third_seed: int) -> dict[str, np.ndarray]:
    """Three OU neighbors of a latent base; the base has no pressure label.

    Archive suffixes center/minus/plus are retained for the three-endpoint
    readers, but represent neighbor_1/neighbor_2/neighbor_3 in this layout.
    """
    original = _local_pair_samples(count=count, dimension=dimension, bound=bound,
                                  rho=rho, beta=beta, seed=seed,
                                  secondary_seed=secondary_seed)
    exponent = math.ceil(math.log2(max(count, 1)))
    uniform = qmc.Sobol(d=dimension, scramble=True, seed=third_seed).random_base2(exponent)[:count]
    epsilon = np.finfo(np.float64).eps
    third = ndtri(np.clip(uniform, epsilon, 1.0 - epsilon))
    base = original["latent_center"]
    result = {"latent_base": base, "amplitude_base": original["amplitude_center"]}
    for suffix, innovation in zip(SUFFIXES, (original["innovation_minus"],
                                            original["innovation_plus"], third)):
        latent = rho * base + beta * innovation
        result[f"innovation_{suffix}"] = innovation
        result[f"latent_{suffix}"] = latent
        result[f"amplitude_{suffix}"] = bound * (2.0 * ndtr(latent) - 1.0)
    return result


def _empty_records() -> dict[str, list[Any]]:
    records: dict[str, list[Any]] = {}
    for suffix in SUFFIXES:
        for field in (
            "geometry",
            "pressure",
            "lift",
            "drag",
            "moment",
            "maximum_thickness",
            "residual",
            "iterations",
            "wall_seconds",
        ):
            records[f"{field}_{suffix}"] = []
    return records


def _generate_split(
    *,
    split: str,
    target_count: int,
    samples: dict[str, np.ndarray],
    runner: SU2EndpointRunner,
    basis: np.ndarray,
    bound: float,
    rho: float,
    beta: float,
    output_dir: Path,
    baseline_holder: dict[str, np.ndarray],
    baseline_consistency_rtol: float,
    endpoint_workers: int,
    candidate_offset: int = 0,
    progress_callback: Callable[[int, int, int], None] | None = None,
) -> dict[str, np.ndarray]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = _empty_records()
    accepted_indices: list[int] = []
    baseline_estimates: list[np.ndarray] = []
    rejection_count = 0
    rejectable_messages = (
        "Self-intersecting canonical airfoil",
        "Invalid mesh cell area",
        "Mesh deformation did not converge",
        "Flow residual",
    )
    candidate_count = samples["latent_center"].shape[0]
    for candidate_index in range(candidate_count):
        if len(accepted_indices) == target_count:
            break
        global_candidate_index = candidate_offset + candidate_index
        triple_dir = output_dir / "raw" / split / f"triple_{global_candidate_index:05d}"
        amplitudes = {
            suffix: samples[f"amplitude_{suffix}"][candidate_index]
            for suffix in SUFFIXES
        }
        rejection_path = triple_dir / "rejection.json"
        try:
            if rejection_path.exists():
                previous = _read_json(rejection_path)
                if all(
                    np.array_equal(
                        np.asarray(previous.get(f"amplitude_{suffix}", [])),
                        amplitudes[suffix],
                    )
                    for suffix in SUFFIXES
                ):
                    raise RuntimeError(str(previous["reason"]))
            with ThreadPoolExecutor(max_workers=endpoint_workers) as executor:
                futures = {
                    suffix: executor.submit(
                        runner.run, amplitudes[suffix], triple_dir / suffix
                    )
                    for suffix in SUFFIXES
                }
                results = {suffix: futures[suffix].result() for suffix in SUFFIXES}
        except RuntimeError as error:
            if not any(message in str(error) for message in rejectable_messages):
                raise
            rejection_count += 1
            _write_json(
                rejection_path,
                {
                    "candidate_index": global_candidate_index,
                    **{
                        f"amplitude_{suffix}": amplitudes[suffix].tolist()
                        for suffix in SUFFIXES
                    },
                    "reason": str(error),
                },
            )
            print(f"[{split}] rejected candidate {global_candidate_index}: {error}", flush=True)
            if progress_callback is not None:
                progress_callback(len(accepted_indices), global_candidate_index, rejection_count)
            continue

        accepted_indices.append(candidate_index)
        for suffix in SUFFIXES:
            result = results[suffix]
            amplitude = amplitudes[suffix]
            baseline_estimates.append(
                result.geometry - np.einsum("d,dcn->cn", amplitude, basis)
            )
            for field, value in (
                ("geometry", result.geometry),
                ("pressure", result.pressure),
                ("lift", result.lift),
                ("drag", result.drag),
                ("moment", result.moment_z),
                ("maximum_thickness", result.maximum_thickness),
                ("residual", result.residual_log10),
                ("iterations", result.iterations),
                ("wall_seconds", result.wall_seconds),
            ):
                records[f"{field}_{suffix}"].append(value)
        center = results["center"]
        minus = results["minus"]
        plus = results["plus"]
        print(
            f"[{split}] triple {len(accepted_indices)}/{target_count} "
            f"(candidate {global_candidate_index}): "
            f"CD=(0:{center.drag:.6f}, 1:{minus.drag:.6f}, 2:{plus.drag:.6f})",
            flush=True,
        )
        if progress_callback is not None:
            progress_callback(len(accepted_indices), global_candidate_index, rejection_count)

    if len(accepted_indices) != target_count:
        raise RuntimeError(
            f"Only accepted {len(accepted_indices)}/{target_count} triples for {split}; "
            f"the fixed candidate pool of {candidate_count} remaining candidates was exhausted"
        )
    arrays = {key: np.asarray(value) for key, value in records.items()}
    selected = np.asarray(accepted_indices)
    arrays.update({key: value[selected] for key, value in samples.items()})
    estimated_baseline = np.mean(np.stack(baseline_estimates), axis=0)
    if "value" in baseline_holder:
        difference = np.linalg.norm(estimated_baseline - baseline_holder["value"])
        reference = max(np.linalg.norm(baseline_holder["value"]), np.finfo(float).tiny)
        relative_difference = difference / reference
        baseline_holder.setdefault("maximum_relative_difference", np.asarray(0.0))
        baseline_holder["maximum_relative_difference"] = np.asarray(
            max(float(baseline_holder["maximum_relative_difference"]), relative_difference)
        )
        if relative_difference > baseline_consistency_rtol:
            raise RuntimeError("Inconsistent fitted baseline geometry across splits")
    else:
        baseline_holder["value"] = estimated_baseline
    arrays.update(
        {
            "baseline_geometry": baseline_holder["value"],
            "rho": np.asarray(rho),
            "beta": np.asarray(beta),
            "half_step": np.asarray(0.5 * beta),
            "uniform_bound_chords": np.asarray(bound),
            "sampling_kind": np.asarray("uniform_center_two_independent_ou_neighbors"),
            "candidate_indices": selected.astype(np.int64) + candidate_offset,
            "rejection_count": np.asarray(rejection_count, dtype=np.int64),
        }
    )
    if "latent_base" in samples:
        arrays.update(
            sampling_kind=np.asarray("three_ou_neighbors_without_base"),
            training_layout=np.asarray("three_neighbors_without_base"),
            endpoint_roles=np.asarray(["neighbor_1", "neighbor_2", "neighbor_3"]),
            training_time=np.asarray(-math.log(rho)),
        )
    output_path = output_dir / f"{split}.npz"
    np.savez_compressed(output_path, **arrays)
    return arrays


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPOSITORY_ROOT / "data" / "NACA" / "data"
RUN_ROOT = DATA_ROOT / "m3_t2p5e-3"
SUBSETS_ROOT = RUN_ROOT / "subsets"
SCALES = (1, 2, 4, 8)
TRIPLES_PER_SCALE = 1024
SOURCE_SINGLETON_FIELDS = {
    "baseline_geometry", "rho", "beta", "half_step",
    "uniform_bound_chords", "sampling_kind", "rejection_count",
    "training_layout", "endpoint_roles", "training_time",
}
SOURCE_ROW_FIELDS = {
    f"{name}_{suffix}"
    for suffix in ("center", "minus", "plus")
    for name in (
        "geometry", "pressure", "lift", "drag", "moment",
        "maximum_thickness", "residual", "iterations", "wall_seconds",
        "latent", "amplitude",
    )
} | {"innovation_center", "innovation_minus", "innovation_plus", "candidate_indices",
     "latent_base", "amplitude_base"}
SOURCE_REQUIRED = SOURCE_SINGLETON_FIELDS | SOURCE_ROW_FIELDS
# Legacy center-pool extraction remains explicit; it is not a valid M3 FNO pool.
POOL_FROM_SOURCE = {
    "geometry": "geometry_center",
    "pressure": "pressure_center",
    "lift": "lift_center",
    "drag": "drag_center",
    "amplitude": "amplitude_center",
    "residual_log10": "residual_center",
    "candidate_indices": "candidate_indices",
}
POOL_SINGLETON_FIELDS = {
    "sampling_kind", "endpoint_role", "uniform_bound_chords", "seed", "rejection_count",
}
POOL_REQUIRED = set(POOL_FROM_SOURCE) | POOL_SINGLETON_FIELDS
TRAINING_LAYOUT = "three_neighbors_without_base"
TRAINING_ENDPOINT_ROLES = ("neighbor_1", "neighbor_2", "neighbor_3")


def _check_independent_pool(pool: Path) -> None:
    """Refuse a legacy center/neighbor extraction as the independent FNO arm."""
    if missing := POOL_REQUIRED - set(_archive_fields(pool)):
        raise ValueError(f"Independent FNO pool lacks fields: {sorted(missing)}")
    if (str(read_prefix(pool, "sampling_kind").item()) != "independent_scrambled_sobol"
            or str(read_prefix(pool, "endpoint_role").item()) != "independent_fno"):
        raise ValueError("FNO pool must contain independent scrambled Sobol points")
    if float(read_prefix(pool, "uniform_bound_chords")) != 0.005:
        raise ValueError("Expected the registered ±0.005 FNO training box")


def _check_neighbor_source(source: Path) -> None:
    """Storage suffixes are slots: center is neighbor 1, never the latent base."""
    if missing := SOURCE_REQUIRED - set(_archive_fields(source)):
        raise ValueError(f"M3 neighbor archive lacks fields: {sorted(missing)}")
    if (str(read_prefix(source, "training_layout").item()) != TRAINING_LAYOUT
            or tuple(read_prefix(source, "endpoint_roles").tolist()) != TRAINING_ENDPOINT_ROLES):
        raise ValueError("Training must contain three OU neighbors without the base")
    training_time = float(read_prefix(source, "training_time"))
    rho, beta = float(read_prefix(source, "rho")), float(read_prefix(source, "beta"))
    if (not math.isclose(training_time, 0.0025, rel_tol=1e-12, abs_tol=0)
            or not math.isclose(rho, math.exp(-training_time), rel_tol=0, abs_tol=1e-14)
            or not math.isclose(beta, math.sqrt(-math.expm1(-2 * training_time)), rel_tol=0, abs_tol=1e-14)):
        raise ValueError("M3 training requires OU time 0.0025 and its matching rho/beta")


def _archive_fields(path: Path) -> tuple[str, ...]:
    """Return member order and reject non-NPY/duplicate archive entries."""

    with ZipFile(path) as archive:
        names = archive.namelist()
    if len(names) != len(set(names)) or any(not name.endswith(".npy") for name in names):
        raise ValueError(f"Expected unique NPY fields in {path}")
    return tuple(name[:-4] for name in names)


def _read_exact(stream: Any, length: int) -> bytes:
    """Read a fixed byte count; a truncated compressed member is an error."""

    chunks: list[bytes] = []
    remaining = length
    while remaining:
        part = stream.read(remaining)
        if not part:
            raise ValueError(f"Truncated NPY array: needed {remaining} more bytes")
        chunks.append(part)
        remaining -= len(part)
    return b"".join(chunks)


def read_prefix(path: Path, field: str, rows: int | None = None) -> np.ndarray:
    """Read just the first rows of one NPZ field, without inflating the rest.

    ``np.load(path)[field][:rows]`` first decompresses the entire field, which
    can exceed 800 MB in the full triple archive.  NPY rows are contiguous in
    this dataset, so parsing its header and reading only the prefix is exact.
    Object arrays and Fortran order are refused instead of guessed.
    """

    with ZipFile(path) as archive, archive.open(f"{field}.npy") as stream:
        major, minor = np.lib.format.read_magic(stream)
        if (major, minor) == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif (major, minor) == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unsupported NPY version {(major, minor)} in {path}/{field}")
        if fortran or dtype.hasobject:
            raise ValueError(f"Unsupported array order/dtype in {path}/{field}")
        if rows is None:
            selected_shape = shape
        elif not shape or rows < 0 or rows > shape[0]:
            raise ValueError(f"Cannot read {rows} rows from {path}/{field} with shape {shape}")
        else:
            selected_shape = (rows, *shape[1:])
        size = math.prod(selected_shape) * dtype.itemsize
        raw = _read_exact(stream, size)
        return np.frombuffer(raw, dtype=dtype).reshape(selected_shape)


def _candidate_prefix(path: Path, rows: int) -> np.ndarray:
    indices = read_prefix(path, "candidate_indices", rows)
    if indices.shape != (rows,) or indices.dtype.kind not in "iu":
        raise ValueError(f"Bad candidate index shape or dtype in {path}")
    if rows <= 0 or int(indices[0]) < 0 or np.any(np.diff(indices.astype(np.int64)) <= 0):
        raise ValueError(f"Candidate indices must be nonnegative and increase in {path}")
    return indices


def _reject_count(indices: np.ndarray) -> int:
    """Count failed candidates before the last accepted row of a prefix."""

    return int(indices[-1]) + 1 - len(indices)


def _check_shared_source(triples: Path, pool: Path, *, pool_rows: int) -> None:
    """Prove that every supplied center label is the source triple's center."""

    triple_indices = _candidate_prefix(triples, pool_rows)
    pool_indices = _candidate_prefix(pool, pool_rows)
    if not np.array_equal(triple_indices, pool_indices):
        raise ValueError("Center pool candidate order differs from full triples")
    for pool_field, triple_field in POOL_FROM_SOURCE.items():
        if pool_field == "candidate_indices":
            continue
        center = read_prefix(triples, triple_field, pool_rows)
        point = read_prefix(pool, pool_field, pool_rows)
        if not np.array_equal(center, point):
            raise ValueError(f"Center pool {pool_field} differs from {triple_field}")


def _check_selected_quality(triples: Path, pool: Path, *, triple_rows: int,
                            pool_rows: int) -> None:
    """Check the accepted training prefix against the registered quality gate."""

    for suffix in ("center", "minus", "plus"):
        geometry = read_prefix(triples, f"geometry_{suffix}", triple_rows)
        pressure = read_prefix(triples, f"pressure_{suffix}", triple_rows)
        amplitude = read_prefix(triples, f"amplitude_{suffix}", triple_rows)
        residual = read_prefix(triples, f"residual_{suffix}", triple_rows)
        if geometry.shape != (triple_rows, 3, 256) or pressure.shape != (triple_rows, 2, 256):
            raise ValueError(f"Unexpected NACA geometry/pressure shape at {suffix}")
        if amplitude.shape != (triple_rows, 38) or np.max(np.abs(amplitude)) > 0.005 + 1e-12:
            raise ValueError(f"Training amplitudes leave the registered box at {suffix}")
        if (not np.isfinite(geometry).all() or not np.isfinite(pressure).all()
                or not np.isfinite(amplitude).all() or not np.isfinite(residual).all()):
            raise ValueError(f"Nonfinite NACA fields at {suffix}")
        if np.min(geometry[:, 0] - geometry[:, 1]) <= 0 or np.max(residual) > -8.0:
            raise ValueError(f"Geometry or SU2 residual quality failed at {suffix}")
    amplitude = read_prefix(pool, "amplitude", pool_rows)
    residual = read_prefix(pool, "residual_log10", pool_rows)
    geometry = read_prefix(pool, "geometry", pool_rows)
    pressure = read_prefix(pool, "pressure", pool_rows)
    if geometry.shape != (pool_rows, 3, 256) or pressure.shape != (pool_rows, 2, 256):
        raise ValueError("Unexpected independent FNO geometry/pressure shape")
    if amplitude.shape != (pool_rows, 38) or np.max(np.abs(amplitude)) > 0.005 + 1e-12:
        raise ValueError("FNO-pool amplitudes leave the registered box")
    if (not all(np.isfinite(value).all() for value in (amplitude, residual, geometry, pressure))
            or np.max(residual) > -8.0 or np.min(geometry[:, 0] - geometry[:, 1]) <= 0):
        raise ValueError("FNO-pool accepted-label quality failed")


def _check_heldout_overlap(triples: Path, pool: Path, validation: Path,
                           test: Path, *, triple_rows: int, pool_rows: int) -> None:
    """Reject exact training/held-out and DIOL/FNO coefficient overlaps."""

    heldout: set[bytes] = set()
    for heldout_path in (validation, test):
        for suffix in ("center", "minus", "plus"):
            values = read_prefix(heldout_path, f"amplitude_{suffix}")
            if values.ndim != 2 or values.shape[1] != 38:
                raise ValueError(f"Expected 38 shape parameters in {heldout_path}")
            heldout.update(row.tobytes() for row in np.ascontiguousarray(values))
    diol_training: set[bytes] = set()
    for suffix in ("center", "minus", "plus"):
        values = read_prefix(triples, f"amplitude_{suffix}", triple_rows)
        if values.shape != (triple_rows, 38):
            raise ValueError(f"Expected 38 shape parameters in {triples}")
        if any(row.tobytes() in heldout for row in np.ascontiguousarray(values)):
            raise ValueError(f"DIOL {suffix} training labels overlap held-out data")
        diol_training.update(row.tobytes() for row in np.ascontiguousarray(values))
    values = read_prefix(pool, "amplitude", pool_rows)
    if values.shape != (pool_rows, 38):
        raise ValueError(f"Expected 38 shape parameters in {pool}")
    if any(row.tobytes() in heldout for row in np.ascontiguousarray(values)):
        raise ValueError("Independent FNO training labels overlap held-out data")
    if any(row.tobytes() in diol_training for row in np.ascontiguousarray(values)):
        raise ValueError("Independent FNO training labels overlap DIOL neighbor labels")


def write_prefix_archive(source: Path, destination: Path, *, rows: int,
                         singleton_fields: set[str] | frozenset[str] = frozenset(),
                         rejection_count: int | None = None) -> None:
    """Write a field-preserving NPZ prefix without loading the full source.

    The DIOL archive keeps every source field and updates its prefix-specific
    rejection count.  The output archive keeps its seven center-point fields.
    Existing files are never opened for writing.
    """

    fields = _archive_fields(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "x", compression=ZIP_DEFLATED, compresslevel=6,
                 allowZip64=True) as output:
        for field in fields:
            if field == "rejection_count" and rejection_count is not None:
                original = read_prefix(source, field)
                values = np.asarray(rejection_count, dtype=original.dtype)
            else:
                count = None if field in singleton_fields else rows
                values = read_prefix(source, field, count)
            with output.open(f"{field}.npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, values, allow_pickle=False)


def _copy_input(source: Path, destination: Path) -> None:
    """Copy a small shared file into a new output tree, retaining its bytes."""

    with source.open("rb") as input_stream, destination.open("xb") as output_stream:
        shutil.copyfileobj(input_stream, output_stream, length=8 * 1024 * 1024)


def prepare(*, source_triples: Path, center_pool: Path | None = None,
            fno_pool: Path | None = None, validation_npz: Path,
            test_npz: Path, config: Path, output_root: Path,
            scales: tuple[int, ...] = SCALES,
            triples_per_scale: int = TRIPLES_PER_SCALE) -> dict[str, Any]:
    """Publish matched label budgets from M3 neighbors and independent FNO points.

    ``center_pool`` is a CLI/API spelling retained for compatibility; its
    content must now be an explicitly identified independent FNO archive.
    """

    if (center_pool is None) == (fno_pool is None):
        raise ValueError("Supply exactly one independent fno_pool (or center_pool alias)")
    center_pool = fno_pool if fno_pool is not None else center_pool
    inputs = (source_triples, center_pool, validation_npz, test_npz, config)
    inputs = tuple(path.resolve(strict=True) for path in inputs)
    source_triples, center_pool, validation_npz, test_npz, config = inputs
    if len(set(inputs)) != len(inputs):
        raise ValueError("Each source/held-out/config input must be a distinct file")
    if not scales or any(scale not in SCALES for scale in scales):
        raise ValueError(f"Scales must come from {SCALES}")
    if triples_per_scale <= 0:
        raise ValueError("Triples per scale must be positive")
    target = output_root.resolve()
    subsets_root = SUBSETS_ROOT.resolve()
    cohort_target = (target.name == "subsets" and target.is_relative_to(DATA_ROOT.resolve())
                     and all(path.parent == target.parent for path in inputs))
    if target != subsets_root and not target.is_relative_to(subsets_root) and not cohort_target:
        raise ValueError(f"Output directory must be {SUBSETS_ROOT} or a child of it")
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {target}")

    triple_rows = triples_per_scale * max(scales)
    pool_rows = 3 * triple_rows
    _check_neighbor_source(source_triples)
    _check_independent_pool(center_pool)
    _check_selected_quality(source_triples, center_pool,
                            triple_rows=triple_rows, pool_rows=pool_rows)
    _check_heldout_overlap(source_triples, center_pool, validation_npz, test_npz,
                           triple_rows=triple_rows, pool_rows=pool_rows)
    source_config = json.loads(config.read_text(encoding="utf-8"))
    if source_config["shape"]["dimension"] != 38:
        raise ValueError("The registered NACA experiment has 38 shape variables")
    neighbors = source_config.get("training_neighbors_without_base", {})
    if (neighbors.get("enabled") is not True or neighbors.get("count") != 3
            or neighbors.get("time") != 0.0025
            or neighbors.get("fno_seed") != int(read_prefix(center_pool, "seed"))):
        raise ValueError("Configuration must match three OU neighbors and the independent FNO seed")
    if float(read_prefix(source_triples, "uniform_bound_chords")) != 0.005:
        raise ValueError("Expected the registered ±0.005 training box")

    # A staging directory prevents a partially written subset tree from
    # appearing at the published location if extraction is interrupted.
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".naca-subsets-", dir=DATA_ROOT) as temporary:
        stage = Path(temporary)
        plan: dict[str, Any] = {
            "schema_version": 2,
            "source_sha256": {
                "full_triples": _sha256(source_triples),
                "center_pool": _sha256(center_pool),
                "fno_pool": _sha256(center_pool),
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
        for scale in scales:
            ou_count = triples_per_scale * scale
            output_count = 3 * ou_count
            ou_indices = _candidate_prefix(source_triples, ou_count)
            output_indices = _candidate_prefix(center_pool, output_count)
            for arm, source, count in (
                ("diol", source_triples, ou_count),
                ("output", center_pool, output_count),
            ):
                directory = stage / f"x{scale}" / arm
                directory.mkdir(parents=True)
                write_prefix_archive(
                    source, directory / "train.npz", rows=count,
                    singleton_fields=SOURCE_SINGLETON_FIELDS if arm == "diol" else POOL_SINGLETON_FIELDS,
                    rejection_count=_reject_count(ou_indices if arm == "diol" else output_indices),
                )
                for name, path in (("validation.npz", validation_npz),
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
                    arm: _sha256(stage / f"x{scale}" / arm / "train.npz")
                    for arm in ("diol", "output")
                },
            }
        (stage / "subset_plan.json").write_text(
            json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        os.rename(stage, target)  # Fails if another process published target.
    return plan


def write_center_pool(
    source_triples: Path, destination: Path, *, rows: int = 3 * TRIPLES_PER_SCALE * max(SCALES)
) -> None:
    """Legacy helper: extract a center pool only from a base-containing stream.

    New M3 training has no base label. Its first neighbor must never be
    silently relabelled as an independent FNO point.
    """
    source = source_triples.resolve(strict=True)
    target = destination.resolve()
    if source == target:
        raise ValueError("Center-pool output cannot be the source triple archive")
    if rows <= 0:
        raise ValueError("Center-pool row count must be positive")
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing center pool: {target}")
    fields = set(_archive_fields(source))
    if "training_layout" in fields:
        raise ValueError("Cannot extract a center pool from M3 neighbors; use independent fno_train.npz")
    required = set(POOL_FROM_SOURCE.values())
    if missing := required - fields:
        raise ValueError(f"Full triple archive lacks center-pool fields: {sorted(missing)}")
    _candidate_prefix(source, rows)
    target.parent.mkdir(parents=True, exist_ok=True)

    # Build and verify within the target filesystem. A hard link publishes the
    # complete archive atomically and fails if another process already owns the
    # destination; leaving the temporary directory deletes only the staging name.
    with tempfile.TemporaryDirectory(prefix=".naca-center-pool-", dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        with ZipFile(staged, "x", compression=ZIP_DEFLATED, compresslevel=6,
                     allowZip64=True) as output:
            for pool_field, source_field in POOL_FROM_SOURCE.items():
                values = read_prefix(source, source_field, rows)
                with output.open(f"{pool_field}.npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, values, allow_pickle=False)
        with ZipFile(staged) as archive:
            bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupt staged center pool member: {bad_member}")
        _check_shared_source(source, staged, pool_rows=rows)
        os.link(staged, target)


def subsets_main(argv: list[str] | None = None) -> None:
    """Publish x1/x2/x4/x8 prefixes with equal labels in the two methods."""
    parser = argparse.ArgumentParser(description="Extract NACA training subsets.")
    parser.add_argument("--source-triples", type=Path, required=True)
    parser.add_argument("--fno-pool", "--center-pool", dest="fno_pool", type=Path, required=True,
                        help="Independent fno_train.npz; --center-pool is a legacy spelling only")
    parser.add_argument("--validation-npz", type=Path, required=True)
    parser.add_argument("--test-npz", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=SUBSETS_ROOT)
    args = parser.parse_args(argv)
    plan = prepare(
        source_triples=args.source_triples, fno_pool=args.fno_pool,
        validation_npz=args.validation_npz, test_npz=args.test_npz,
        config=args.config, output_root=args.output_root,
    )
    print(json.dumps({"output_root": str(args.output_root.resolve()),
                      "scales": plan["scales"]}, indent=2))


def pool_main(argv: list[str] | None = None) -> None:
    """Legacy base-containing streams only; M3 generation already writes FNO data."""
    parser = argparse.ArgumentParser(description="Legacy NACA center-pool extraction (not M3).")
    parser.add_argument("--source-triples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=3 * TRIPLES_PER_SCALE * max(SCALES))
    args = parser.parse_args(argv)
    write_center_pool(args.source_triples, args.output, rows=args.rows)
    print(json.dumps({"center_pool": str(args.output.resolve()), "rows": args.rows}, indent=2))


def main(argv: list[str] | None = None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "pool":
        pool_main(arguments[1:])
    elif arguments and arguments[0] == "subsets":
        subsets_main(arguments[1:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("command", choices=("pool", "subsets"))
        parser.parse_args(arguments)


if __name__ == "__main__":
    main()
