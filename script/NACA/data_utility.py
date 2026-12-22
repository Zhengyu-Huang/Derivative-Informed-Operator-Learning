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

# Experiment paths and archived result locations.
MAIN_NAME = "m3_t2p5e-3_val512_test512_d1e-3"
RUN_ROOT = Path(__file__).resolve().parents[2] / "data/NACA/data" / MAIN_NAME
_PHYSICAL = "physical_reference_v3"
_GAUSSIAN = "gaussian_reference_v2"


def is_main(source):
    """Only the published case uses the shared sibling FNO data."""
    return Path(source).name == MAIN_NAME


def fno_root(source):
    return Path(source).parent / "fno"


def baseline_training_root(source):
    return (fno_root(source) if is_main(source) else Path(source)) / "training"


def raw_path(source, relative):
    source, relative = Path(source), Path(relative)
    parts = relative.parts
    if is_main(source) and parts:
        if parts[0].startswith(("fno_train.", "fno_validation.")):
            return fno_root(source).joinpath(parts[0][4:], *parts[1:])
        if parts[0] == "raw" and len(parts) > 1 and parts[1] in ("fno_train", "fno_validation"):
            return fno_root(source).joinpath("raw", parts[1][4:], *parts[2:])
    return source / relative


def subset_path(subsets_root, relative):
    """The published subset manifest still indexes both methods by xN/arm."""
    root, relative = Path(subsets_root), Path(relative)
    if (root.name == "subsets" and is_main(root.parent) and len(relative.parts) >= 2
            and relative.parts[0] in ("x1", "x2", "x4", "x8") and relative.parts[1] == "output"):
        root = fno_root(root.parent) / "subsets"
    return root / relative


def saved_path(path, *, legacy=False):
    """Translate an archived absolute path for I/O, leaving its signed bytes intact.

    Only the old baseline used the bare D/training directory. In the new layout
    this root belongs to both DIOL methods. Use legacy=True for old documents.
    """
    path = Path(path)
    if not path.is_absolute() or MAIN_NAME not in path.parts:
        return path
    idx = path.parts.index(MAIN_NAME) + 1
    source, tail = Path(*path.parts[:idx]), path.parts[idx:]
    if tail[:1] in ((_PHYSICAL,), (_GAUSSIAN,)):
        if tail[1:2] == ("training_" + tail[0],):
            return source.joinpath("training", *tail[2:])
        if tail[0] == _GAUSSIAN:
            return source.joinpath("pipeline", "archive_dt", *tail[1:])
        return source.joinpath(*tail[1:])
    if tail[:1] == ("subsets",):
        return subset_path(source / "subsets", Path(*tail[1:]))
    if tail[:1] == ("training",) and ((legacy and len(tail) == 1) or tail[2:3] == ("output",)):
        return fno_root(source).joinpath(*tail)
    return raw_path(source, Path(*tail))


def relocate_records(obj, *, legacy=False):
    """Return a local view of absolute path fields and file-hash dictionary keys."""
    if isinstance(obj, str) and MAIN_NAME in obj and Path(obj).is_absolute():
        return str(saved_path(obj, legacy=legacy))
    if isinstance(obj, dict):
        return {relocate_records(k, legacy=legacy): relocate_records(v, legacy=legacy)
                for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return type(obj)(relocate_records(v, legacy=legacy) for v in obj)
    return obj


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


def replace_with_retry(source: Path, destination: Path) -> None:
    """Allow brief Windows reader/antivirus locks without losing atomic writes."""
    for attempt in range(10):
        try:
            source.replace(destination)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.05 * (attempt + 1))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    replace_with_retry(partial, path)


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


def _three_neighbor_samples(*, count: int, dimension: int, bound: float,
                            rho: float, beta: float, seed: int,
                            secondary_seed: int, third_seed: int) -> dict[str, np.ndarray]:
    """Three OU neighbors of a latent base; the base has no pressure label.

    Archive suffixes center/minus/plus are retained for the three-endpoint
    readers, but represent neighbor_1/neighbor_2/neighbor_3 in this layout.
    """
    exponent = math.ceil(math.log2(max(count, 1)))
    epsilon = np.finfo(np.float64).eps
    # Keep the established streams: base and first innovation share the
    # primary 2d Sobol plan; the other innovations have independent scrambles.
    primary = qmc.Sobol(d=2 * dimension, scramble=True, seed=seed).random_base2(exponent)[:count]
    primary = ndtri(np.clip(primary, epsilon, 1.0 - epsilon))
    base = primary[:, :dimension]
    innovations = [primary[:, dimension:]]
    for stream_seed in (secondary_seed, third_seed):
        uniform = qmc.Sobol(d=dimension, scramble=True, seed=stream_seed).random_base2(exponent)[:count]
        innovations.append(ndtri(np.clip(uniform, epsilon, 1.0 - epsilon)))
    result = {"latent_base": base, "amplitude_base": bound * (2.0 * ndtr(base) - 1.0)}
    for suffix, innovation in zip(SUFFIXES, innovations):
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
    if not {"latent_base", "amplitude_base"}.issubset(samples):
        raise ValueError("Generation requires three OU neighbors without base labels")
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
            "sampling_kind": np.asarray("three_ou_neighbors_without_base"),
            "training_layout": np.asarray("three_neighbors_without_base"),
            "endpoint_roles": np.asarray(["neighbor_1", "neighbor_2", "neighbor_3"]),
            "training_time": np.asarray(-math.log(rho)),
            "candidate_indices": selected.astype(np.int64) + candidate_offset,
            "rejection_count": np.asarray(rejection_count, dtype=np.int64),
        }
    )
    output_path = output_dir / f"{split}.npz"
    np.savez_compressed(output_path, **arrays)
    return arrays


# Shared samplers for validation, normalized testing and FNO labels.
SINGLE_FIELDS = {
    "baseline_geometry", "rho", "beta", "half_step", "uniform_bound_chords",
    "sampling_kind", "rejection_count",
    "training_layout", "endpoint_roles", "training_time", "test_distance", "parameter_norm", "evaluation_points",
}


def plan_digest(samples: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(samples.items()):
        digest.update(f"{key}:{value.shape}:{value.dtype}".encode())
        digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return digest.hexdigest()


def summarize_shard(arrays: dict[str, np.ndarray], *, count: int, bound: float,
                    residual_limit: float) -> dict[str, Any]:
    """Refuse to commit NaNs, partial arrays, or invalid solver results."""
    for key, value in arrays.items():
        if key not in SINGLE_FIELDS and value.shape[0] != count:
            raise ValueError(f"Wrong row count in {key}: {value.shape}")
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError(f"Nonfinite data in {key}")
    indices = arrays["candidate_indices"]
    if not np.all(np.diff(indices) > 0):
        raise ValueError("Candidate indices must be strictly increasing")
    amplitude_min = min(float(arrays[f"amplitude_{suffix}"].min()) for suffix in SUFFIXES)
    amplitude_max = max(float(arrays[f"amplitude_{suffix}"].max()) for suffix in SUFFIXES)
    if amplitude_min < -bound or amplitude_max > bound:
        raise ValueError("A triple left the requested physical box")
    maximum_residual = max(float(arrays[f"residual_{suffix}"].max()) for suffix in SUFFIXES)
    if maximum_residual > residual_limit:
        raise ValueError("A committed endpoint did not meet the fixed residual limit")
    minimum_thickness = min(float((arrays[f"geometry_{suffix}"][:, 0]
                                   - arrays[f"geometry_{suffix}"][:, 1]).min())
                            for suffix in SUFFIXES)
    if minimum_thickness <= 0:
        raise ValueError("A committed airfoil self-intersects")
    return {
        "triples": count,
        "successful_endpoint_labels": 3 * count,
        "first_accepted_candidate": int(indices[0]),
        "last_accepted_candidate": int(indices[-1]),
        "rejected_candidates": int(arrays["rejection_count"]),
        "minimum_amplitude": amplitude_min, "maximum_amplitude": amplitude_max,
        "maximum_residual_log10": maximum_residual,
        "minimum_canonical_thickness": minimum_thickness,
        "mean_endpoint_wall_seconds": float(np.mean([
            arrays[f"wall_seconds_{suffix}"].mean() for suffix in SUFFIXES])),
        "edge_mean_squared_amplitude_difference": {
            f"{left}_{right}": float(np.mean(
                (arrays[f"amplitude_{right}"] - arrays[f"amplitude_{left}"]) ** 2
            )) for left, right in EDGES
        },
    }


def centered_samples(*, count: int, dimension: int, bound: float,
                     test_distance: float, seed: int) -> dict[str, np.ndarray]:
    """Plan symmetric physical endpoints for a centered JVP test."""
    exponent = math.ceil(math.log2(max(count, 1)))
    unit = qmc.Sobol(d=2 * dimension, scramble=True, seed=seed).random_base2(exponent)[:count]
    epsilon = np.finfo(np.float64).eps
    unit = np.clip(unit, epsilon, 1.0 - epsilon)
    latent_center = ndtri(unit[:, :dimension])
    innovation = ndtri(unit[:, dimension:])
    amplitude_center = bound * (2.0 * ndtr(latent_center) - 1.0)
    pdf_center = np.exp(-0.5 * latent_center**2) / math.sqrt(2.0 * math.pi)
    amplitude_direction = 2.0 * bound * pdf_center * innovation
    raw_direction = amplitude_direction.copy()
    norms = np.linalg.norm(raw_direction, axis=1)
    valid = np.isfinite(norms) & (norms > np.finfo(float).tiny)
    amplitude_direction = raw_direction / np.where(valid, norms, 1.)[:, None]
    amplitude_minus = amplitude_center - 0.5 * test_distance * amplitude_direction
    amplitude_plus = amplitude_center + 0.5 * test_distance * amplitude_direction
    inside_bounds = np.all(
        (amplitude_minus >= -bound) & (amplitude_minus <= bound)
        & (amplitude_plus >= -bound) & (amplitude_plus <= bound), axis=1,
    )
    result = {
        "latent_center": latent_center, "innovation": innovation,
        "amplitude_center": amplitude_center, "amplitude_direction": amplitude_direction,
        "amplitude_minus": amplitude_minus, "amplitude_plus": amplitude_plus,
        "inside_bounds": inside_bounds & valid,
    }
    distance = np.linalg.norm(amplitude_plus - amplitude_minus, axis=1)
    result.update(raw_amplitude_direction=raw_direction, endpoint_distance=distance,
        amplitude_direction=(amplitude_plus-amplitude_minus)/np.where(distance > 0, distance, 1.)[:, None])
    return result


def generate_centered_test(*, samples: dict[str, np.ndarray], target_count: int,
                           runner: SU2EndpointRunner, basis: np.ndarray, bound: float,
                           test_distance: float, output: Path,
                           baseline_holder: dict[str, np.ndarray],
                           baseline_consistency_rtol: float,
                           endpoint_workers: int) -> dict[str, np.ndarray]:
    """Solve the centered test in candidate order, retaining all quality evidence."""
    records = _empty_records()
    accepted_indices: list[int] = []
    baseline_estimates: list[np.ndarray] = []
    rejection_count = 0
    rejectable_messages = (
        "Self-intersecting canonical airfoil", "Invalid mesh cell area",
        "Mesh deformation did not converge", "Flow residual",
    )
    for candidate_index in range(samples["latent_center"].shape[0]):
        if len(accepted_indices) == target_count:
            break
        triple_dir = output / "raw" / "test" / f"triple_{candidate_index:05d}"
        amplitudes = {
            suffix: samples[f"amplitude_{suffix}"][candidate_index]
            for suffix in SUFFIXES
        }
        rejection_path = triple_dir / "rejection.json"
        if not bool(samples["inside_bounds"][candidate_index]):
            rejection_count += 1
            write_json(rejection_path, {
                "candidate_index": candidate_index,
                "reason": "Centered endpoint outside physical parameter bounds",
                **{f"amplitude_{suffix}": amplitudes[suffix].tolist()
                   for suffix in SUFFIXES},
            })
            print(f"[test] rejected candidate {candidate_index}: outside parameter bounds",
                  flush=True)
            continue
        try:
            if rejection_path.exists():
                previous = _read_json(rejection_path)
                if all(np.array_equal(np.asarray(previous.get(f"amplitude_{suffix}", [])),
                                      amplitudes[suffix]) for suffix in SUFFIXES):
                    raise RuntimeError(str(previous["reason"]))
            with ThreadPoolExecutor(max_workers=endpoint_workers) as executor:
                futures = {
                    suffix: executor.submit(runner.run, amplitudes[suffix], triple_dir / suffix)
                    for suffix in SUFFIXES
                }
                results = {suffix: futures[suffix].result() for suffix in SUFFIXES}
        except RuntimeError as error:
            if not any(message in str(error) for message in rejectable_messages):
                raise
            rejection_count += 1
            write_json(rejection_path, {
                "candidate_index": candidate_index, "reason": str(error),
                **{f"amplitude_{suffix}": amplitudes[suffix].tolist()
                   for suffix in SUFFIXES},
            })
            print(f"[test] rejected candidate {candidate_index}: {error}", flush=True)
            continue
        accepted_indices.append(candidate_index)
        for suffix in SUFFIXES:
            result = results[suffix]
            baseline_estimates.append(
                result.geometry - np.einsum("d,dcn->cn", amplitudes[suffix], basis)
            )
            for field, value in (
                ("geometry", result.geometry), ("pressure", result.pressure),
                ("lift", result.lift), ("drag", result.drag),
                ("moment", result.moment_z), ("maximum_thickness", result.maximum_thickness),
                ("residual", result.residual_log10), ("iterations", result.iterations),
                ("wall_seconds", result.wall_seconds),
            ):
                records[f"{field}_{suffix}"].append(value)
        print(f"[test] triple {len(accepted_indices)}/{target_count} "
              f"(candidate {candidate_index})", flush=True)
    if len(accepted_indices) != target_count:
        raise RuntimeError(f"Only accepted {len(accepted_indices)}/{target_count} "
                           "centered test triples; increase candidate pool")
    arrays = {key: np.asarray(value) for key, value in records.items()}
    selected = np.asarray(accepted_indices, dtype=np.int64)
    arrays.update({key: value[selected] for key, value in samples.items()
                   if key != "inside_bounds"})
    estimated_baseline = np.mean(np.stack(baseline_estimates), axis=0)
    if "value" in baseline_holder:
        relative = np.linalg.norm(estimated_baseline - baseline_holder["value"]) / max(
            np.linalg.norm(baseline_holder["value"]), np.finfo(float).tiny
        )
        if relative > baseline_consistency_rtol:
            raise RuntimeError("Inconsistent fitted baseline geometry for centered test")
        baseline_holder["maximum_relative_difference"] = np.asarray(max(
            float(baseline_holder.get("maximum_relative_difference", 0.0)), relative
        ))
    else:
        baseline_holder["value"] = estimated_baseline
    distance = np.asarray(arrays["endpoint_distance"], dtype=np.float64)
    if not np.allclose(distance, test_distance, rtol=1e-10, atol=1e-14):
        raise ValueError("Normalized endpoint distance differs from requested distance")
    for name in ("pressure", "lift", "drag"):
        delta = np.asarray(arrays[f"{name}_plus"], dtype=np.float64) - np.asarray(arrays[f"{name}_minus"], dtype=np.float64)
        divisor = distance.reshape((-1,) + (1,)*(delta.ndim-1))
        arrays[f"{name}_derivative_center"] = delta / divisor
    arrays.update(direction_center=np.einsum("id,dcp->icp", arrays["amplitude_direction"], basis),
        baseline_geometry=baseline_holder["value"], uniform_bound_chords=np.asarray(bound),
        candidate_indices=selected, rejection_count=np.asarray(rejection_count),
        sampling_kind=np.asarray("normalized_centered_probit_tangent"),
        test_distance=np.asarray(test_distance), parameter_norm=np.asarray("euclidean_design_coefficients"),
        evaluation_points=np.asarray("centers"))
    np.savez_compressed(output / "test.npz", **arrays)
    return arrays


def independent_fno_samples(*, count: int, dimension: int, bound: float,
                            seed: int) -> np.ndarray:
    """Freeze one independent, scrambled Sobol point pool in the physical box."""
    exponent = math.ceil(math.log2(max(count, 1)))
    uniform = qmc.Sobol(d=dimension, scramble=True, seed=seed).random_base2(exponent)[:count]
    epsilon = np.finfo(np.float64).eps
    return bound * (2.0 * np.clip(uniform, epsilon, 1.0 - epsilon) - 1.0)


def generate_independent_fno(*, samples: np.ndarray, target: int, runner: SU2EndpointRunner,
                             output: Path, protocol_hash: str, seed: int, bound: float,
                             update: Callable[..., None], split: str = "fno_train") -> dict[str, Any]:
    """Quality-filter fixed point candidates, reusing immutable endpoint caches."""
    path = raw_path(output, f"{split}.npz")
    metadata_path = raw_path(output, f"{split}.metadata.json")
    if metadata_path.exists():
        metadata = _read_json(metadata_path)
        if (metadata["protocol_sha256"] != protocol_hash or metadata["points"] != target
                or not path.is_file() or metadata["sha256"] != _sha256(path)):
            raise ValueError("Completed independent FNO archive failed resume validation")
        return metadata
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite an independent FNO archive without metadata: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    endpoint_root = raw_path(output, Path("raw") / split)
    records = {name: [] for name in ("geometry", "pressure", "amplitude", "lift", "drag",
                                     "residual_log10", "candidate_indices")}
    rejectable = ("Self-intersecting canonical airfoil", "Invalid mesh cell area",
                  "Mesh deformation did not converge", "Flow residual")
    rejected = 0
    for index, amplitude in enumerate(samples):
        if len(records["candidate_indices"]) == target:
            break
        directory = endpoint_root / f"point_{index:05d}"
        rejection_path = directory / "rejection.json"
        try:
            if rejection_path.exists():
                previous = _read_json(rejection_path)
                if np.array_equal(np.asarray(previous.get("amplitude", [])), amplitude):
                    raise RuntimeError(previous["reason"])
            result = runner.run(amplitude, directory)
        except RuntimeError as error:
            if not any(reason in str(error) for reason in rejectable):
                raise
            rejected += 1
            write_json(rejection_path, {"candidate_index": index,
                                       "amplitude": amplitude.tolist(), "reason": str(error)})
            continue
        if (result.geometry.shape != (3, 256) or result.pressure.shape != (2, 256)
                or not np.isfinite(result.geometry).all() or not np.isfinite(result.pressure).all()
                or not np.isfinite([result.lift, result.drag, result.residual_log10]).all()
                or result.residual_log10 > runner.residual_limit
                or np.min(result.geometry[0] - result.geometry[1]) <= 0):
            raise ValueError("Independent FNO endpoint failed finite/shape/flow quality checks")
        for key, value in (("geometry", result.geometry), ("pressure", result.pressure),
                           ("amplitude", amplitude), ("lift", result.lift), ("drag", result.drag),
                           ("residual_log10", result.residual_log10), ("candidate_indices", index)):
            records[key].append(value)
        accepted = len(records["candidate_indices"])
        if accepted % 32 == 0 or accepted == target:
            update("fno_generate", "running", completed_fno_points=accepted,
                   rejected_fno_candidates=rejected, last_fno_candidate=index)
    accepted = len(records["candidate_indices"])
    if accepted != target:
        raise RuntimeError(f"Independent FNO fixed candidate pool exhausted: accepted {accepted}/{target}")
    arrays = {key: np.asarray(value) for key, value in records.items()}
    arrays.update(sampling_kind=np.asarray("independent_scrambled_sobol"),
                  endpoint_role=np.asarray("independent_fno"), uniform_bound_chords=np.asarray(bound),
                  seed=np.asarray(seed, dtype=np.int64), rejection_count=np.asarray(rejected, dtype=np.int64))
    temporary = path.with_suffix(".npz.partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    replace_with_retry(temporary, path)
    # The sealed manifest uses the logical split name across both layouts.
    metadata = {"file": f"{split}.npz", "sha256": _sha256(path), "protocol_sha256": protocol_hash,
                "points": target, "successful_endpoint_labels": target,
                "attempted_candidates": int(arrays["candidate_indices"][-1]) + 1,
                "rejected_candidates": rejected, "candidate_pool": len(samples), "seed": seed,
                "sampling_kind": "independent_scrambled_sobol",
                "maximum_residual_log10": float(arrays["residual_log10"].max())}
    write_json(metadata_path, metadata)
    return metadata


# Held-out split construction and training-data provenance.
HELDOUT_VERSION = 2


def heldout_enabled(config):
    return config.get("heldout_protocol", {}).get("version") == HELDOUT_VERSION


def parameter_rows(path):
    with np.load(path, allow_pickle=False) as data:
        if "amplitude" in data:
            return np.asarray(data["amplitude"], dtype=np.float64)
        return np.concatenate([data[f"amplitude_{s}"] for s in ("center", "minus", "plus")])


def validate_disjoint(paths):
    seen = set()
    for path in paths:
        rows = parameter_rows(path)
        keys = {row.tobytes() for row in np.ascontiguousarray(rows)}
        if len(keys) != len(rows) or seen.intersection(keys):
            raise ValueError(f"Repeated design within or across splits: {path}")
        seen.update(keys)


def prepare_heldout(config: dict[str, Any], output: Path, *, runner: SU2EndpointRunner,
                    basis: np.ndarray, bound: float, config_path: Path,
                    source_hashes: dict[str, str],
                    baseline_holder: dict[str, np.ndarray]) -> dict[str, Any]:
    """Generate both held-out splits from independent, pinned candidate plans."""
    if not heldout_enabled(config):
        raise ValueError("Use the v2 independent-validation and normalized-test configuration")
    spec = config["heldout_protocol"]
    count = int(config["data"]["local_pair_triples"]["validation"])
    points = int(spec["fno_validation_points"])
    tests = int(config["data"]["centered_triples"]["test"])
    distance = float(spec["test_distance"])
    if min(count, points, tests) <= 0 or not math.isfinite(distance) or distance <= 0:
        raise ValueError("Positive held-out counts and test distance required")
    time = float(config["training_neighbors_without_base"]["time"])
    rho, beta = math.exp(-time), math.sqrt(-math.expm1(-2*time))
    seeds = spec["seeds"]
    if len(set(seeds.values())) != len(seeds):
        raise ValueError("Held-out random streams must be distinct")
    val_samples = _three_neighbor_samples(count=2*count, dimension=runner.dimension,
        bound=bound, rho=rho, beta=beta, seed=seeds["diol"],
        secondary_seed=seeds["diol_second"], third_seed=seeds["diol_third"])
    fno_samples = independent_fno_samples(count=2*points, dimension=runner.dimension,
        bound=bound, seed=seeds["fno"])
    test_samples = centered_samples(count=4*tests, dimension=runner.dimension,
        bound=bound, test_distance=distance, seed=seeds["test"])
    plan = {"schema_version": HELDOUT_VERSION, "config_sha256": _sha256(config_path),
        "source_hashes": source_hashes, "validation_triples": count,
        "fno_validation_points": points, "test_triples": tests,
        "validation_time": time, "test_distance": distance,
        "direction_norm": "euclidean_design_coefficients", "seeds": seeds,
        "candidate_hashes": {"validation": plan_digest(val_samples),
            "fno_validation": plan_digest({"amplitude": fno_samples}),
            "test": plan_digest(test_samples)}}
    plan_path = output / "heldout_plan.json"
    if plan_path.exists() and _read_json(plan_path) != plan:
        raise ValueError("Held-out protocol changed; use a new experiment directory")
    write_json(plan_path, plan)
    digest = _sha256(plan_path)
    result = {}
    local = config["local_pair_triple_transport"]
    for split, n in (("validation", count), ("test", tests)):
        path, meta_path = output/f"{split}.npz", output/f"{split}.metadata.json"
        if meta_path.exists():
            meta = _read_json(meta_path)
            if meta["heldout_plan_sha256"] != digest or meta["triples"] != n or _sha256(path) != meta["sha256"]:
                raise ValueError("Completed held-out archive changed")
            with np.load(path, allow_pickle=False) as archive:
                baseline_holder.setdefault("value", archive["baseline_geometry"])
        else:
            if split == "validation":
                arrays = _generate_split(split=split, target_count=n, samples=val_samples,
                    runner=runner, basis=basis, bound=bound, rho=rho, beta=beta,
                    output_dir=output, baseline_holder=baseline_holder,
                    baseline_consistency_rtol=float(local["baseline_consistency_relative_tolerance"]),
                    endpoint_workers=int(local["parallel_endpoint_workers"]))
            else:
                arrays = generate_centered_test(samples=test_samples, target_count=n,
                    runner=runner, basis=basis, bound=bound, test_distance=distance,
                    output=output, baseline_holder=baseline_holder,
                    baseline_consistency_rtol=float(local["baseline_consistency_relative_tolerance"]),
                    endpoint_workers=int(local["parallel_endpoint_workers"]))
            meta = {**summarize_shard(arrays, count=n, bound=bound,
                residual_limit=runner.residual_limit), "file": path.name,
                "sha256": _sha256(path), "heldout_plan_sha256": digest,
                "role": "held_out_not_training", "sampling_kind": str(arrays["sampling_kind"])}
            if split == "test":
                meta.update(generated_labels=3*n, evaluated_outputs=n, jvp_count=n,
                    test_distance=distance, evaluation_points="centers")
            write_json(meta_path, meta)
        result[split] = meta
    result["fno_validation"] = generate_independent_fno(samples=fno_samples,
        target=points, runner=runner, output=output, protocol_hash=digest,
        seed=seeds["fno"], bound=bound, update=lambda *a, **k: None, split="fno_validation")
    validate_disjoint([raw_path(output, f"{s}.npz") for s in result])
    return result


def training_records(root, manifest, *, allow_external=True):
    """Locate raw SU2 records and authenticate their original generation documents."""

    root = Path(root)
    source = manifest.get("training_source")
    if source is None:
        return root, root, manifest

    # Consolidated runs keep the signed originals locally. Their recorded
    # source path is historical and need not exist on this machine.
    documents = root / "pipeline/training_source"
    if not documents.exists():
        if not allow_external:
            raise ValueError("Reuse the original training source, not a previously reused cohort")
        root = Path(source["root"]).resolve(strict=True)
        documents = root / "pipeline/training_source"
        if not documents.exists():
            documents = root
    for filename, key in (("manifest.json", "manifest_sha256"),
                          ("protocol.json", "protocol_sha256"),
                          ("config.input.json", "config_sha256")):
        if _sha256(documents / filename) != source[key]:
            raise ValueError(f"Original training provenance changed: {filename}")
    original = _read_json(documents / "manifest.json")
    for name in ("train", "fno_train"):
        expected = source[f"{name}_sha256"]
        if any(m["splits"][name]["sha256"] != expected for m in (original, manifest)):
            raise ValueError("Reused training archive differs from its original provenance")
    return root, documents, original


def authenticate_training_source(source, output, config, source_hashes):
    """Reject incompatible or altered sources before spending held-out solves."""
    source = Path(source).resolve(strict=True)
    if source == output.resolve():
        raise ValueError("Training reuse requires a distinct output directory")
    source, documents, old = training_records(
        source, _read_json(source/"manifest.json"), allow_external=False)
    if "training_source" in old:
        raise ValueError("Reuse the original training source, not a previously reused cohort")
    old_config = _read_json(documents/"config.input.json")
    old_protocol = _read_json(documents/"protocol.json")
    if _sha256(documents/"protocol.json") != old["protocol_sha256"]:
        raise ValueError("Source training protocol hash changed")
    if _sha256(documents/"config.input.json") != old_protocol["config_sha256"]:
        raise ValueError("Source training configuration hash changed")
    for key in ("shape", "training_neighbors_without_base"):
        if old_config[key] != config[key]:
            raise ValueError(f"Reused training {key} differs")
    if old_protocol.get("source_hashes") != source_hashes:
        raise ValueError("Reused training solver/mesh assets differ")
    for key in ("solver", "mach", "angle_of_attack_deg", "freestream_pressure_pa",
                "freestream_temperature_k", "maximum_inner_iterations", "dataset_only_overrides"):
        if old_config["su2"].get(key) != config["su2"].get(key):
            raise ValueError(f"Reused training physical configuration differs: {key}")
    n = int(config["data"]["local_pair_triples"]["train"])
    if old["training_triples"] != n or old["fno_points"] != config["training_neighbors_without_base"]["fno_points"]:
        raise ValueError("Reused training sample counts differ")
    _check_neighbor_source(source/"train.npz")
    _check_independent_pool(raw_path(source, "fno_train.npz"))
    for name in ("train", "fno_train"):
        if _sha256(raw_path(source, f"{name}.npz")) != old["splits"][name]["sha256"]:
            raise ValueError("Source training data hash changed")
    return source, documents, old, old_protocol


def reuse_training(source, output, config, heldout, source_hashes):
    """Copy authenticated training labels without changing their provenance."""
    source, documents, old, old_protocol = authenticate_training_source(source, output, config, source_hashes)
    n = int(config["data"]["local_pair_triples"]["train"])
    for name in ("train", "fno_train"):
        expected = old["splits"][name]["sha256"]
        original = raw_path(source, f"{name}.npz")
        if _sha256(original) != expected:
            raise ValueError("Source training data hash changed")
        destination = raw_path(output, f"{name}.npz")
        if destination.exists():
            if _sha256(destination) != expected:
                raise ValueError("Reused training destination changed")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".npz.partial")
            shutil.copyfile(original, temporary)
            if _sha256(temporary) != expected:
                raise ValueError("Training copy failed hash verification")
            replace_with_retry(temporary, destination)
    validate_disjoint([raw_path(output, f"{s}.npz") for s in ("train", "fno_train", *heldout)])
    protocol = {**old_protocol, "schema_version": HELDOUT_VERSION, "config_sha256": _sha256(output/"config.input.json"),
        "fresh_training_solves": False, "source_hashes": source_hashes,
        "training_source": {"root": str(source), "manifest_sha256": _sha256(documents/"manifest.json"),
            "protocol_sha256": old["protocol_sha256"], "config_sha256": old_protocol["config_sha256"],
            "train_sha256": old["splits"]["train"]["sha256"],
            "fno_train_sha256": old["splits"]["fno_train"]["sha256"]}, "heldout": heldout}
    path = output/"protocol.json"
    if path.exists() and _read_json(path) != protocol:
        raise ValueError("Training reuse provenance changed")
    write_json(path, protocol)
    manifest = {**old, "schema_version": HELDOUT_VERSION, "name": config["name"],
        "training_layout": "three_neighbors_without_base", "training_triples": n,
        "fno_points": old["fno_points"], "training_successful_endpoint_labels": 3*n+old["fno_points"],
        "protocol_sha256": _sha256(path), "training_source": protocol["training_source"],
        "splits": {"train": old["splits"]["train"], "fno_train": old["splits"]["fno_train"], **heldout}}
    manifest["source_training_metadata"] = {"root": str(source), **{
        key: manifest.pop(key) for key in ("shards", "generation_wall_seconds_including_downtime",
            "maximum_baseline_relative_difference_across_shards") if key in manifest}}
    manifest["fresh_training_solves"] = False
    write_json(output/"manifest.json", manifest)
    return manifest


# Budget-matched subsets.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPOSITORY_ROOT / "data" / "NACA" / "data"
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
POOL_ROW_FIELDS = {
    "geometry", "pressure", "lift", "drag", "amplitude", "residual_log10", "candidate_indices",
}
POOL_SINGLETON_FIELDS = {
    "sampling_kind", "endpoint_role", "uniform_bound_chords", "seed", "rejection_count",
}
POOL_REQUIRED = POOL_ROW_FIELDS | POOL_SINGLETON_FIELDS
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


def prepare(*, source_triples: Path, fno_pool: Path, validation_npz: Path,
            test_npz: Path, config: Path, output_root: Path, fno_validation_npz: Path,
            scales: tuple[int, ...] = SCALES,
            triples_per_scale: int = TRIPLES_PER_SCALE) -> dict[str, Any]:
    """Publish matched label budgets from M3 neighbors and independent FNO points."""

    # Resolve old logical names when reading an existing canonical experiment.
    fno_pool = saved_path(fno_pool.resolve())
    fno_validation_npz = saved_path(fno_validation_npz.resolve())
    inputs = (source_triples, fno_pool, validation_npz, test_npz, config)
    inputs = tuple(path.resolve(strict=True) for path in inputs)
    source_triples, fno_pool, validation_npz, test_npz, config = inputs
    fno_validation_npz = fno_validation_npz.resolve(strict=True)
    inputs += (fno_validation_npz,)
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
    for destination in (target, fno_target):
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
    source_config = json.loads(config.read_text(encoding="utf-8"))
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
