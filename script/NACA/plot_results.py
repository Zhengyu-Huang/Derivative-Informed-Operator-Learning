"""Plot the NACA samples, test errors, and verified airfoil designs.

The figures show FNO and DIOL-FNO with the exact transport derivative.
The test and optimization tables also include the chord variant when available.
Use --optimization-data to find the lowest feasible drag among training designs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import json
import math
from pathlib import Path
import tempfile
from typing import Any

# Keep Matplotlib's font cache in a writable location on managed compute
# nodes.  Honor MPLCONFIGDIR when a caller has configured one explicitly.
_mpl_cache = Path(tempfile.gettempdir()) / "dino-naca-matplotlib"
_mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache))

import matplotlib

# A file-producing script must also work on a headless compute node.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np

from .data_utility import RUN_ROOT, SU2EndpointRunner, _read_json, _sha256
from .evaluate_ensembles import CHORD_POINT, LINEARIZATION_POINTS, resolve_model_roots
from .plot_sources import (
    DIOL_ARM, DISPLAY_ARMS, METHODS as METHODS, SCALES, SEEDS, SOURCE_LABEL,
    TEST_ERROR_METRICS as TEST_ERROR_METRICS, VISUALIZATION_SEED,
    _optimization_cases, _optimization_metrics_rows, _optimization_reference_case,
    _optimization_training_minimum, _optimization_training_pool, _read_ascii_vtk_pressure,
    _report_methods, _test_error_rows, _test_error_summary as _test_error_summary,
    _visualization_samples, load_report as load_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVALUATION = RUN_ROOT / "ensemble_metrics.json"
DEFAULT_OPTIMIZATION_ROOT = RUN_ROOT / "optimization_risk_8starts_3sigma"
DEFAULT_SELECTION_ROOT = RUN_ROOT / "selection_all_candidates_su2"
DEFAULT_REFERENCE_ROOT = RUN_ROOT / "reference_su2_8starts"
DEFAULT_OUTPUT = RUN_ROOT / "figures"
DEFAULT_TEST = RUN_ROOT / "test.npz"
DEFAULT_SU2_CONFIG = RUN_ROOT / "config.input.json"
DEFAULT_TRAINING_ROOT, DEFAULT_BASELINE_TRAINING_ROOT, DEFAULT_DT_TRAINING_ROOT = resolve_model_roots(
    RUN_ROOT, linearization_point=CHORD_POINT)
STYLE = {
    "output": {"label": "FNO", "color": "#d62728"},
    DIOL_ARM: {"label": "DIOL-FNO", "color": "#1f77b4"},
}
OPTIMIZATION_METRICS_COLUMNS = (
    "scale", "training", "selected_start_index", "verification_status",
    "predicted_cd", "predicted_cd_sample_std",
    "predicted_cl", "predicted_cl_sample_std",
    "predicted_cmz", "predicted_cmz_sample_std",
    "su2_cd", "su2_cl", "su2_cmz", "su2_maximum_thickness",
    "su2_quality_pass", "su2_feasible", "su2_strict_feasible",
)

TEST_ERROR_COLUMNS = (
    "scale", "training", "labels", "metric", "test_sha256",
    *(f"seed{seed}_error_fraction" for seed in SEEDS),
    *(f"seed{seed}_checkpoint_sha256" for seed in SEEDS),
    "mean_fraction", "sample_variance_fraction_squared", "sample_std_fraction",
    "mean_percent", "sample_variance_percentage_points_squared", "sample_std_percentage_points",
)


def _plot_test_error(rows: list[dict[str, Any]], output: Path) -> None:
    """Log-log panels for Cp L1/CD and JVP L1, with member-error SD bars."""
    font_size = 12
    indexed = {(int(row["scale"]), row["training"], row["metric"]): row for row in rows}
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    try:
        for arm in DISPLAY_ARMS:
            model_label, color = STYLE[arm]["label"], STYLE[arm]["color"]
            for name, metric_label, linestyle in (("cp_l1", "$C_p$", "-"),
                                                   ("cd", "$C_d$", "--"),
                                                   ("jvp_l1", None, "-")):
                axis = axes[1] if name == "jvp_l1" else axes[0]
                selected = [indexed[(scale, arm, name)] for scale in SCALES]
                if any(row["mean_percent"] - row["sample_std_percentage_points"] <= 0
                       for row in selected):
                    raise ValueError(
                        f"Mean minus sample SD is nonpositive for {name} {arm}; "
                        "its full error bar cannot be shown on a log axis"
                    )
                axis.errorbar(
                    [row["labels"] for row in selected],
                    [row["mean_percent"] for row in selected],
                    yerr=[row["sample_std_percentage_points"] for row in selected],
                    label=(model_label if metric_label is None
                           else f"{model_label} ({metric_label})"),
                    color=color, linestyle=linestyle,
                    marker="o", linewidth=1.5,
                    markerfacecolor="none" if arm == DIOL_ARM else color,
                    markeredgecolor=color,
                    markersize=4.5, capsize=3, elinewidth=1.0,
                )
        for axis, title, ylabel in zip(
            axes,
            ("Pressure and drag errors", "Jacobian–vector product error"),
            ("Relative error (%)", "Relative $L_1$ error (%)"),
        ):
            axis.set_title(title, fontsize=font_size)
            axis.set_xlabel("Training data size ($NM$)", fontsize=font_size)
            axis.set_ylabel(ylabel, fontsize=font_size)
            axis.set_xscale("log", base=2)
            axis.set_yscale("log")
            # Reserve space inside each log axis so the legend cannot
            # cover the highest error bar or its line segment.
            bottom, top = axis.get_ylim()
            headroom = 0.33 if axis is axes[0] else 0.19
            axis.set_ylim(bottom, top * (top / bottom) ** headroom)
            axis.yaxis.set_minor_locator(LogLocator(base=10, subs=(1.2, 1.4, 1.6, 1.8, 2, 3, 4, 5, 6, 7, 8, 9)))
            axis.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
            axis.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
            axis.set_xticks([3072 * scale for scale in SCALES],
                            [f"{3072 * scale:,}" for scale in SCALES])
            axis.tick_params(axis="both", which="both", labelsize=font_size)
            axis.grid(alpha=0.25)
        axes[0].legend(frameon=True, ncol=2,
                       loc="upper right", fontsize=font_size)
        axes[1].legend(frameon=True, ncol=2,
                       loc="upper right", fontsize=font_size)
        figure.savefig(output, dpi=250, facecolor="white", bbox_inches="tight")
    finally:
        plt.close(figure)


def test_error(
    evaluation_path: Path = DEFAULT_EVALUATION,
    training_root: Path = DEFAULT_TRAINING_ROOT,
    test_path: Path = DEFAULT_TEST,
    output_dir: Path = DEFAULT_OUTPUT,
    *, baseline_training_root: Path | None = None,
    linearization_point: str = CHORD_POINT,
    dt_training_root: Path | None = None,
) -> dict[str, Path]:
    """Export member-error mean, ddof=1 variance/SD, and a two-panel figure."""
    if Path(training_root) == DEFAULT_TRAINING_ROOT:
        baseline_training_root = baseline_training_root or DEFAULT_BASELINE_TRAINING_ROOT
        dt_training_root = dt_training_root or DEFAULT_DT_TRAINING_ROOT
    rows = _test_error_rows(Path(evaluation_path), Path(training_root), Path(test_path),
                            baseline_training_root=baseline_training_root, linearization_point=linearization_point,
                            dt_training_root=dt_training_root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {"test_error_plot": output / "NACA_test_error_mean_std.png",
             "test_error_statistics": output / "NACA_test_error_statistics.csv"}
    _plot_test_error(rows, paths["test_error_plot"])
    _write_csv(paths["test_error_statistics"], TEST_ERROR_COLUMNS, rows)
    return paths


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    """Use a fixed column order so downstream tables do not depend on dict order."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _volume_runner(config_path: Path) -> SU2EndpointRunner:
    """Request the surface and volume fields from the same SU2 solve."""
    config = _read_json(config_path)
    config["su2"].setdefault("dataset_only_overrides", {})["OUTPUT_FILES"] = (
        "(SURFACE_CSV, PARAVIEW_ASCII)"
    )
    config["su2"]["cleanup_successful_endpoint_meshes"] = False
    return SU2EndpointRunner(config, PROJECT_ROOT)


def _load_volume(case, volume):
    case["volume_path"] = volume
    case["volume_sha256"] = _sha256(volume)
    case["flow_points"], case["flow_triangles"], case["flow_pressure"] = _read_ascii_vtk_pressure(volume)


X_LIMITS, Y_LIMITS = (-0.2, 1.2), (-0.35, 0.35)


def _pressure_limits(cases):
    """Compute one color scale from the visible regions of both flows."""
    visible_pressure = []
    for case in cases:
        xy = case["flow_points"]
        visible = ((xy[:, 0] >= X_LIMITS[0]) & (xy[:, 0] <= X_LIMITS[1])
                   & (xy[:, 1] >= Y_LIMITS[0]) & (xy[:, 1] <= Y_LIMITS[1]))
        if not np.any(visible):
            raise ValueError(f"SU2 pressure field misses the airfoil viewport: {case['label']}")
        visible_pressure.append(case["flow_pressure"][visible])
    minimum = min(float(np.min(values)) for values in visible_pressure)
    maximum = max(float(np.max(values)) for values in visible_pressure)
    if minimum == maximum:
        maximum = minimum + np.finfo(float).eps
    return minimum, maximum


def _plot_airfoils(panels, outputs, *, baseline=None):
    """Plot geometry and surface Cp above two SU2 pressure fields."""
    minimum, maximum = _pressure_limits(case for case, _, _ in panels if case is not None)
    figure, axes = plt.subplots(2, 2, figsize=(12.8, 7.4), constrained_layout=True)
    try:
        shape, surface = axes[0]
        if baseline is not None:
            shape.plot(baseline[2], baseline[0], linestyle="--", color="0.6", linewidth=1.7, label="NACA0012")
            shape.plot(baseline[2], baseline[1], linestyle="--", color="0.6", linewidth=1.7)
        for index, (case, label, color) in enumerate(panels):
            axis = axes[1, index]
            title = f"({chr(99 + index)}) Pressure: {label}"
            if case is None:
                axis.set_title(title)
                axis.text(.5, .5, "No feasible candidate", ha="center", va="center", transform=axis.transAxes)
                axis.set_axis_off()
                continue
            geometry, cp = case["geometry"], case["cp"]
            x = geometry[2]
            shape.plot(x, geometry[0], color=color, linewidth=1.7, label=label)
            shape.plot(x, geometry[1], color=color, linewidth=1.7)
            surface.plot(x, cp[0], color=color, linewidth=1.5, label=label)
            surface.plot(x, cp[1], color=color, linewidth=1.5, linestyle="--")
            xy = case["flow_points"]
            grid = mtri.Triangulation(xy[:, 0], xy[:, 1], case["flow_triangles"])
            pressure_artist = axis.tripcolor(
                grid, case["flow_pressure"], shading="gouraud", cmap="viridis",
                vmin=minimum, vmax=maximum, rasterized=True,
            )
            axis.fill_between(x, geometry[1], geometry[0], color="white", zorder=3)
            axis.plot(x, geometry[0], color="black", linewidth=0.8, zorder=4)
            axis.plot(x, geometry[1], color="black", linewidth=0.8, zorder=4)
            axis.set(title=title, xlabel=None, ylabel=None,
                     xlim=X_LIMITS, ylim=Y_LIMITS)
            axis.set_aspect("equal", adjustable="box")

        title = "(a) Two airfoils" if baseline is None else "(a) Optimized airfoils"
        shape.set(title=title, xlim=(-0.05, 1.05), ylim=(-0.25, 0.25))
        shape.set_aspect("equal", adjustable="box")
        shape.legend(frameon=True, loc="upper right", fontsize=18 if baseline is None else 15, ncol=2)
        surface.set(title="(b) Surface $C_p$", ylabel="$C_p$")
        surface.set_box_aspect(0.5)
        surface.invert_yaxis()
        if baseline is None:
            surface.legend(title="Solid: upper;   dashed: lower", frameon=True,
                           loc="lower right", fontsize=18, title_fontsize=18, ncol=2)
        else:
            surface.legend(title="Upper (solid), lower (dashed)", frameon=True,
                           loc="lower center", bbox_to_anchor=(0.44, 0),
                           fontsize=15, title_fontsize=15, ncol=2)
        figure.colorbar(pressure_artist, ax=list(axes[1]), fraction=0.035, pad=0.02)
        for axis in figure.axes:
            axis.tick_params(axis="both", which="both", labelsize=15)
        figure.canvas.draw()
        for text in figure.findobj(match=Text):
            text.set_fontsize(15)
        figure.savefig(outputs["png"], dpi=250)
        figure.savefig(outputs["svg"])
    finally:
        plt.close(figure)
    return minimum, maximum


def _visualization_case(
    runner: SU2EndpointRunner, sample: dict[str, Any], case_root: Path,
    provenance: dict[str, Any],
) -> tuple[Path, float, float]:
    """Reuse a matching volume solve or preserve failed attempts and solve anew."""
    expected = {**provenance, "label": sample["label"],
                "row_index": sample["row_index"],
                "candidate_index": sample["candidate_index"],
                "amplitudes": sample["amplitudes"].tolist()}
    for attempt in range(8):
        directory = case_root / sample["label"] / f"attempt_{attempt:03d}"
        evidence = directory / "visualization_input.json"
        volume = directory / "flow.vtk"
        if directory.exists():
            if not (evidence.is_file() and volume.is_file()
                    and (directory / "summary.json").is_file()
                    and _read_json(evidence) == expected
                    and _read_json(directory / "summary.json").get("success") is True):
                continue  # Keep every incomplete or differently sourced attempt.
            try:
                _read_ascii_vtk_pressure(volume)
            except ValueError:
                continue  # Preserve a truncated volume file; use a new attempt.
        else:
            directory.mkdir(parents=True)
            evidence.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
        result = runner.run(sample["amplitudes"], directory)
        if not volume.is_file():
            raise RuntimeError(f"SU2 did not write the requested volume pressure: {volume}")
        geometry_difference = float(np.max(np.abs(result.geometry - sample["geometry"])))
        cp_difference = float(
            np.sum(np.abs(result.pressure - sample["cp"]))
            / max(np.sum(np.abs(sample["cp"])), np.finfo(float).eps)
        )
        if geometry_difference > 1.0e-6 or cp_difference > 1.0e-3:
            raise ValueError(
                f"Visualization SU2 rerun differs from saved test C_p/geometry "
                f"for {sample['label']}: geometry={geometry_difference:.3g}, "
                f"relative Cp={cp_difference:.3g}; raw attempt retained at {directory}"
            )
        return volume, geometry_difference, cp_difference
    raise RuntimeError(f"No unused visualization attempt remains in {case_root / sample['label']}")


def visualization_sample(
    test_path: Path = DEFAULT_TEST, config_path: Path = DEFAULT_SU2_CONFIG,
    output_dir: Path = DEFAULT_OUTPUT,
) -> dict[str, Path]:
    """Render a 2x2 figure from two held-out centers and real SU2 flows."""
    test_path, config_path, output_dir = map(Path, (test_path, config_path, output_dir))
    test_hash = _sha256(test_path)
    samples = _visualization_samples(test_path)
    runner = _volume_runner(config_path)
    provenance = {
        "test_sha256": test_hash,
        "source_config_sha256": _sha256(config_path),
        "template_sha256": _sha256(runner.template_path),
        "mesh_sha256": _sha256(runner.mesh_path),
        "su2_def_sha256": _sha256(runner.su2_def),
        "su2_cfd_sha256": _sha256(runner.su2_cfd),
        "seed": VISUALIZATION_SEED,
        "volume_output": "PARAVIEW_ASCII Pressure",
    }
    case_root = test_path.parent / "visualization_sample" / f"seed{VISUALIZATION_SEED}_test{test_hash[:12]}"
    for sample in samples:
        volume, geometry_difference, cp_difference = _visualization_case(
            runner, sample, case_root, provenance,
        )
        _load_volume(sample, volume)
        sample["geometry_max_abs_difference"] = geometry_difference
        sample["cp_relative_l1_difference"] = cp_difference

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "NACA_visualization_sample"
    outputs = {"png": stem.with_suffix(".png"),
               "svg": stem.with_suffix(".svg"),
               "metadata": stem.with_suffix(".json")}
    panels = [(sample, sample["label"], f"C{order}") for order, sample in enumerate(samples)]
    minimum, maximum = _plot_airfoils(panels, outputs)
    metadata = {
        "schema_version": 1, "test_sha256": test_hash,
        "seed": VISUALIZATION_SEED, "layout": "2x2",
        "pressure_field": None,
        "pressure_color_limits": [minimum, maximum],
        "samples": [
            {key: (str(sample[key]) if key == "volume_path" else sample[key])
             for key in ("label", "row_index", "candidate_index", "volume_path",
                         "volume_sha256", "geometry_max_abs_difference",
                         "cp_relative_l1_difference")}
            for sample in samples
        ],
    }
    outputs["metadata"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return outputs


def _optimization_replay_difference(
    case: dict[str, Any], geometry: np.ndarray, cp: np.ndarray,
    coefficients: dict[str, float],
) -> dict[str, float]:
    """Check that a volume-pressure replay still depicts the saved design."""
    if geometry.shape != case["geometry"].shape or cp.shape != case["cp"].shape:
        raise ValueError(f"{case['label']} volume replay has a different surface shape")
    geometry_difference = float(np.max(np.abs(geometry - case["geometry"])))
    cp_difference = float(
        np.sum(np.abs(cp - case["cp"]))
        / max(np.sum(np.abs(case["cp"])), np.finfo(float).eps)
    )
    if (not math.isfinite(geometry_difference) or not math.isfinite(cp_difference)
            or geometry_difference > 1e-6 or cp_difference > 1e-3):
        raise ValueError(
            f"{case['label']} volume replay differs from saved geometry/Cp: "
            f"geometry={geometry_difference:.3g}, Cp={cp_difference:.3g}"
        )
    differences = {}
    for name in ("drag", "lift", "moment_z"):
        measured = float(coefficients[name])
        expected = float(case["su2"][name])
        differences[name] = abs(measured - expected)
        if not math.isfinite(measured) or not math.isclose(
            measured, expected, rel_tol=1e-3, abs_tol=1e-6
        ):
            raise ValueError(f"{case['label']} volume replay differs from verified SU2 {name}")
    return {"geometry_max_abs": geometry_difference,
            "cp_relative_l1": cp_difference,
            **{f"{key}_abs": value for key, value in differences.items()}}


def _optimization_volume_case(
    runner: SU2EndpointRunner, case: dict[str, Any], cache_root: Path,
    provenance: dict[str, Any],
) -> tuple[Path, dict[str, float]]:
    """Run only a selected design, reusing a fully checked separate volume cache."""
    expected = {
        **provenance, "label": case["label"],
        "physical_design_variables": case["amplitudes"].tolist(),
        "source_record_sha256": case["source_record_sha256"],
        "source_summary_sha256": case["source_summary_sha256"],
        "source_endpoint_sha256": case["source_endpoint_sha256"],
    }
    for attempt in range(8):
        directory = cache_root / case["label"] / f"attempt_{attempt:03d}"
        evidence = directory / "visualization_input.json"
        volume = directory / "flow.vtk"
        if directory.exists():
            if not (evidence.is_file() and volume.is_file()
                    and (directory / "endpoint.npz").is_file()
                    and (directory / "summary.json").is_file()
                    and _read_json(evidence) == expected):
                continue  # Never overwrite a partial or differently sourced solve.
            summary = _read_json(directory / "summary.json")
            if (summary.get("success") is not True
                    or not np.array_equal(np.asarray(summary.get("amplitudes", [])),
                                          case["amplitudes"])):
                continue
            try:
                _read_ascii_vtk_pressure(volume)
            except ValueError:
                continue
            with np.load(directory / "endpoint.npz", allow_pickle=False) as endpoint:
                geometry = np.asarray(endpoint["geometry"], dtype=np.float64)
                cp = np.asarray(endpoint["pressure"], dtype=np.float64)
            differences = _optimization_replay_difference(case, geometry, cp, summary)
            return volume, differences
        directory.mkdir(parents=True)
        evidence.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
        result = runner.run(case["amplitudes"], directory)
        if not volume.is_file():
            raise RuntimeError(f"SU2 did not write the requested volume pressure: {volume}")
        _read_ascii_vtk_pressure(volume)
        differences = _optimization_replay_difference(
            case, result.geometry, result.pressure,
            {name: getattr(result, name) for name in ("drag", "lift", "moment_z")},
        )
        return volume, differences
    raise RuntimeError(f"No unused volume replay attempt remains for {case['label']}")


def _volume_cache(parent, provenance, cases):
    key = hashlib.sha256(json.dumps({
        **provenance, "records": [case["source_record_sha256"] for case in cases],
    }, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return parent / "optimization_visualization" / key


def optimization(
    evaluation_path: Path = DEFAULT_EVALUATION,
    optimization_root: Path = DEFAULT_OPTIMIZATION_ROOT,
    selection_root: Path = DEFAULT_SELECTION_ROOT,
    config_path: Path = DEFAULT_SU2_CONFIG,
    output_dir: Path = DEFAULT_OUTPUT,
    test_path: Path | None = None,
    reference_root: Path = DEFAULT_REFERENCE_ROOT,
    *, linearization_point: str = CHORD_POINT,
) -> dict[str, Path]:
    """Compare the direct-SU2 small-box best and the selected x8 DIOL-DT design."""
    evaluation_path, optimization_root, selection_root, config_path, output_dir = map(
        Path, (evaluation_path, optimization_root, selection_root, config_path, output_dir)
    )
    test_path = Path(test_path) if test_path is not None else config_path.with_name("test.npz")
    cases, plan, source_hashes, report = _optimization_cases(
        evaluation_path, optimization_root, selection_root, config_path, test_path,
        linearization_point=linearization_point
    )
    direct_case, reference_hashes = _optimization_reference_case(reference_root, config_path)
    metrics_rows = _optimization_metrics_rows(report)
    config_hash = _sha256(config_path)
    baseline_hash = _sha256(test_path)
    with np.load(test_path, allow_pickle=False) as test_data:
        baseline = np.asarray(test_data["baseline_geometry"], dtype=np.float64)
    if baseline.shape != (3, 256) or not np.all(np.isfinite(baseline)):
        raise ValueError("NACA0012 baseline must be finite geometry with shape (3, 256)")
    runner = _volume_runner(config_path)
    assets = {
        "template": _sha256(runner.template_path), "mesh": _sha256(runner.mesh_path),
        "SU2_DEF": _sha256(runner.su2_def), "SU2_CFD": _sha256(runner.su2_cfd),
    }
    if any(any(case["assets_sha256"].get(key) != digest
                   for key, digest in assets.items()) for case in [direct_case, *cases]):
        raise ValueError("Selected designs and volume replay use different SU2 assets")
    provenance = {
        **source_hashes, "source_config_sha256": config_hash,
        "assets_sha256": assets, "volume_output": "PARAVIEW_ASCII Pressure",
    }
    cache_root = _volume_cache(optimization_root.parent, provenance, cases)
    reference_provenance = {**provenance, **reference_hashes}
    reference_cache = _volume_cache(optimization_root.parent, reference_provenance, [direct_case])
    selected = next((case for case in cases if case["label"] == SOURCE_LABEL[DIOL_ARM]), None)
    panels = [(direct_case, "SU2", "C1"), (selected, "DIOL-FNO", "C0")]
    cases = [case for case, _, _ in panels if case is not None]
    for case in cases:
        volume, differences = _optimization_volume_case(
            runner, case, reference_cache if case["label"] == "SU2" else cache_root,
            reference_provenance if case["label"] == "SU2" else provenance,
        )
        _load_volume(case, volume)
        case["replay_difference"] = differences

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "NACA_optimization"
    outputs = {"png": stem.with_suffix(".png"),
               "svg": stem.with_suffix(".svg"),
               "metadata": stem.with_suffix(".json"),
               "csv": stem.with_name("NACA_optimization_metrics.csv"),
               "displayed_csv": stem.with_name("NACA_optimization_displayed_metrics.csv")}
    minimum, maximum = _plot_airfoils(panels, outputs, baseline=baseline)
    _write_csv(outputs["csv"], OPTIMIZATION_METRICS_COLUMNS, metrics_rows)
    displayed_rows = [{
        "method": case["label"], "scale": "" if case["label"] == "SU2" else 8,
        "sample_size": "" if case["label"] == "SU2" else 24576,
        "selected_start_index": case["start_index"], "physical_bound": .0025,
        **{key: case["su2"][key] for key in ("drag", "lift", "moment_z", "maximum_thickness", "feasible")},
        "source_record": str(case["source_record"]),
    } for case in cases]
    _write_csv(outputs["displayed_csv"], tuple(displayed_rows[0]), displayed_rows)
    metadata = {
        "schema_version": 1, "layout": "2x2", "source_sha256": {**source_hashes, **reference_hashes},
        "displayed_methods": ["su2", DIOL_ARM],
        "display_labels": {"su2": "SU2", DIOL_ARM: "DIOL-FNO"},
        "selection_rule": plan["selection"],
        "direct_reference": {"root": str(Path(reference_root).resolve()), "physical_bound": .0025,
                             "selection": "minimum true feasible CD among eight direct SU2 starts",
                             "optimizer": direct_case["optimizer"], "training_samples": None},
        "selected_groups": {arm: report["groups"]["8"][arm]["selection_status"] for arm in _report_methods(report)},
        "config_sha256": config_hash, "assets_sha256": assets,
        "baseline": {"label": "NACA0012", "source": str(test_path),
                     "source_sha256": baseline_hash},
        "pressure_color_limits": [minimum, maximum],
        "pressure_normalization": "SU2 FREESTREAM_PRESS_EQ_ONE (p_inf = 1)",
        "pressure_viewport": {"x": X_LIMITS, "y": Y_LIMITS},
        "cases": [
            {"label": case["label"], "start_index": case["start_index"],
             "physical_design_variables": case["amplitudes"].tolist(),
             "source_record": str(case["source_record"]),
             "source_record_sha256": case["source_record_sha256"],
             "source_endpoint_sha256": case["source_endpoint_sha256"],
             "volume_path": str(case["volume_path"]),
             "volume_sha256": case["volume_sha256"],
             "verified_su2": case["su2"],
             "replay_difference": case["replay_difference"]}
            for case in cases
        ],
    }
    outputs["metadata"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return outputs


def optimization_data(
    data_root: Path = RUN_ROOT, output_dir: Path = DEFAULT_OUTPUT,
    design_bound: float | None = None,
) -> dict[str, Path]:
    """Export the true minimum feasible training CD for each pool and their union."""
    from .verify_all_candidates import TOLERANCE

    root, output_dir = Path(data_root).resolve(), Path(output_dir)
    if design_bound is not None and (not math.isfinite(design_bound) or design_bound <= 0):
        raise ValueError("Design bound must be finite and positive")
    manifest_path, config_path = root / "manifest.json", root / "config.input.json"
    manifest, config = _read_json(manifest_path), _read_json(config_path)
    if (manifest.get("training_layout") != "three_neighbors_without_base"
            or manifest.get("base_forward_solves") != 0):
        raise ValueError("Training-data optimization requires the no-base experiment")
    constraints = {key: float(config["optimization"]["constraints"][key]) for key in
                   ("CL_min", "CMz_min", "maximum_thickness_over_chord_min")}
    residual_limit = float(config["su2"]["dataset_acceptance_residual_log10"])
    if not all(math.isfinite(value) for value in (*constraints.values(), residual_limit)):
        raise ValueError("Training constraints and residual limit must be finite")
    rows, hashes = [], {str(path): _sha256(path) for path in (manifest_path, config_path)}
    for method in ("output", "diol_dt"):
        pool = _optimization_training_pool(root, manifest, method)
        hashes[pool["archive"]] = pool["archive_sha256"]
        rows.append(_optimization_training_minimum(pool, constraints, residual_limit, design_bound))
    selected = [row for row in rows if row["selection_status"] == "selected"]
    combined = dict(min(selected, key=lambda row: row["drag"]) if selected else rows[0])
    combined.update(pool="All", sample_count=sum(row["sample_count"] for row in rows),
                    considered_count=sum(row["considered_count"] for row in rows),
                    checked_candidates=sum(row["checked_candidates"] for row in rows))
    rows.append(combined)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"csv": output_dir / "NACA_optimization_data.csv",
               "metadata": output_dir / "NACA_optimization_data.json"}
    columns = tuple(key for key in rows[0] if key not in ("physical_design_variables", "source_sha256"))
    _write_csv(outputs["csv"], columns, [{key: row[key] for key in columns} for row in rows])
    outputs["metadata"].write_text(json.dumps({
        "schema_version": 1, "data_root": str(root), "source_sha256": hashes,
        "constraints": constraints, "physical_margin_tolerance": TOLERANCE,
        "design_bound": design_bound, "design_bound_tolerance": 1e-12,
        "scope": "all accepted FNO points and all three DIOL-DT neighbors; no base or held-out labels",
        "selection": "minimum true SU2 drag among physically feasible training samples",
        "thickness": "SU2 surface_flow.csv, 8192 interpolation points per branch, as in optimization verification",
        "checked_candidates": "CD-ordered raw checks stop at the first feasible candidate; not a feasible-sample count",
        "small_optimization_box": .0025, "su2_calls": 0, "results": rows,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in rows:
        if row["selection_status"] == "selected":
            print(f"{row['pool']}: CD={row['drag']:.10g}, CL={row['lift']:.10g}, "
                  f"CMz={row['moment_z']:.10g}, tmax/c={row['maximum_thickness']:.10g} "
                  f"(source={row['source_method']}, candidate={row['candidate_index']}, {row['endpoint']})")
        else:
            print(f"{row['pool']}: no feasible training sample ({row['considered_count']}/{row['sample_count']} considered)")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--visualization_sample", "--visualization-sample",
                      action="store_true",
                      help="Draw two fixed-seed held-out airfoils, Cp, and genuine SU2 volume pressure in a 2x2 figure")
    mode.add_argument("--test_error", "--test-error", "--test-errors",
                      action="store_true",
                      help="Plot mean and sample SD of five individual-network test errors in two panels; write variance to CSV")
    mode.add_argument("--optimization", action="store_true",
                      help="Compare the direct-SU2 small-box best with x8 DIOL-FNO (DT), Cp and pressure in 2x2 panels")
    mode.add_argument("--optimization-data", "--optimization_data", action="store_true",
                      help="Find minimum true feasible CD in all FNO and DIOL-DT training labels without new SU2 solves")
    parser.add_argument("--data-root", type=Path, default=RUN_ROOT,
                        help="Experiment directory containing the data manifest and shared test set")
    parser.add_argument("--design-bound", type=float, default=None,
                        help="Optional absolute bound on all 38 parameters for --optimization-data; default uses all training designs")
    parser.add_argument("--test-npz", type=Path,
                        help="Held-out test archive used by --visualization_sample and for --test_error hash verification")
    parser.add_argument("--su2-config", type=Path,
                        help="Original data-generation config with SU2 assets for --visualization_sample or --optimization")
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--training-root", type=Path)
    parser.add_argument("--baseline-training-root", type=Path)
    parser.add_argument("--dt-training-root", type=Path,
                        help="Root of the unchanged Gaussian-reference DIOL-DT models")
    parser.add_argument("--linearization-point", choices=LINEARIZATION_POINTS,
                        help="Require the current no-DT comparison instead of the paper-only results")
    parser.add_argument("--optimization-root", type=Path)
    parser.add_argument("--selection-root", type=Path,
                        help="Verified all-endpoint selection report used by --optimization")
    parser.add_argument("--reference-root", type=Path,
                        help="Direct-SU2 eight-start reference containing the box_0.0025 best design")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not any((args.visualization_sample, args.test_error, args.optimization, args.optimization_data)):
        parser.print_help()
        return
    result_root = args.data_root
    # Standalone plots can use the verified FNO/DT subset. An explicit run
    # or an existing current evaluation always takes precedence.
    paper = result_root / "pipeline" / "paper"
    if (args.linearization_point is None and (args.test_error or args.optimization)
            and not any((args.evaluation, args.optimization_root, args.selection_root,
                         args.training_root, args.baseline_training_root, args.dt_training_root))
            and not (result_root / "ensemble_metrics.json").exists()
            and (paper / "ensemble_metrics.json").is_file()):
        result_root = paper
        print(f"Using FNO and DIOL-DT paper results from {paper}")
    args.linearization_point = args.linearization_point or CHORD_POINT
    for name, default in {
        "evaluation": result_root / "ensemble_metrics.json",
        "optimization_root": result_root / "optimization_risk_8starts_3sigma",
        "selection_root": result_root / "selection_all_candidates_su2",
        "reference_root": args.data_root / "reference_su2_8starts",
        "output_dir": args.data_root / "figures", "test_npz": args.data_root / "test.npz",
        "su2_config": args.data_root / "config.input.json",
    }.items():
        if getattr(args, name) is None:
            setattr(args, name, default)
    try:
        if args.visualization_sample:
            outputs = visualization_sample(args.test_npz, args.su2_config, args.output_dir)
        elif args.test_error:
            training, baseline, dt = resolve_model_roots(
                args.data_root, training_root=args.training_root, baseline_training_root=args.baseline_training_root,
                dt_training_root=args.dt_training_root, linearization_point=args.linearization_point)
            outputs = test_error(args.evaluation, training, args.test_npz, args.output_dir,
                                 baseline_training_root=baseline, dt_training_root=dt,
                                 linearization_point=args.linearization_point)
        elif args.optimization:
            outputs = optimization(args.evaluation, args.optimization_root,
                                   args.selection_root, args.su2_config, args.output_dir,
                                   args.test_npz, args.reference_root,
                                   linearization_point=args.linearization_point)
        else:
            outputs = optimization_data(args.data_root, args.output_dir, args.design_bound)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Cannot plot NACA run: {error}\n")
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
