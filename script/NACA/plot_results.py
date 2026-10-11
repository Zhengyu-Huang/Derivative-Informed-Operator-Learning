"""Plot the current NACA run's ensemble accuracy and frozen risk search.

The input JSON files are produced by evaluate_ensembles and optimize_risk.
The default plots read those records offline and never run a model or SU2.
``--visualization_sample`` is an independent mode: it selects two held-out
airfoils and runs SU2 in a separate cache to obtain genuine volume pressure.
``--test_error`` summarizes five individual networks' locked-test errors;
it reads only saved Cp, CD, and Cp-JVP metrics without model inference.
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
import numpy as np

from .data_utility import SU2EndpointRunner

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = PROJECT_ROOT / "data" / "NACA" / "data"
DEFAULT_EVALUATION = RUN_ROOT / "ensemble_metrics.json"
DEFAULT_OPTIMIZATION_ROOT = RUN_ROOT / "optimization_risk_8starts_3sigma"
DEFAULT_OUTPUT = RUN_ROOT.parent / "figures"
DEFAULT_TEST = RUN_ROOT / "test.npz"
DEFAULT_SU2_CONFIG = RUN_ROOT / "config.input.json"
DEFAULT_TRAINING_ROOT = RUN_ROOT / "training"
VISUALIZATION_SEED = 20261009
SCALES = (1, 2, 4, 8)
METHODS = ("diol", "output")
SEEDS = tuple(range(20260920, 20260925))
STYLE = {
    "diol": {"label": "DIOL", "color": "#1765a5", "marker": "o"},
    "output": {"label": "Output-only", "color": "#d27c1e", "marker": "s"},
}
ACCURACY_COLUMNS = (
    "scale", "training", "labels", "cp_l1_percent", "cp_l2_percent",
    "jvp_l1_percent", "jvp_l2_percent", "drag_percent", "lift_percent",
    "cp_prediction_std_percent", "jvp_prediction_std_percent",
    "drag_prediction_std_percent", "lift_prediction_std_percent",
)
RISK_COLUMNS = (
    "scale", "training", "risk_multiplier", "verification_status", "selected_start_index", "surrogate_mean_drag",
    "surrogate_std_drag", "surrogate_risk_drag", "su2_drag", "su2_lift",
    "su2_moment_z", "su2_maximum_thickness", "su2_feasible",
    "su2_strict_feasible", "su2_quality_pass",
)

METRICS = {
    "cp_l1_percent": "cp_surface_sample_relative_l1_mean",
    "cp_l2_percent": "cp_surface_relative_l2",
    "jvp_l1_percent": "centered_jvp_surface_sample_relative_l1_mean",
    "jvp_l2_percent": "centered_jvp_surface_relative_l2",
    "drag_percent": "drag_mean_sample_relative_error",
    "lift_percent": "lift_mean_sample_relative_error",
}
PREDICTION_STD_METRICS = {
    "cp_prediction_std_percent": "cp_surface_sample_relative_l1_mean",
    "jvp_prediction_std_percent": "centered_jvp_surface_sample_relative_l1_mean",
    "drag_prediction_std_percent": "drag_mean_sample_relative",
    "lift_prediction_std_percent": "lift_mean_sample_relative",
}
TEST_ERROR_METRICS = (
    ("cp_l1", "cp_surface_sample_relative_l1_mean"),
    ("cd", "drag_mean_sample_relative_error"),
    ("jvp_l1", "centered_jvp_surface_sample_relative_l1_mean"),
)
TEST_ERROR_COLUMNS = (
    "scale", "training", "labels", "metric", "test_sha256",
    *(f"seed{seed}_error_fraction" for seed in SEEDS),
    *(f"seed{seed}_checkpoint_sha256" for seed in SEEDS),
    "mean_fraction", "sample_variance_fraction_squared", "sample_std_fraction",
    "mean_percent", "sample_variance_percentage_points_squared", "sample_std_percentage_points",
)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _test_error_summary(values: list[float]) -> dict[str, float]:
    """Use five network-level errors, not pointwise ensemble disagreement."""
    errors = np.asarray(values, dtype=np.float64)
    if errors.shape != (len(SEEDS),) or not np.all(np.isfinite(errors)) or np.any(errors < 0):
        raise ValueError("Expected five finite, nonnegative member test errors")
    mean = float(errors.mean())
    variance = float(errors.var(ddof=1))
    standard_deviation = math.sqrt(variance)
    return {
        "mean_fraction": mean,
        "sample_variance_fraction_squared": variance,
        "sample_std_fraction": standard_deviation,
        "mean_percent": 100.0 * mean,
        "sample_variance_percentage_points_squared": 10000.0 * variance,
        "sample_std_percentage_points": 100.0 * standard_deviation,
    }


def _test_error_rows(
    evaluation_path: Path, training_root: Path, test_path: Path,
) -> list[dict[str, Any]]:
    """Authenticate all members, then summarize their individual test errors."""
    evaluation = _read_json(evaluation_path)
    test_hash = _sha256(test_path)
    if evaluation.get("schema_version") != 1 or evaluation.get("test_sha256") != test_hash:
        raise ValueError("Ensemble evaluation and locked test archive differ")
    verified: dict[tuple[int, str], list[tuple[Path, dict[str, Any], str]]] = {}
    for scale in SCALES:
        for arm in METHODS:
            group = evaluation["groups"][str(scale)][arm]
            hashes = group["member_checkpoint_sha256"]
            if (group["scale"] != scale or group["arm"] != arm
                    or group["labels"] != 3072 * scale
                    or group["test_sha256"] != test_hash
                    or len(hashes) != len(SEEDS)):
                raise ValueError(f"Incomplete or inconsistent test group: x{scale} {arm}")
            members = []
            for index, seed in enumerate(SEEDS):
                directory = training_root / f"x{scale}" / arm / f"seed{seed}" / arm
                checkpoint = directory / "best.pt"
                checkpoint_hash = _sha256(checkpoint)
                record = _read_json(directory / "metrics.json")
                if (checkpoint_hash != hashes[index]
                        or record.get("checkpoint_sha256") != checkpoint_hash
                        or record.get("seed") != seed or record.get("method") != arm
                        or record.get("data_sha256", {}).get("test") != test_hash):
                    raise ValueError(f"Member checkpoint/metrics/test mismatch: x{scale} {arm} seed{seed}")
                for name, key in TEST_ERROR_METRICS:
                    value = float(record[key])
                    if not math.isfinite(value) or value < 0:
                        raise ValueError(f"Invalid {name} test error: x{scale} {arm} seed{seed}")
                members.append((checkpoint, record, checkpoint_hash))
            verified[(scale, arm)] = members

    rows = []
    for scale in SCALES:
        for arm in METHODS:
            members = verified[(scale, arm)]
            for name, key in TEST_ERROR_METRICS:
                values = [float(record[key]) for _, record, _ in members]
                rows.append({
                    "scale": scale, "training": arm, "labels": 3072 * scale,
                    "metric": name,
                    "test_sha256": test_hash,
                    **{f"seed{seed}_error_fraction": values[index]
                       for index, seed in enumerate(SEEDS)},
                    **{f"seed{seed}_checkpoint_sha256": members[index][2]
                       for index, seed in enumerate(SEEDS)},
                    **_test_error_summary(values),
                })
    return rows


def _plot_test_error(rows: list[dict[str, Any]], output: Path) -> None:
    """Log-log panels for Cp L1/CD and JVP L1, with member-error SD bars."""
    indexed = {(int(row["scale"]), row["training"], row["metric"]): row for row in rows}
    figure, axes = plt.subplots(1, 2, figsize=(16, 5.5), constrained_layout=True)
    try:
        for arm, model_label, color in (("output", "FNO", "#d62728"),
                                         ("diol", "DIOL-FNO", "#1f77b4")):
            for name, metric_label, linestyle in (("cp_l1", "Cp", "-"),
                                                   ("cd", "Cd", "--"),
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
                    markersize=4.5, capsize=3, elinewidth=1.0,
                )
        for axis, title, ylabel in zip(
            axes,
            ("Solution error", "Jacobian-vector product error"),
            ("Relative error (%)", "Relative $L_1$ error (%)"),
        ):
            axis.set(title=title, xlabel="Training data size ($N$)",
                     ylabel=ylabel)
            axis.set_xscale("log", base=2)
            axis.set_yscale("log")
            axis.set_xticks([3072 * scale for scale in SCALES],
                            [f"{3072 * scale:,}" for scale in SCALES])
            axis.grid(alpha=0.25)
            axis.margins(y=0.12)
        axes[0].legend(frameon=False, fontsize=10, ncol=2,
                       loc="upper right")
        axes[1].legend(frameon=False, fontsize=10, ncol=2,
                       loc="upper right")
        figure.savefig(output, dpi=250, facecolor="white", bbox_inches="tight")
    finally:
        plt.close(figure)


def test_error(
    evaluation_path: Path = DEFAULT_EVALUATION,
    training_root: Path = DEFAULT_TRAINING_ROOT,
    test_path: Path = DEFAULT_TEST,
    output_dir: Path = DEFAULT_OUTPUT,
) -> dict[str, Path]:
    """Export member-error mean, ddof=1 variance/SD, and a two-panel figure."""
    rows = _test_error_rows(Path(evaluation_path), Path(training_root), Path(test_path))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {"test_error_plot": output / "NACA_test_error_mean_std.png",
             "test_error_statistics": output / "NACA_test_error_statistics.csv"}
    _plot_test_error(rows, paths["test_error_plot"])
    _write_csv(paths["test_error_statistics"], TEST_ERROR_COLUMNS, rows)
    return paths


def _accuracy_rows(evaluation_path: Path) -> list[dict[str, Any]]:
    document = _read_json(evaluation_path)
    if document.get("schema_version") != 1:
        raise ValueError("Unsupported ensemble evaluation schema")
    shared_test = document["test_sha256"]
    rows: list[dict[str, Any]] = []
    for scale in SCALES:
        for arm in METHODS:
            group = document["groups"][str(scale)][arm]
            if (group["scale"] != scale or group["arm"] != arm
                    or group["labels"] != 3072 * scale
                    or group["test_sha256"] != shared_test
                    or len(group["member_checkpoint_sha256"]) != 5):
                raise ValueError(f"Inconsistent ensemble evaluation: x{scale} {arm}")
            metrics = group["test_metrics"]
            values = {column: float(metrics[key]) * 100.0
                      for column, key in METRICS.items()}
            disagreement = group["test_member_prediction_std"]
            values.update({column: float(disagreement[key]) * 100.0
                           for column, key in PREDICTION_STD_METRICS.items()})
            if not all(math.isfinite(value) and value >= 0 for value in values.values()):
                raise ValueError(f"Nonfinite ensemble metric: x{scale} {arm}")
            rows.append({"scale": scale, "training": arm, "labels": group["labels"],
                         **values})
    return rows


def _risk_rows(optimization_root: Path, evaluation_path: Path) -> list[dict[str, Any]]:
    freeze_path = optimization_root / "frozen_searches.json"
    frozen = _read_json(freeze_path)
    evaluation = _read_json(evaluation_path)
    if frozen.get("strategy") != "mean_std" or frozen.get("schema_version") != 1:
        raise ValueError("Risk search freeze has an unsupported protocol")
    risk_multiplier = float(frozen.get("risk_multiplier", 2.0))
    if not math.isfinite(risk_multiplier) or risk_multiplier < 0:
        raise ValueError("Risk search freeze has an invalid standard-deviation multiplier")
    freeze_hash = _sha256(freeze_path)
    summary_path = optimization_root / "verification.json"
    summary = _read_json(summary_path) if summary_path.is_file() else None
    if summary is not None and summary["global_freeze_sha256"] != freeze_hash:
        raise ValueError("Global verification differs from frozen searches")
    verification_assets: dict[str, str] | None = None
    rows: list[dict[str, Any]] = []
    for scale in SCALES:
        for arm in METHODS:
            directory = optimization_root / f"x{scale}" / arm
            frozen_group = frozen["searches"][str(scale)][arm]
            search_path = directory / "search.json"
            if _sha256(search_path) != frozen_group["search_sha256"]:
                raise ValueError(f"Frozen search hash differs: x{scale} {arm}")
            search = _read_json(search_path)
            evaluated = evaluation["groups"][str(scale)][arm]
            fingerprint = search["fingerprint"]
            if (fingerprint["scale"] != scale or fingerprint["arm"] != arm
                    or fingerprint["checkpoint_sha256"]
                    != evaluated["member_checkpoint_sha256"]
                    or fingerprint["heldout_sha256"]["test"]
                    != evaluated["test_sha256"]):
                raise ValueError(f"Evaluation and risk search use different inputs: x{scale} {arm}")
            selected_index = search["selected_start_index"]
            if selected_index is not None and (not isinstance(selected_index, int)
                                               or not 0 <= selected_index < len(search["records"])):
                raise ValueError(f"Invalid selected start: x{scale} {arm}")
            selected = None if selected_index is None else search["records"][selected_index]
            candidate = None if selected is None else {
                "start_index": selected["start_index"],
                "physical_design_variables": selected["physical_design_variables"],
            }
            if (search["strategy"] != "mean_std"
                    or search["su2_calls_during_search"] != 0
                    or candidate != frozen_group["selected_candidate"]):
                raise ValueError(f"Frozen candidate differs from search: x{scale} {arm}")
            verification_path = directory / "verification.json"
            verification = _read_json(verification_path) if verification_path.is_file() else None
            if verification is not None and (
                verification["global_freeze_sha256"] != freeze_hash
                or verification["frozen_search_sha256"] != frozen_group["search_sha256"]
                or verification["selected_by_fno"] != candidate
                or verification["su2_used_to_select_candidate"] is not False
                or verification["result"]["start_index"] != selected_index
            ):
                raise ValueError(f"Verification differs from frozen candidate: x{scale} {arm}")
            if verification is not None:
                assets = verification["verification_assets_sha256"]
                if verification_assets is None:
                    verification_assets = assets
                elif assets != verification_assets:
                    raise ValueError("Risk groups used different SU2 verification assets")
            if summary is not None:
                if verification is None:
                    raise ValueError(f"Global verification is missing x{scale} {arm}")
                reported = summary["groups"][str(scale)][arm]
                if (reported["verification_sha256"] != _sha256(verification_path)
                        or reported["result"] != verification["result"]
                        or summary["verification_assets_sha256"] != verification_assets):
                    raise ValueError(f"Global verification differs from x{scale} {arm}")
            result = None if verification is None else verification["result"]
            status = "not_run" if result is None else result["verification_status"]
            if status not in ("not_run", "verified", "quality_failed",
                              "no_surrogate_feasible_candidate"):
                raise ValueError(f"Unknown verification status: x{scale} {arm}")
            if selected is None and status not in ("not_run", "no_surrogate_feasible_candidate"):
                raise ValueError(f"Verification has no selected candidate: x{scale} {arm}")
            if selected is not None and status == "no_surrogate_feasible_candidate":
                raise ValueError(f"Verification discarded a selected candidate: x{scale} {arm}")
            su2 = None if result is None else result["su2"]
            surrogate = None if selected is None else selected["surrogate"]
            strict_feasible = None
            if su2 is not None and su2["quality_pass"]:
                margins = su2.get("margins")
                strict_feasible = (all(float(value) >= 0.0 for value in margins.values())
                                   if margins is not None else bool(su2["feasible"]))
            rows.append({
                "scale": scale, "training": arm, "verification_status": status,
                "risk_multiplier": risk_multiplier,
                "selected_start_index": selected_index,
                "surrogate_mean_drag": None if surrogate is None else surrogate["mean_drag"],
                "surrogate_std_drag": None if surrogate is None else surrogate["std_drag"],
                "surrogate_risk_drag": None if surrogate is None else surrogate["robust_drag"],
                "su2_drag": None if su2 is None else su2["drag"],
                "su2_lift": None if su2 is None else su2["lift"],
                "su2_moment_z": None if su2 is None else su2["moment_z"],
                "su2_maximum_thickness": None if su2 is None else su2["maximum_thickness"],
                "su2_feasible": None if su2 is None else su2["feasible"],
                "su2_strict_feasible": strict_feasible,
                "su2_quality_pass": None if su2 is None else su2["quality_pass"],
            })
    return rows


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    """Use a fixed column order so downstream tables do not depend on dict order."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _lookup(rows: list[dict[str, Any]]) -> dict[tuple[int, str], dict[str, Any]]:
    return {(row["scale"], row["training"]): row for row in rows}


def _line_panel(axis: Any, rows: dict[tuple[int, str], dict[str, Any]],
                metric: str, title: str) -> None:
    """Show both training arms over the four matched SU2-label budgets."""
    for arm in METHODS:
        style = STYLE[arm]
        values = [rows[(scale, arm)][metric] for scale in SCALES]
        axis.plot(SCALES, values, label=style["label"], color=style["color"],
                  marker=style["marker"], linewidth=2, markersize=6)
    axis.set(title=title, xlabel="Training label scale", ylabel="Relative error (%)")
    axis.set_xticks(SCALES, [f"{scale}×" for scale in SCALES])
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)


def _plot_accuracy_pair(rows: dict[tuple[int, str], dict[str, Any]],
                        panels: tuple[tuple[str, str], tuple[str, str]],
                        output: Path) -> None:
    """Cp and directional JVP each need separate L1 and L2 axes."""
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)
    for axis, (metric, title) in zip(axes, panels):
        _line_panel(axis, rows, metric, title)
    figure.savefig(output, dpi=200)
    plt.close(figure)


def _plot_accuracy_single(rows: dict[tuple[int, str], dict[str, Any]],
                          metric: str, title: str, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(6.3, 4.1), constrained_layout=True)
    _line_panel(axis, rows, metric, title)
    figure.savefig(output, dpi=200)
    plt.close(figure)


def _plot_risk(rows: dict[tuple[int, str], dict[str, Any]], output: Path) -> None:
    """Plot only values observed for each frozen risk-selected candidate."""
    risk_multiplier = float(rows[(SCALES[0], METHODS[0])].get("risk_multiplier", 2.0))
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), constrained_layout=True)
    centers = np.arange(len(SCALES), dtype=float)
    bar_width = 0.34
    su2_count = surrogate_count = 0
    for arm, offset in (("diol", -bar_width / 2), ("output", bar_width / 2)):
        style = STYLE[arm]
        selected = [rows[(scale, arm)] for scale in SCALES]
        positions = centers + offset
        verified = [(position, row) for position, row in zip(positions, selected)
                    if row["verification_status"] == "verified"
                    and row["su2_drag"] is not None]
        if verified:
            bars = axes[0].bar(
                [position for position, _ in verified],
                [1000 * row["su2_drag"] for _, row in verified],
                width=bar_width, color=style["color"], label=style["label"],
            )
            su2_count += len(verified)
            for bar, (_, record) in zip(bars, verified):
                if record.get("su2_strict_feasible", record["su2_feasible"]):
                    continue
                bar.set_hatch("//")
                bar.set_edgecolor("#7c1820")
                bar.set_linewidth(1.5)

        predicted = [(position, row) for position, row in zip(positions, selected)
                     if row["surrogate_mean_drag"] is not None
                     and row["surrogate_std_drag"] is not None]
        if predicted:
            surrogate_count += len(predicted)
            means = np.array([1000 * row["surrogate_mean_drag"] for _, row in predicted])
            spreads = np.array([1000 * risk_multiplier * row["surrogate_std_drag"]
                                for _, row in predicted])
            axes[1].errorbar(
                [position for position, _ in predicted], means,
                yerr=np.vstack((np.zeros(len(predicted)), spreads)),
                color=style["color"], marker=style["marker"], linestyle="none",
                capsize=4, markersize=6, label=style["label"],
            )

    axes[0].set_title("SU2 drag of risk-selected designs")
    axes[0].set_ylabel(r"$10^3 C_D$")
    axes[0].text(0.02, 0.98, "Hatch = strictly SU2 infeasible; missing = not verified",
                 transform=axes[0].transAxes,
                 va="top", ha="left", fontsize=9)
    if not su2_count:
        axes[0].text(0.5, 0.5, "No completed SU2 verification",
                     transform=axes[0].transAxes, ha="center", va="center")
    axes[1].set_title(f"Surrogate mean and mean + {risk_multiplier:g} sample std")
    axes[1].set_ylabel(r"$10^3 C_D$")
    if not surrogate_count:
        axes[1].text(0.5, 0.5, "No feasible surrogate candidate",
                     transform=axes[1].transAxes, ha="center", va="center")
    for axis in axes:
        axis.set_xlabel("Training label scale")
        axis.set_xticks(centers, [f"{scale}×" for scale in SCALES])
        axis.grid(axis="y", alpha=0.25)
    if surrogate_count:
        axes[1].legend(frameon=False, loc="upper left")
    axes[1].margins(y=0.15)
    figure.savefig(output, dpi=200)
    plt.close(figure)


def _visualization_samples(test_path: Path) -> list[dict[str, Any]]:
    """Draw two distinct test centers with a fixed seed, independent of errors.

    The center geometry and surface Cp are saved together in the test archive;
    taking them from the same row prevents a visually plausible but incorrect
    airfoil/pressure pairing. These are held-out examples, not new labels.
    """
    with np.load(test_path, allow_pickle=False) as test:
        geometry = np.asarray(test["geometry_center"], dtype=np.float64)
        cp = np.asarray(test["pressure_center"], dtype=np.float64)
        amplitudes = np.asarray(test["amplitude_center"], dtype=np.float64)
        candidate_indices = np.asarray(test["candidate_indices"], dtype=np.int64)
    count = geometry.shape[0]
    if (count < 2 or geometry.shape != (count, 3, 256)
            or cp.shape != (count, 2, 256)
            or amplitudes.shape != (count, 38)
            or candidate_indices.shape != (count,)
            or not all(np.all(np.isfinite(array)) for array in (geometry, cp, amplitudes))):
        raise ValueError("Test archive lacks two valid NACA center airfoils and Cp fields")
    indices = np.random.default_rng(VISUALIZATION_SEED).choice(count, size=2, replace=False)
    return [
        {"label": f"Airfoil {order}", "row_index": int(index),
         "candidate_index": int(candidate_indices[index]),
         "geometry": geometry[index], "cp": cp[index],
         "amplitudes": amplitudes[index]}
        for order, index in enumerate(indices)
    ]


def _read_ascii_vtk_pressure(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the 2-D Pressure field and cells from SU2 PARAVIEW_ASCII output.

    Only the legacy ASCII unstructured-grid format requested by this script is
    accepted. Reading actual cells avoids triangulating across the airfoil.
    """
    tokens = path.read_text(encoding="utf-8").split()
    # SU2's VTK header includes a free-text title, so locate sections by name.
    if (len(tokens) < 20 or "ASCII" not in tokens[:12]
            or "UNSTRUCTURED_GRID" not in tokens[:15]):
        raise ValueError(f"Expected an ASCII VTK unstructured grid: {path}")
    try:
        point_header = tokens.index("POINTS")
        point_count = int(tokens[point_header + 1])
        point_start = point_header + 3
        points = np.asarray(
            tokens[point_start:point_start + 3 * point_count], dtype=np.float64
        ).reshape(point_count, 3)
        cell_header = tokens.index("CELLS", point_start + 3 * point_count)
        cell_count = int(tokens[cell_header + 1])
        stored_integer_count = int(tokens[cell_header + 2])
        cursor = cell_header + 3
        triangles: list[tuple[int, int, int]] = []
        for _ in range(cell_count):
            corners = int(tokens[cursor])
            vertices = tuple(int(value) for value in tokens[cursor + 1:cursor + 1 + corners])
            cursor += 1 + corners
            if corners == 3:
                triangles.append(vertices)
            elif corners == 4:
                triangles.extend(((vertices[0], vertices[1], vertices[2]),
                                  (vertices[0], vertices[2], vertices[3])))
        if cursor - (cell_header + 3) != stored_integer_count:
            raise ValueError("VTK cell storage length differs from its header")
        data_header = tokens.index("POINT_DATA", cursor)
        if int(tokens[data_header + 1]) != point_count:
            raise ValueError("VTK pressure field has a different point count")
        pressure_start = None
        for position in range(data_header + 2, len(tokens) - 6):
            if tokens[position:position + 4] == ["SCALARS", "Pressure", "double", "1"]:
                if tokens[position + 4:position + 6] != ["LOOKUP_TABLE", "default"]:
                    raise ValueError("VTK Pressure field lacks its lookup-table header")
                pressure_start = position + 6
                break
        if pressure_start is None:
            raise ValueError("VTK volume output has no scalar Pressure field")
        pressure = np.asarray(
            tokens[pressure_start:pressure_start + point_count], dtype=np.float64
        )
        cells = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    except (IndexError, TypeError, OverflowError, ValueError) as error:
        raise ValueError(f"Invalid SU2 pressure VTK file {path}: {error}") from error
    if (point_count <= 0 or cells.size == 0 or pressure.shape != (point_count,)
            or np.min(cells) < 0 or np.max(cells) >= point_count
            or not np.all(np.isfinite(points)) or not np.all(np.isfinite(pressure))):
        raise ValueError(f"Incomplete or nonfinite SU2 pressure VTK file: {path}")
    return points[:, :2], cells, pressure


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
    config = _read_json(config_path)
    config["su2"].setdefault("dataset_only_overrides", {})["OUTPUT_FILES"] = (
        "(SURFACE_CSV, PARAVIEW_ASCII)"
    )
    config["su2"]["cleanup_successful_endpoint_meshes"] = False
    runner = SU2EndpointRunner(config, PROJECT_ROOT)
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
        sample["volume_path"] = volume
        sample["volume_sha256"] = _sha256(volume)
        sample["geometry_max_abs_difference"] = geometry_difference
        sample["cp_relative_l1_difference"] = cp_difference
        sample["flow_points"], sample["flow_triangles"], sample["flow_pressure"] = (
            _read_ascii_vtk_pressure(volume)
        )

    # Use one physical pressure scale and one viewport for a fair comparison.
    x_limits, y_limits = (-0.2, 1.2), (-0.35, 0.35)
    local_pressure = []
    for sample in samples:
        xy = sample["flow_points"]
        visible = ((xy[:, 0] >= x_limits[0]) & (xy[:, 0] <= x_limits[1])
                   & (xy[:, 1] >= y_limits[0]) & (xy[:, 1] <= y_limits[1]))
        if not np.any(visible):
            raise ValueError(f"SU2 pressure field misses the airfoil viewport: {sample['label']}")
        local_pressure.append(sample["flow_pressure"][visible])
    minimum = min(float(np.min(values)) for values in local_pressure)
    maximum = max(float(np.max(values)) for values in local_pressure)
    if minimum == maximum:
        maximum = minimum + np.finfo(float).eps

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "NACA_visualization_sample"
    outputs = {"png": stem.with_suffix(".png"),
               "svg": stem.with_suffix(".svg"),
               "metadata": stem.with_suffix(".json")}
    figure, axes = plt.subplots(2, 2, figsize=(12.8, 7.4), constrained_layout=True)
    try:
        for order, sample in enumerate(samples):
            geometry, cp = sample["geometry"], sample["cp"]
            x = geometry[2]
            color = f"C{order}"
            axes[0, 0].plot(x, geometry[0], color=color, linewidth=1.7, label=sample["label"])
            axes[0, 0].plot(x, geometry[1], color=color, linewidth=1.7)
            axes[0, 1].plot(x, cp[0], color=color, linewidth=1.5, label=sample["label"])
            axes[0, 1].plot(x, cp[1], color=color, linewidth=1.5, linestyle="--")
            axis = axes[1, order]
            xy = sample["flow_points"]
            grid = mtri.Triangulation(xy[:, 0], xy[:, 1], sample["flow_triangles"])
            pressure_artist = axis.tripcolor(
                grid, sample["flow_pressure"], shading="gouraud", cmap="viridis",
                vmin=minimum, vmax=maximum, rasterized=True,
            )
            axis.fill_between(x, geometry[1], geometry[0], color="white", zorder=3)
            axis.plot(x, geometry[0], color="black", linewidth=0.8, zorder=4)
            axis.plot(x, geometry[1], color="black", linewidth=0.8, zorder=4)
            axis.set(title=f"({chr(99 + order)}) Pressure: {sample['label']}",
                     xlabel="$x/c$", ylabel="$y/c$", xlim=x_limits, ylim=y_limits)
            axis.set_aspect("equal", adjustable="box")
        axes[0, 0].set(title="(a) Two airfoils", xlabel="$x/c$", ylabel="$y/c$",
                       xlim=(-0.05, 1.05), ylim=(-0.25, 0.25))
        axes[0, 0].set_aspect("equal", adjustable="box")
        axes[0, 0].legend(frameon=False, loc="upper right")
        axes[0, 1].set(title="(b) Surface $C_p$", xlabel="$x/c$", ylabel="$C_p$")
        axes[0, 1].set_box_aspect(0.5)
        axes[0, 1].invert_yaxis()
        axes[0, 1].legend(title="Solid: upper; dashed: lower", frameon=False,
                          loc="lower right", fontsize=9, title_fontsize=8)
        figure.colorbar(pressure_artist, ax=axes[1, :], label=None,
                        fraction=0.035, pad=0.02)
        figure.savefig(outputs["png"], dpi=250)
        figure.savefig(outputs["svg"])
    finally:
        plt.close(figure)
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


def render_plots(evaluation_path: Path = DEFAULT_EVALUATION,
                 optimization_root: Path = DEFAULT_OPTIMIZATION_ROOT,
                 output_dir: Path = DEFAULT_OUTPUT) -> dict[str, Path]:
    """Validate inputs, then write five PNGs and two ordered CSV tables."""
    accuracy_rows = _accuracy_rows(evaluation_path)
    risk_rows = _risk_rows(optimization_root, evaluation_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    accuracy = _lookup(accuracy_rows)
    risk = _lookup(risk_rows)
    outputs = {
        "accuracy_csv": output_dir / "accuracy.csv",
        "risk_csv": output_dir / "risk_optimization.csv",
        "cp_plot": output_dir / "cp_errors.png",
        "jvp_plot": output_dir / "jvp_errors.png",
        "drag_plot": output_dir / "drag_error.png",
        "lift_plot": output_dir / "lift_error.png",
        "risk_plot": output_dir / "risk_optimization.png",
    }
    _write_csv(outputs["accuracy_csv"], ACCURACY_COLUMNS, accuracy_rows)
    _write_csv(outputs["risk_csv"], RISK_COLUMNS, risk_rows)
    _plot_accuracy_pair(accuracy, (("cp_l1_percent", "Cp, mean sample relative L1"),
                                    ("cp_l2_percent", "Cp, global relative L2")), outputs["cp_plot"])
    _plot_accuracy_pair(accuracy, (("jvp_l1_percent", "JVP, mean sample relative L1"),
                                    ("jvp_l2_percent", "JVP, global relative L2")), outputs["jvp_plot"])
    _plot_accuracy_single(accuracy, "drag_percent", "Drag, mean sample relative error",
                          outputs["drag_plot"])
    _plot_accuracy_single(accuracy, "lift_percent", "Lift, mean sample relative error",
                          outputs["lift_plot"])
    _plot_risk(risk, outputs["risk_plot"])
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
    parser.add_argument("--test-npz", type=Path, default=DEFAULT_TEST,
                        help="Held-out test archive used by --visualization_sample and for --test_error hash verification")
    parser.add_argument("--su2-config", type=Path, default=DEFAULT_SU2_CONFIG,
                        help="Original data-generation config with SU2 assets for --visualization_sample")
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--optimization-root", type=Path, default=DEFAULT_OPTIMIZATION_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        if args.visualization_sample:
            outputs = visualization_sample(args.test_npz, args.su2_config, args.output_dir)
        elif args.test_error:
            outputs = test_error(args.evaluation, args.training_root, args.test_npz,
                                 args.output_dir)
        else:
            outputs = render_plots(args.evaluation, args.optimization_root, args.output_dir)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Cannot plot NACA run: {error}\n")
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
