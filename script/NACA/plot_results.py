"""Plot the current NACA run's ensemble accuracy and frozen risk search.

The input JSON files are produced by evaluate_ensembles and optimize_risk.
The default plots read those records offline and never run a model or SU2.
``--visualization_sample`` is an independent mode: it selects two held-out
airfoils and runs SU2 in a separate cache to obtain genuine volume pressure.
``--test_error`` summarizes five individual networks' locked-test errors;
it reads only saved Cp, CD, and Cp-JVP metrics without model inference.
``--optimization`` compares the direct-SU2 small-box best with x8 DIOL-DT,
with genuine cached SU2 volume pressure in 2x2 panels.
``--optimization-data`` finds the lowest true feasible drag among all FNO
and DIOL-DT training labels, using saved SU2 results without new solves.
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
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter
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
RUN_ROOT = PROJECT_ROOT / "data" / "NACA" / "data" / "m3_t2p5e-3"
DEFAULT_EVALUATION = RUN_ROOT / "ensemble_metrics.json"
DEFAULT_OPTIMIZATION_ROOT = RUN_ROOT / "optimization_risk_8starts_3sigma"
DEFAULT_SELECTION_ROOT = RUN_ROOT / "selection_all_candidates_su2"
DEFAULT_REFERENCE_ROOT = RUN_ROOT / "reference_su2_8starts"
DEFAULT_OUTPUT = RUN_ROOT / "figures"
DEFAULT_TEST = RUN_ROOT / "test.npz"
DEFAULT_SU2_CONFIG = RUN_ROOT / "config.input.json"
DEFAULT_TRAINING_ROOT = RUN_ROOT / "training"
VISUALIZATION_SEED = 20261009
SCALES = (1, 2, 4, 8)
METHODS = ("diol", "diol_dt", "output")
SEEDS = tuple(range(20260920, 20260925))
STYLE = {
    "diol": {"label": "DIOL-chord", "color": "#1f77b4", "marker": "o"},
    "diol_dt": {"label": "DIOL-DT", "color": "#9467bd", "marker": "^"},
    "output": {"label": "FNO", "color": "#d62728", "marker": "s"},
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
OPTIMIZATION_METRICS_COLUMNS = (
    "scale", "training", "selected_start_index", "verification_status",
    "predicted_cd", "predicted_cd_sample_std",
    "predicted_cl", "predicted_cl_sample_std",
    "predicted_cmz", "predicted_cmz_sample_std",
    "su2_cd", "su2_cl", "su2_cmz", "su2_maximum_thickness",
    "su2_quality_pass", "su2_feasible", "su2_strict_feasible",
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
    font_size = 12
    indexed = {(int(row["scale"]), row["training"], row["metric"]): row for row in rows}
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    try:
        for arm, model_label, color in (("output", "FNO", "#d62728"),
                                         ("diol_dt", "DIOL-FNO", "#1f77b4")):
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
                    markerfacecolor="none" if arm == "diol_dt" else color,
                    markeredgecolor=color,
                    markersize=4.5, capsize=3, elinewidth=1.0,
                )
        for axis, title, ylabel in zip(
            axes,
            ("Solution error", "Jacobian-vector product error"),
            ("Relative error (%)", "Relative $L_1$ error (%)"),
        ):
            axis.set_title(title, fontsize=font_size)
            axis.set_xlabel("Training data size ($NM$)", fontsize=font_size)
            axis.set_ylabel(ylabel, fontsize=font_size)
            axis.set_xscale("log", base=2)
            axis.set_yscale("log")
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


def _optimization_metrics_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Export predictions and SU2 values at the true-feasible selected endpoint."""
    rows = []
    for scale in SCALES:
        for arm in ("output", "diol", "diol_dt"):
            group = report["groups"][str(scale)][arm]
            selected = group["selected_candidate"]
            surrogate = {} if selected is None else selected["surrogate"]
            su2 = {} if selected is None else selected["su2"]
            if selected is not None:
                values = [float(surrogate[key]) for key in (
                    "mean_drag", "std_drag", "mean_lift", "std_lift",
                    "mean_moment_z", "std_moment_z",
                )]
                if (not all(math.isfinite(value) for value in values)
                        or any(value < 0 for value in values[1::2])):
                    raise ValueError(f"Invalid selected ensemble prediction: x{scale} {arm}")
            rows.append({
                "scale": scale, "training": arm,
                "selected_start_index": group["selected_start_index"],
                "verification_status": ("no_feasible_candidate" if selected is None
                                        else selected["verification_status"]),
                "predicted_cd": surrogate.get("mean_drag"),
                "predicted_cd_sample_std": surrogate.get("std_drag"),
                "predicted_cl": surrogate.get("mean_lift"),
                "predicted_cl_sample_std": surrogate.get("std_lift"),
                "predicted_cmz": surrogate.get("mean_moment_z"),
                "predicted_cmz_sample_std": surrogate.get("std_moment_z"),
                "su2_cd": su2.get("drag"), "su2_cl": su2.get("lift"),
                "su2_cmz": su2.get("moment_z"),
                "su2_maximum_thickness": su2.get("maximum_thickness"),
                "su2_quality_pass": su2.get("quality_pass"),
                "su2_feasible": su2.get("feasible"),
                "su2_strict_feasible": (None if selected is None
                                        else all(v >= 0 for v in su2["margins"].values())),
            })
    return rows


def _lookup(rows: list[dict[str, Any]]) -> dict[tuple[int, str], dict[str, Any]]:
    return {(row["scale"], row["training"]): row for row in rows}


def _line_panel(axis: Any, rows: dict[tuple[int, str], dict[str, Any]],
                metric: str, title: str) -> None:
    """Show all three arms over the four matched SU2-label budgets."""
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


def _plot_risk(rows: dict[tuple[int, str], dict[str, Any]], output: Path,
               *, true_selection: bool = False) -> None:
    """Plot SU2 values and surrogate predictions at the same selected design."""
    risk_multiplier = float(rows[(SCALES[0], METHODS[0])].get("risk_multiplier", 2.0))
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), constrained_layout=True)
    centers = np.arange(len(SCALES), dtype=float)
    bar_width = 0.24
    su2_count = surrogate_count = 0
    for arm, offset in (("diol", -bar_width), ("diol_dt", 0), ("output", bar_width)):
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

    axes[0].set_title("SU2 drag of true-feasible selections" if true_selection
                      else "SU2 drag of risk-selected designs")
    axes[0].set_ylabel(r"$10^3 C_D$")
    missing = "no feasible candidate" if true_selection else "not verified"
    axes[0].text(0.02, 0.98, f"Hatch = strictly SU2 infeasible; missing = {missing}",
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
                     xlabel=None, ylabel=None, xlim=x_limits, ylim=y_limits)
            axis.set_aspect("equal", adjustable="box")
        # axes[0, 0].set(title="(a) Two airfoils", xlabel="$x$", ylabel="$y$", xlim=(-0.05, 1.05), ylim=(-0.25, 0.25))
        axes[0, 0].set(title="(a) Two airfoils", xlabel=None, ylabel=None, xlim=(-0.05, 1.05), ylim=(-0.25, 0.25))
        axes[0, 0].set_aspect("equal", adjustable="box")
        axes[0, 0].legend(frameon=True, loc="upper right", fontsize=18, ncol=2)
        # axes[0, 1].set(title="(b) Surface $C_p$", xlabel="$x$", ylabel="$C_p$")
        axes[0, 1].set(title="(b) Surface $C_p$", xlabel=None, ylabel="$C_p$")
        axes[0, 1].set_box_aspect(0.5)
        axes[0, 1].invert_yaxis()
        axes[0, 1].legend(title="Solid: upper;   dashed: lower", frameon=True,
                          loc="lower right", fontsize=18, title_fontsize=18, ncol=2)
        cbar = figure.colorbar(pressure_artist, ax=axes[1, :], label=None,
                        fraction=0.035, pad=0.02)

        for ax in [*axes.flat, cbar.ax]:
            ax.tick_params(axis="both", which="both", labelsize=15)
        figure.canvas.draw()
        for text in figure.findobj(match=Text):
            text.set_fontsize(15)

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


def _artifact_child(root: Path, relative: str) -> Path:
    """Resolve a recorded raw path without accepting a path outside its run."""
    root = root.resolve()
    child = (root / relative).resolve()
    if not child.is_relative_to(root):
        raise ValueError(f"Artifact path escapes its run directory: {relative}")
    return child


def _optimization_saved_case(
    label: str, design: list[float], su2: dict[str, Any],
    root: Path, raw_relative: str, record_path: Path, start_index: int,
) -> dict[str, Any]:
    """Bind one frozen design to its independently verified surface result."""
    amplitudes = np.asarray(design, dtype=np.float64)
    if (amplitudes.shape != (38,) or not np.all(np.isfinite(amplitudes))
            or su2.get("quality_pass") is not True):
        raise ValueError(f"{label} has no quality-passing 38-D selected design")
    raw = _artifact_child(root, raw_relative)
    summary_path = raw / "summary.json"
    endpoint_path = raw / "endpoint.npz"
    summary = _read_json(summary_path)
    if (summary.get("success") is not True
            or not np.array_equal(np.asarray(summary.get("amplitudes", [])), amplitudes)):
        raise ValueError(f"{label} raw SU2 result belongs to another design")
    for saved_key, reported_key in (("drag", "drag"), ("lift", "lift"),
                                    ("moment_z", "moment_z")):
        if not math.isclose(float(summary[saved_key]), float(su2[reported_key]),
                            rel_tol=1e-9, abs_tol=1e-10):
            raise ValueError(f"{label} raw SU2 {saved_key} differs from verification")
    # Verification measures thickness from the original SU2 surface points;
    # endpoint.npz stores a 256-point canonical plot/interpolation instead.
    with np.load(endpoint_path, allow_pickle=False) as endpoint:
        geometry = np.asarray(endpoint["geometry"], dtype=np.float64)
        cp = np.asarray(endpoint["pressure"], dtype=np.float64)
    if (geometry.shape != (3, 256) or cp.shape != (2, 256)
            or not np.all(np.isfinite(geometry)) or not np.all(np.isfinite(cp))):
        raise ValueError(f"{label} has no valid saved SU2 surface/Cp")
    return {
        "label": label, "start_index": start_index, "amplitudes": amplitudes,
        "su2": su2, "geometry": geometry, "cp": cp,
        "source_record": record_path, "source_record_sha256": _sha256(record_path),
        "source_raw": raw, "source_summary_sha256": _sha256(summary_path),
        "source_endpoint_sha256": _sha256(endpoint_path),
    }


def load_report(selection_root: Path) -> dict[str, Any]:
    """Read and authenticate all 96 SU2 endpoints and their feasible winners."""
    from . import optimize_risk as core
    from .verify_all_candidates import _child, _digest, _su2_values, select_candidate

    root = Path(selection_root).resolve()
    report = core._read_json(root / "selection_report.json")
    if (report.get("status") != "complete" or report.get("candidate_count") != 96
            or report.get("group_count") != 12
            or report.get("plan_sha256") != core._sha256(root / "plan.json")):
        raise ValueError("Plotting requires a complete authenticated 96-endpoint report")
    for scale in core.SCALES:
        for arm in core.ARMS:
            group = report["groups"][str(scale)][arm]
            if group["sample_size"] != 3072 * scale or len(group["candidates"]) != 8:
                raise ValueError("Report sample sizes or endpoint counts differ")
            if len(group["candidate_files"]) != 8:
                raise ValueError("Report lacks candidate file hashes")
            for row, binding in zip(group["candidates"], group["candidate_files"], strict=True):
                path = _child(root, binding["file"])
                if core._sha256(path) != binding["sha256"] or core._read_json(path) != row:
                    raise ValueError("Report candidate differs from its committed result")
                content = {key: value for key, value in row.items() if key != "result_sha256"}
                if row.get("result_sha256") != _digest(content):
                    raise ValueError("Candidate result SHA changed")
                if row["verification_status"] == "verified":
                    if row["su2"] != _su2_values(row["su2"], row["su2"]["maximum_thickness"]):
                        raise ValueError("Candidate feasibility differs from true coefficient margins")
            selected = select_candidate(group["candidates"])
            if (group["selected_candidate"] != selected
                    or group["selected_start_index"] != (None if selected is None else selected["start_index"])
                    or group["selection_status"] != ("no_feasible_candidate" if selected is None else "selected")):
                raise ValueError("Report selection is not the true minimum feasible drag")
    return report


def _optimization_cases(
    evaluation_path: Path, optimization_root: Path, selection_root: Path,
    config_path: Path, test_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str], dict[str, Any]]:
    """Authenticate all true-SU2 selections and bind their x8 surface evidence."""
    report = load_report(selection_root)
    plan_path = selection_root / "plan.json"
    plan = _read_json(plan_path)
    plan_hash = _sha256(plan_path)
    freeze_path = optimization_root / "frozen_searches.json"
    frozen = _read_json(freeze_path)
    manifest_path = config_path.parent / "manifest.json"
    manifest = _read_json(manifest_path)
    if (manifest.get("training_layout") != "three_neighbors_without_base"
            or manifest.get("base_forward_solves") != 0):
        raise ValueError("Optimization plotting requires the no-base training experiment")
    if (plan["global_freeze_sha256"] != _sha256(freeze_path)
            or plan["searches"] != frozen["searches"]
            or plan["manifest_sha256"] != _sha256(manifest_path)
            or frozen["run_manifest_sha256"] != plan["manifest_sha256"]
            or frozen["strategy"] != "mean_std" or frozen["risk_multiplier"] != 3
            or plan["physical_bound"] != .0025
            or plan["physical_margin_tolerance"] != 1e-4):
        raise ValueError("Selection plan differs from the frozen no-base small-box searches")
    evaluation = _read_json(evaluation_path)
    config_hash, test_hash = _sha256(config_path), _sha256(test_path)
    if (evaluation["test_sha256"] != test_hash
            or manifest["splits"]["test"]["sha256"] != test_hash):
        raise ValueError("Optimization evaluation and baseline use different test archives")
    cases = []
    for scale in SCALES:
        for arm in ("output", "diol", "diol_dt"):
            group = report["groups"][str(scale)][arm]
            binding = frozen["searches"][str(scale)][arm]
            search_path = optimization_root / f"x{scale}" / arm / "search.json"
            search_hash = _sha256(search_path)
            if (search_hash != binding["search_sha256"]
                    or group["source_search_sha256"] != search_hash):
                raise ValueError(f"Selected group differs from frozen search: x{scale} {arm}")
            search = _read_json(search_path)
            fingerprint = search["fingerprint"]
            evaluated = evaluation["groups"][str(scale)][arm]
            if (fingerprint["config_sha256"] != config_hash
                    or fingerprint["heldout_sha256"]["test"] != test_hash
                    or fingerprint["run_manifest_sha256"] != plan["manifest_sha256"]
                    or fingerprint["checkpoint_sha256"] != evaluated["member_checkpoint_sha256"]
                    or evaluated["test_sha256"] != test_hash
                    or fingerprint["physical_bounds"] != [-.0025, .0025]
                    or fingerprint["risk_multiplier"] != 3
                    or search["su2_calls_during_search"] != 0
                    or len(search["records"]) != 8):
                raise ValueError(f"Selected group belongs to different experiment inputs: x{scale} {arm}")
            for index, (candidate, record) in enumerate(zip(
                group["candidates"], search["records"], strict=True
            )):
                expected = {
                    "scale": scale, "arm": arm, "start_index": index,
                    "plan_sha256": plan_hash, "source_search_sha256": search_hash,
                    "physical_design_variables": record["physical_design_variables"],
                }
                if (candidate["fingerprint"] != expected or record["start_index"] != index
                        or candidate["start_index"] != index
                        or any(candidate[key] != record[key] for key in (
                            "physical_design_variables", "surrogate", "optimizer"
                        ))):
                    raise ValueError(f"Candidate differs from frozen endpoint: x{scale} {arm} #{index}")
            selected = group["selected_candidate"]
            if scale != 8 or selected is None:
                continue
            # Check every saved raw-file hash before reusing the selected surface.
            raw = _artifact_child(selection_root, selected["raw_path"])
            evidence = selected["evidence"]
            required = [raw / name for name in ("candidate_input.json", "summary.json", "endpoint.npz")]
            if (not all(path.relative_to(selection_root.resolve()).as_posix() in evidence
                        for path in required)
                    or any(_sha256(_artifact_child(selection_root, relative)) != digest
                           for relative, digest in evidence.items())
                    or _read_json(raw / "candidate_input.json") != selected["fingerprint"]):
                raise ValueError(f"Selected raw SU2 evidence changed: x8 {arm}")
            record_path = _artifact_child(selection_root, next(
                item["file"] for item in group["candidate_files"]
                if item["file"].endswith(f"/start_{selected['start_index']:02d}/result.json")
            ))
            case = _optimization_saved_case(
                STYLE[arm]["label"], selected["physical_design_variables"], selected["su2"],
                selection_root, selected["raw_path"], record_path, selected["start_index"],
            )
            case["assets_sha256"] = plan["assets_sha256"]
            cases.append(case)
    return cases, plan, {
        "risk_freeze_sha256": _sha256(freeze_path),
        "selection_plan_sha256": plan_hash,
        "selection_report_sha256": _sha256(selection_root / "selection_report.json"),
        "evaluation_sha256": _sha256(evaluation_path),
        "manifest_sha256": _sha256(manifest_path),
    }, report


def _optimization_reference_case(
    reference_root: Path, config_path: Path,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Read the true feasible small-box winner from eight direct SU2 searches."""
    from .optimize_risk import _physical_margins, _is_feasible, _select_reference_record

    reference_root, config_path = Path(reference_root).resolve(), Path(config_path)
    plan_path = reference_root / "reference_plan.json"
    report_path = reference_root / "reference_report.json"
    best_path = reference_root / "box_0.0025" / "best_design.json"
    plan, report, best = map(_read_json, (plan_path, report_path, best_path))
    plan_hash = _sha256(plan_path)
    config_source = reference_root / "source_config.input.json"
    if not config_source.is_file():
        config_source = reference_root.parent / "config.input.json"
    if _sha256(config_source) != plan["source"]["config_sha256"]:
        raise ValueError("SU2 reference source config differs from its frozen plan")

    def physical_config(config: dict[str, Any]) -> dict[str, Any]:
        # Dataset/architecture settings do not define a direct aerodynamic search.
        su2 = {key: value for key, value in config["su2"].items()
               if key not in {"template", "mesh", "binary_dir", "threads",
                              "cleanup_successful_endpoint_meshes"}}
        su2["dataset_only_overrides"] = {
            key: value for key, value in su2.get("dataset_only_overrides", {}).items()
            if key != "OUTPUT_FILES"
        }
        return {"su2": su2, "shape": config["shape"],
                "optimization": {key: value for key, value in config["optimization"].items()
                                 if key != "su2_python"}}

    config = _read_json(config_path)
    if physical_config(_read_json(config_source)) != physical_config(config):
        raise ValueError("SU2 reference and current experiment use different physical settings")
    box = report["boxes"]["box_0.0025"]
    if (plan["kind"] != "direct_su2_reference_not_fno_risk_optimization"
            or plan["objective"] != "minimize deterministic SU2 CD"
            or [-.0025, .0025] not in plan["physical_bounds"]
            or plan["constraints"] != config["optimization"]["constraints"]
            or plan["feasibility_tolerance"] != 1e-4
            or report["plan_sha256"] != plan_hash or best["plan_sha256"] != plan_hash
            or box["bounds"] != [-.0025, .0025]
            or best["physical_bounds"] != [-.0025, .0025]
            or box["best_design_sha256"] != _sha256(best_path)
            or box["best"] != best or best["no_feasible_design"] is not False
            or len(box["results"]) != 8):
        raise ValueError("SU2 reference is not the authenticated feasible small-box result")
    starts = np.asarray(plan["shared_physical_starts"], dtype=float)
    if starts.shape != (8, 38) or not np.all(np.isfinite(starts)):
        raise ValueError("SU2 reference must contain eight finite 38-D starting points")
    rows = []
    for index, binding in enumerate(sorted(box["results"], key=lambda row: row["start_index"])):
        directory = reference_root / "box_0.0025" / f"start_{index:02d}"
        result_path, optimizer_path = directory / "result.json", directory / "optimizer.json"
        result, optimized = map(_read_json, (result_path, optimizer_path))
        design = np.asarray(result["physical_design_variables"], dtype=float)
        if (binding["start_index"] != index
                or binding["result_sha256"] != _sha256(result_path)
                or result["optimizer_sha256"] != _sha256(optimizer_path)
                or result["plan_sha256"] != plan_hash or optimized["plan_sha256"] != plan_hash
                or result["start_index"] != index
                or result["physical_bound"] != .0025 or optimized["physical_bound"] != .0025
                or result["physical_design_variables"] != optimized["physical_design_variables"]
                or result["optimizer"] != optimized["optimizer"]
                or not np.array_equal(np.asarray(result["initial_physical_design_variables"]), starts[index])
                or result["initial_physical_design_variables"] != optimized["initial_physical_design_variables"]
                or design.shape != (38,) or not np.all(np.isfinite(design))
                or np.max(np.abs(design)) > .0025 + 1e-12):
            raise ValueError(f"SU2 reference start {index} differs from its small-box records")
        values = result["su2"]
        if result["verification_status"] == "verified" and values.get("quality_pass") is True:
            limits = config["optimization"]["constraints"]
            numbers = [values[key] for key in ("drag", "lift", "moment_z", "maximum_thickness", "residual_log10")]
            margins = _physical_margins(
                lift=values["lift"], moment_z=values["moment_z"], maximum_thickness=values["maximum_thickness"],
                lift_min=limits["CL_min"], moment_min=limits["CMz_min"],
                maximum_thickness_min=limits["maximum_thickness_over_chord_min"],
            )
            if (not all(math.isfinite(float(value)) for value in numbers)
                    or values["residual_log10"] > config["su2"]["dataset_acceptance_residual_log10"]
                    or values["feasible"] != _is_feasible(margins)):
                raise ValueError(f"SU2 reference start {index} has inconsistent physical feasibility")
        rows.append(result)
    selected_index = _select_reference_record(rows)
    if selected_index is None or selected_index != best["start_index"]:
        raise ValueError("SU2 reference winner is not the minimum true feasible drag among eight starts")
    selected = rows[selected_index]
    selected_path = reference_root / "box_0.0025" / f"start_{selected_index:02d}" / "result.json"
    if (best["result_sha256"] != _sha256(selected_path)
            or best["physical_design_variables"] != selected["physical_design_variables"]
            or best["su2"] != selected["su2"]):
        raise ValueError("SU2 best design differs from its independently verified result")
    case = _optimization_saved_case(
        "SU2", selected["physical_design_variables"], selected["su2"], reference_root,
        selected["raw_path"], selected_path, selected_index,
    )
    case["assets_sha256"] = plan["source"]["assets_sha256"]
    case["optimizer"] = selected["optimizer"]
    return case, {"reference_plan_sha256": plan_hash,
                  "reference_report_sha256": _sha256(report_path),
                  "reference_best_design_sha256": _sha256(best_path),
                  "reference_config_sha256": _sha256(config_source)}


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


def optimization(
    evaluation_path: Path = DEFAULT_EVALUATION,
    optimization_root: Path = DEFAULT_OPTIMIZATION_ROOT,
    selection_root: Path = DEFAULT_SELECTION_ROOT,
    config_path: Path = DEFAULT_SU2_CONFIG,
    output_dir: Path = DEFAULT_OUTPUT,
    test_path: Path | None = None,
    reference_root: Path = DEFAULT_REFERENCE_ROOT,
) -> dict[str, Path]:
    """Compare the direct-SU2 small-box best and x8 DIOL-DT in 2x2 panels."""
    evaluation_path, optimization_root, selection_root, config_path, output_dir = map(
        Path, (evaluation_path, optimization_root, selection_root, config_path, output_dir)
    )
    test_path = Path(test_path) if test_path is not None else config_path.with_name("test.npz")
    cases, plan, source_hashes, report = _optimization_cases(
        evaluation_path, optimization_root, selection_root, config_path, test_path
    )
    direct_case, reference_hashes = _optimization_reference_case(reference_root, config_path)
    metrics_rows = _optimization_metrics_rows(report)
    config_hash = _sha256(config_path)
    baseline_hash = _sha256(test_path)
    with np.load(test_path, allow_pickle=False) as test_data:
        baseline = np.asarray(test_data["baseline_geometry"], dtype=np.float64)
    if baseline.shape != (3, 256) or not np.all(np.isfinite(baseline)):
        raise ValueError("NACA0012 baseline must be finite geometry with shape (3, 256)")
    config = _read_json(config_path)
    config["su2"].setdefault("dataset_only_overrides", {})["OUTPUT_FILES"] = (
        "(SURFACE_CSV, PARAVIEW_ASCII)"
    )
    config["su2"]["cleanup_successful_endpoint_meshes"] = False
    runner = SU2EndpointRunner(config, PROJECT_ROOT)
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
    cache_key = hashlib.sha256(json.dumps({
        **provenance,
        "records": [case["source_record_sha256"] for case in cases],
    }, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    cache_root = optimization_root.parent / "optimization_visualization" / cache_key
    # DIOL-DT keeps its existing authenticated cache; the direct reference has its own provenance.
    reference_provenance = {**provenance, **reference_hashes}
    reference_key = hashlib.sha256(json.dumps({
        **reference_provenance, "records": [direct_case["source_record_sha256"]],
    }, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    reference_cache = optimization_root.parent / "optimization_visualization" / reference_key
    displayed_methods = ("su2", "diol_dt")
    display_style = {"su2": {"label": "SU2", "color": "C1"},
                     "diol_dt": {"label": "DIOL-FNO", "color": "C0"}}
    cases = [direct_case, *[case for case in cases if case["label"] == STYLE["diol_dt"]["label"]]]
    for case in cases:
        volume, differences = _optimization_volume_case(
            runner, case, reference_cache if case["label"] == "SU2" else cache_root,
            reference_provenance if case["label"] == "SU2" else provenance,
        )
        case["volume_path"] = volume
        case["volume_sha256"] = _sha256(volume)
        case["replay_difference"] = differences
        case["flow_points"], case["flow_triangles"], case["flow_pressure"] = (
            _read_ascii_vtk_pressure(volume)
        )

    x_limits, y_limits = (-0.2, 1.2), (-0.35, 0.35)
    visible_pressure = []
    for case in cases:
        xy = case["flow_points"]
        visible = ((xy[:, 0] >= x_limits[0]) & (xy[:, 0] <= x_limits[1])
                   & (xy[:, 1] >= y_limits[0]) & (xy[:, 1] <= y_limits[1]))
        if not np.any(visible):
            raise ValueError(f"SU2 pressure misses the airfoil viewport: {case['label']}")
        visible_pressure.append(case["flow_pressure"][visible])
    minimum = min((float(np.min(values)) for values in visible_pressure), default=0.)
    maximum = max((float(np.max(values)) for values in visible_pressure), default=1.)
    if minimum == maximum:
        maximum = minimum + np.finfo(float).eps

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "NACA_optimization"
    outputs = {"png": stem.with_suffix(".png"),
               "svg": stem.with_suffix(".svg"),
               "metadata": stem.with_suffix(".json"),
               "csv": stem.with_name("NACA_optimization_metrics.csv"),
               "displayed_csv": stem.with_name("NACA_optimization_displayed_metrics.csv")}
    figure, axes = plt.subplots(2, 2, figsize=(12.8, 7.4), constrained_layout=True)
    try:
        baseline_x = baseline[2]
        axes[0, 0].plot(baseline_x, baseline[0], linestyle="--", color="0.6", linewidth=1.7,
                        label="NACA0012")
        axes[0, 0].plot(baseline_x, baseline[1], linestyle="--", color="0.6", linewidth=1.7)
        for case in cases:
            style = display_style["su2" if case["label"] == "SU2" else "diol_dt"]
            color, label = style["color"], style["label"]
            geometry = case["geometry"]
            x = geometry[2]
            axes[0, 0].plot(x, geometry[0], linestyle="--", color=color, linewidth=1.7, label=label)
            axes[0, 0].plot(x, geometry[1], linestyle="--", color=color, linewidth=1.7)
            axes[0, 1].plot(x, case["cp"][0], color=color, linewidth=1.5, label=label)
            axes[0, 1].plot(x, case["cp"][1], color=color, linewidth=1.5, linestyle="--")
        axes[0, 0].set(title="(a) Optimized airfoils", xlabel=None, ylabel=None,
                       xlim=(-0.05, 1.05), ylim=(-0.25, 0.25))
        axes[0, 0].set_aspect("equal", adjustable="box")
        axes[0, 0].legend(frameon=True, loc="upper right", fontsize=15, ncol=2)
        axes[0, 1].set(title="(b) Surface $C_p$", xlabel=None, ylabel="$C_p$")
        axes[0, 1].set_box_aspect(0.5)
        axes[0, 1].invert_yaxis()
        if cases:
            axes[0, 1].legend(title="Solid: upper;   dashed: lower", frameon=True,
                              loc="lower right", fontsize=15, title_fontsize=15, ncol=2)
        pressure_axes = list(axes[1, :])
        pressure_artist = None
        by_label = {case["label"]: case for case in cases}
        for index, (arm, axis) in enumerate(zip(displayed_methods, pressure_axes)):
            label = display_style[arm]["label"]
            title = f"({chr(99 + index)}) Pressure: {label}"
            case = by_label.get("SU2" if arm == "su2" else STYLE[arm]["label"])
            if case is None:
                axis.set_title(title)
                axis.text(.5, .5, "No feasible candidate", ha="center", va="center", transform=axis.transAxes)
                axis.set_axis_off()
                continue
            xy = case["flow_points"]
            grid = mtri.Triangulation(xy[:, 0], xy[:, 1], case["flow_triangles"])
            pressure_artist = axis.tripcolor(
                grid, case["flow_pressure"], shading="gouraud", cmap="viridis",
                vmin=minimum, vmax=maximum, rasterized=True,
            )
            geometry = case["geometry"]
            x = geometry[2]
            axis.fill_between(x, geometry[1], geometry[0], color="white", zorder=3)
            axis.plot(x, geometry[0], color="black", linewidth=0.8, zorder=4)
            axis.plot(x, geometry[1], color="black", linewidth=0.8, zorder=4)
            axis.set(title=title, xlabel=None, ylabel=None,
                     xlim=x_limits, ylim=y_limits)
            axis.set_aspect("equal", adjustable="box")
        if pressure_artist is not None:
            figure.colorbar(pressure_artist, ax=pressure_axes, label=None,
                            fraction=0.035, pad=0.02)
        for axis in figure.axes:
            axis.tick_params(axis="both", which="both", labelsize=15)
        figure.canvas.draw()
        for text in figure.findobj(match=Text):
            text.set_fontsize(15)
        figure.savefig(outputs["png"], dpi=250)
        figure.savefig(outputs["svg"])
    finally:
        plt.close(figure)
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
        "displayed_methods": list(displayed_methods),
        "display_labels": {arm: display_style[arm]["label"] for arm in displayed_methods},
        "selection_rule": plan["selection"],
        "direct_reference": {"root": str(Path(reference_root).resolve()), "physical_bound": .0025,
                             "selection": "minimum true feasible CD among eight direct SU2 starts",
                             "optimizer": direct_case["optimizer"], "training_samples": None},
        "selected_groups": {arm: report["groups"]["8"][arm]["selection_status"] for arm in METHODS},
        "config_sha256": config_hash, "assets_sha256": assets,
        "baseline": {"label": "NACA0012", "source": str(test_path),
                     "source_sha256": baseline_hash},
        "pressure_color_limits": [minimum, maximum],
        "pressure_normalization": "SU2 FREESTREAM_PRESS_EQ_ONE (p_inf = 1)",
        "pressure_viewport": {"x": x_limits, "y": y_limits},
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


def _optimization_training_pool(root: Path, manifest: dict[str, Any], method: str) -> dict[str, Any]:
    """Load scalar labels and designs, excluding bases and held-out samples."""
    independent = method == "output"
    split = manifest["splits"]["fno_train" if independent else "train"]
    archive = root / ("fno_train.npz" if independent else "train.npz")
    archive_hash = _sha256(archive)
    if archive_hash != split["sha256"]:
        raise ValueError(f"Training archive differs from manifest: {archive}")
    with np.load(archive, allow_pickle=False) as saved:
        candidates = np.asarray(saved["candidate_indices"])
        count = int(split["points" if independent else "triples"])
        if (candidates.shape != (count,) or not np.issubdtype(candidates.dtype, np.integer)
                or np.any(candidates < 0) or np.any(np.diff(candidates) <= 0)):
            raise ValueError(f"Invalid accepted training candidate indices: {archive}")
        if independent:
            arrays = {key: np.asarray(saved[field], dtype=np.float64) for key, field in (
                ("amplitude", "amplitude"), ("drag", "drag"), ("lift", "lift"),
                ("residual", "residual_log10"))}
            endpoints = np.full(count, "point")
            row_indices = np.arange(count)
            raw_roots = [root / "raw" / "fno_train"] * count
        else:
            if str(saved["training_layout"].item()) != "three_neighbors_without_base":
                raise ValueError("Training-data optimization requires three neighbors without base")
            suffixes = ("center", "minus", "plus")
            arrays = {key: np.stack([saved[f"{key}_{suffix}"] for suffix in suffixes], axis=1)
                      .reshape((-1, 38) if key == "amplitude" else (-1,))
                      for key in ("amplitude", "drag", "lift", "residual", "moment")}
            endpoints = np.tile(suffixes, count)
            row_indices = np.repeat(np.arange(count), 3)
            candidates = np.repeat(candidates, 3)
            raw_roots = []
            for shard in manifest["shards"]:
                shard_root = _artifact_child(root, shard["file"]).parent / "raw" / "train"
                raw_roots.extend([shard_root] * (3 * int(shard["triples"])))
            if len(raw_roots) != count * 3:
                raise ValueError("Training shard row counts differ from the merged archive")
            count *= 3
    if (arrays["amplitude"].shape != (count, 38)
            or any(values.shape != (count,) for key, values in arrays.items() if key != "amplitude")
            or any(not np.isfinite(values).all() for values in arrays.values())):
        raise ValueError(f"Invalid finite training labels or 38-dimensional designs: {archive}")
    return {**arrays, "pool": "FNO" if independent else "DIOL-DT", "method": method,
            "candidate_indices": candidates, "row_indices": row_indices,
            "endpoints": endpoints, "raw_roots": raw_roots,
            "archive": str(archive), "archive_sha256": archive_hash}


def _optimization_training_minimum(
    pool: dict[str, Any], constraints: dict[str, float], residual_limit: float,
    design_bound: float | None,
) -> dict[str, Any]:
    """Check candidates in true-CD order; the first feasible one is the minimum."""
    from .optimize_risk import _su2_surface_maximum_thickness
    from .verify_all_candidates import TOLERANCE

    count = len(pool["drag"])
    maximum_amplitudes = np.max(np.abs(pool["amplitude"]), axis=1)
    considered = (np.ones(count, dtype=bool) if design_bound is None
                  else maximum_amplitudes <= design_bound + 1e-12)
    if np.any(pool["residual"] > residual_limit):
        raise ValueError(f"{pool['pool']} archive contains labels failing the SU2 residual limit")
    result = {
        "pool": pool["pool"], "sample_count": count,
        "considered_count": int(considered.sum()), "selection_status": "no_feasible_candidate",
        "source_method": None, "row_index": None, "candidate_index": None, "endpoint": None,
        "drag": None, "lift": None, "moment_z": None, "maximum_thickness": None,
        "strict_feasible": None, "maximum_absolute_amplitude": None,
        "within_optimization_box": None, "source_summary": None, "source_surface": None,
        "checked_candidates": 0, "physical_design_variables": None, "source_sha256": {},
    }
    eligible = np.flatnonzero(considered & (pool["lift"] >= constraints["CL_min"] - TOLERANCE))
    # Stable ordering also fixes ties by accepted row and neighbor order.
    ordered = eligible[np.argsort(pool["drag"][eligible], kind="stable")]
    for index in ordered:
        candidate = int(pool["candidate_indices"][index])
        endpoint = str(pool["endpoints"][index])
        raw = pool["raw_roots"][index]
        raw = (raw / f"point_{candidate:05d}" if pool["method"] == "output"
               else raw / f"triple_{candidate:05d}" / endpoint)
        summary_path = raw / "summary.json"
        summary = _read_json(summary_path)
        result["checked_candidates"] += 1
        if (summary.get("success") is not True
                or not np.array_equal(np.asarray(summary.get("amplitudes", [])), pool["amplitude"][index])
                or any(not math.isclose(float(summary[key]), float(pool[field][index]),
                                        rel_tol=1e-10, abs_tol=1e-12)
                       for key, field in (("drag", "drag"), ("lift", "lift"), ("residual_log10", "residual")))):
            raise ValueError(f"Raw SU2 summary differs from training label: {summary_path}")
        moment = float(summary["moment_z"])
        if not math.isfinite(moment):
            raise ValueError(f"Nonfinite training moment: {summary_path}")
        if "moment" in pool and not math.isclose(moment, float(pool["moment"][index]),
                                                 rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"Raw SU2 moment differs from training label: {summary_path}")
        if moment < constraints["CMz_min"] - TOLERANCE:
            continue
        # The archive/summary thickness uses only 256 interpolation points.
        # Use the same 8192-point SU2 surface rule as optimization verification.
        thickness = _su2_surface_maximum_thickness(raw)
        if not math.isfinite(thickness):
            raise ValueError(f"Nonfinite training surface thickness: {raw}")
        margins = {
            "lift": float(pool["lift"][index]) - constraints["CL_min"],
            "moment_z": moment - constraints["CMz_min"],
            "maximum_thickness": thickness - constraints["maximum_thickness_over_chord_min"],
        }
        if min(margins.values()) < -TOLERANCE:
            continue
        surface_path = raw / "surface_flow.csv"
        result.update({
            "selection_status": "selected", "source_method": pool["pool"],
            "row_index": int(pool["row_indices"][index]), "candidate_index": candidate,
            "endpoint": endpoint, "drag": float(pool["drag"][index]),
            "lift": float(pool["lift"][index]), "moment_z": moment,
            "maximum_thickness": thickness, "strict_feasible": min(margins.values()) >= 0,
            "maximum_absolute_amplitude": float(maximum_amplitudes[index]),
            "within_optimization_box": bool(maximum_amplitudes[index] <= .0025 + 1e-12),
            "source_summary": str(summary_path), "source_surface": str(surface_path),
            "physical_design_variables": pool["amplitude"][index].tolist(),
            "source_sha256": {str(path): _sha256(path) for path in (summary_path, surface_path)},
        })
        break
    return result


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


def render_plots(evaluation_path: Path = DEFAULT_EVALUATION,
                 optimization_root: Path = DEFAULT_OPTIMIZATION_ROOT,
                 output_dir: Path = DEFAULT_OUTPUT,
                 selection_root: Path | None = None) -> dict[str, Path]:
    """Validate inputs, then write five PNGs and two ordered CSV tables."""
    accuracy_rows = _accuracy_rows(evaluation_path)
    cohort = Path(optimization_root).parent
    selection_root = Path(selection_root) if selection_root is not None else cohort / "selection_all_candidates_su2"
    true_selection = (selection_root / "selection_report.json").is_file()
    if true_selection:
        _, _, _, report = _optimization_cases(
            Path(evaluation_path), Path(optimization_root), selection_root,
            cohort / "config.input.json", cohort / "test.npz",
        )
        risk_rows = []
        for row in _optimization_metrics_rows(report):
            mean, spread = row["predicted_cd"], row["predicted_cd_sample_std"]
            risk_rows.append({
                "scale": row["scale"], "training": row["training"], "risk_multiplier": 3,
                "verification_status": row["verification_status"],
                "selected_start_index": row["selected_start_index"],
                "surrogate_mean_drag": mean, "surrogate_std_drag": spread,
                "surrogate_risk_drag": None if mean is None else mean + 3 * spread,
                "su2_drag": row["su2_cd"], "su2_lift": row["su2_cl"],
                "su2_moment_z": row["su2_cmz"],
                **{key: row[key] for key in ("su2_maximum_thickness", "su2_feasible",
                                            "su2_strict_feasible", "su2_quality_pass")},
            })
    elif Path(optimization_root).resolve() == DEFAULT_OPTIMIZATION_ROOT.resolve():
        raise ValueError("Current experiment requires selection_all_candidates_su2/selection_report.json")
    else:
        # Explicit historical directories retain their original single-endpoint semantics.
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
    _plot_risk(risk, outputs["risk_plot"], true_selection=true_selection)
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
                      help="Compare the direct-SU2 small-box best with x8 DIOL-DT, Cp and pressure in 2x2 panels")
    mode.add_argument("--optimization-data", "--optimization_data", action="store_true",
                      help="Find minimum true feasible CD in all FNO and DIOL-DT training labels without new SU2 solves")
    parser.add_argument("--data-root", type=Path, default=RUN_ROOT,
                        help="Cohort containing train.npz and fno_train.npz for --optimization-data")
    parser.add_argument("--design-bound", type=float, default=None,
                        help="Optional absolute bound on all 38 parameters for --optimization-data; default uses all training designs")
    parser.add_argument("--test-npz", type=Path, default=DEFAULT_TEST,
                        help="Held-out test archive used by --visualization_sample and for --test_error hash verification")
    parser.add_argument("--su2-config", type=Path, default=DEFAULT_SU2_CONFIG,
                        help="Original data-generation config with SU2 assets for --visualization_sample or --optimization")
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--optimization-root", type=Path, default=DEFAULT_OPTIMIZATION_ROOT)
    parser.add_argument("--selection-root", type=Path, default=DEFAULT_SELECTION_ROOT,
                        help="Verified all-endpoint selection report used by --optimization")
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT,
                        help="Direct-SU2 eight-start reference containing the box_0.0025 best design")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        if args.visualization_sample:
            outputs = visualization_sample(args.test_npz, args.su2_config, args.output_dir)
        elif args.test_error:
            outputs = test_error(args.evaluation, args.training_root, args.test_npz,
                                 args.output_dir)
        elif args.optimization:
            outputs = optimization(args.evaluation, args.optimization_root,
                                   args.selection_root, args.su2_config, args.output_dir,
                                   args.test_npz, args.reference_root)
        elif args.optimization_data:
            outputs = optimization_data(args.data_root, args.output_dir, args.design_bound)
        else:
            outputs = render_plots(args.evaluation, args.optimization_root, args.output_dir,
                                   args.selection_root)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Cannot plot NACA run: {error}\n")
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
