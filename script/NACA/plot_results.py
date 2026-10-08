"""Plot the current NACA run's ensemble accuracy and frozen risk search.

The input JSON files are produced by evaluate_ensembles and optimize_risk.
This command reads those records offline; it never runs a model or SU2.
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
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = PROJECT_ROOT / "data" / "NACA" / "data"
DEFAULT_EVALUATION = RUN_ROOT / "ensemble_metrics.json"
DEFAULT_OPTIMIZATION_ROOT = RUN_ROOT / "optimization_risk_8starts_3sigma"
DEFAULT_OUTPUT = RUN_ROOT.parent / "figures"
SCALES = (1, 2, 4, 8)
METHODS = ("diol", "output")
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


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--optimization-root", type=Path, default=DEFAULT_OPTIMIZATION_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        outputs = render_plots(args.evaluation, args.optimization_root, args.output_dir)
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.exit(2, f"Cannot plot NACA run: {error}\n")
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
