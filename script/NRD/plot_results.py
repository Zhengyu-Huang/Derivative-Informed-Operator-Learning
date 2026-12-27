"""Plot NRD results in the selected dataset's figures directory.

Only --visualization-sample performs a forward solve. Use --seed 123 for
the manuscript sample. --test-errors reads per-model test means, including
DIOL-only sweeps with a shared FNO baseline. --inversion reads saved MAP
results and ensemble member predictions.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile

_mpl_cache = Path(tempfile.gettempdir()) / "dino-nrd-matplotlib"
_mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects, ticker, tri
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "script.NRD"

from .data_utility import (
    PAPER_SCALES as DEFAULT_SCALES,
    read_json as _read_json,
    DEFAULT_CONFIG, DEFAULT_DATA, SUPPORTED_SCALES, atomic_write_json, canonical_hash,
    dataset_arms, file_sha256, GaussianFEMPrior, load_config, load_npz, make_solver,
    normalize_scale, normalize_scales, observation_matrix, resolve_data_dir, saved_path,
    scale_label, sensor_coordinates,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = DEFAULT_DATA / "figures"
DEFAULT_RESULTS = DEFAULT_DATA / "optimize_risk_newton_cg_8starts"
DEFAULT_SURROGATE = DEFAULT_DATA / "optimization_map_8starts"
VISUALIZATION_STREAM = 50  # Independent of training, held-out data, and noise.


def _draw_panel(figure, axes, triangulation, values, title, *, cax=None,
                contours=True, title_size=15, colorbar_ticks=None, color_limits=None,
                show_colorbar=True, colorbar_axes=None, title_pad=13):
    values = np.asarray(values).ravel()
    low, high = ((float(values.min()), float(values.max())) if color_limits is None
                 else color_limits)
    if low == high:
        low, high = low - 0.5, high + 0.5
    levels = np.linspace(low, high, 65)
    # Include flat regions exactly at either endpoint (notably the +2 square).
    levels[0] = np.nextafter(low, -np.inf)
    levels[-1] = np.nextafter(high, np.inf)
    filled = axes.tricontourf(triangulation, values, levels=levels, cmap="viridis")
    if contours and np.ptp(values) > 0:
        axes.tricontour(triangulation, values, levels=np.linspace(low, high, 25)[1:-1],
                        colors="white", linewidths=0.28, alpha=0.38)
    axes.set(xlim=(0., 1.), ylim=(0., 1.), aspect="equal")
    axes.set_axis_off()
    axes.set_title(title, fontsize=title_size, pad=title_pad)
    if show_colorbar:
        shared = colorbar_axes is not None
        colorbar = figure.colorbar(filled, ax=colorbar_axes if shared else axes, cax=cax,
                                  fraction=0.02 if shared else 0.046,
                                  pad=0.015 if shared else 0.035,
                                  ticks=(ticker.MaxNLocator(nbins=5) if colorbar_ticks is None
                                         else colorbar_ticks))
        colorbar.ax.tick_params(labelsize=15, width=0.5, length=3)
        colorbar.outline.set_linewidth(0.5)
        colorbar.formatter = ticker.ScalarFormatter(useOffset=False)
        colorbar.update_ticks()


def visualization_sample(config, output_dir=DEFAULT_OUTPUT, *, seed=None, sample_id=0, dpi=250):
    """Draw one full Gaussian parameter field, solve once, and save PNG/SVG/JSON.

    Hollow circles indicate noiseless point-evaluation locations, as in Figure 3;
    this visualization does not construct the separate inclusion inverse truth.
    """
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi must be a positive integer")
    seed = config["seed"] if seed is None else seed
    solver = make_solver(config)
    prior = GaussianFEMPrior(solver, config)
    parameter = prior.sample(seed, VISUALIZATION_STREAM, sample_id)
    state, quality = solver.solve(parameter)
    coordinates = solver.coordinates
    source = solver.forcing(coordinates[:, 0], coordinates[:, 1]).reshape(parameter.shape)
    sensors = sensor_coordinates(config)
    H = observation_matrix(solver.nodes, sensors)
    observations = H @ state.ravel()
    triangulation = tri.Triangulation(coordinates[:, 0], coordinates[:, 1],
                                     triangles=solver.triangles)

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "NRD_visualization_sample"
    files = {extension: str(stem.with_suffix("." + extension))
             for extension in ("png", "svg", "json")}
    with plt.rc_context({"font.family": "DejaVu Sans",
                         "mathtext.fontset": "dejavusans", "text.usetex": False,
                         "svg.fonttype": "none", "figure.facecolor": "white"}):
        figure, axes = plt.subplots(1, 3, figsize=(12, 4.0), layout="constrained")
        try:
            for ax, values, title in zip(axes, (source, parameter, state),
                                        (r"Source term ($f$)", r"Log-diffusivity field ($a$)",
                                         r"PDE solution ($u$)")):
                _draw_panel(figure, ax, triangulation, values, title)
            markers = axes[2].scatter(sensors[:, 0], sensors[:, 1], s=13,
                                      facecolors="none", edgecolors="white",
                                      linewidths=0.75, zorder=5)
            markers.set_path_effects([patheffects.Stroke(linewidth=1.3, foreground=(0, 0, 0, 0.35)),
                                      patheffects.Normal()])
            figure.savefig(files["png"], dpi=dpi, facecolor="white")
            figure.savefig(files["svg"], facecolor="white")
        finally:
            plt.close(figure)

    metadata = {
        "kind": "NRD_prior_sample_visualization", "seed": seed,
        "stream": VISUALIZATION_STREAM, "sample_id": sample_id,
        "nodes_per_axis": len(solver.nodes), "parameter_dimension": prior.dimension,
        "observation_count": len(sensors), "observation_coordinates": sensors.tolist(),
        "clean_observations": observations.tolist(),
        "observation_markers": "locations_only_no_observation_noise_added",
        "config_hash": canonical_hash(config), "config": config,
        "solver_quality": quality, "files": files,
        "ranges": {name: [float(values.min()), float(values.max())]
                   for name, values in (("source", source), ("log_diffusivity", parameter), ("state", state))},
    }
    atomic_write_json(files["json"], metadata)
    return metadata


def _check_surrogate_reference(protocol, results_dir):
    """Prevent comparing MAP fields generated from another inverse experiment."""
    root = Path(results_dir).resolve()
    for name, key in (("report.json", "pde_report_sha256"),
                      ("protocol.json", "pde_protocol_sha256"), ("map.npz", "pde_map_sha256")):
        if file_sha256(root / name) != protocol["reference"].get(key):
            raise ValueError(f"Surrogate candidates use a different PDE reference: {root / name}")


def _write_csv(path, rows):
    if not rows:
        return None
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def ensemble_inversion(results_dir=DEFAULT_RESULTS, output_dir=None, *,
                       surrogate_results_dir=None, member_predictions_dir=None,
                       additional_surrogate_results_dirs=(), scales=DEFAULT_SCALES, scale=2, dpi=250):
    """Plot one ensemble MAP scale and tabulate all requested frozen scales.

    The surrogate-mean and true-PDE objectives at each ensemble MAP use the same
    input and prior. All arrays are read from authenticated saved results; the
    member prediction export binds the cohorts and checks the saved mean only.
    """
    from .optimize_risk import SEEDS, read_frozen_candidates, read_true_validation, read_member_predictions
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi must be a positive integer")
    scale, scales = normalize_scale(scale), normalize_scales(scales)
    if scale not in scales:
        raise ValueError("The plotted --scale must be included in --scales")
    reference = Path(results_dir).resolve()
    run_root = reference.parent
    output = Path(output_dir or run_root / "figures").resolve()
    primary = Path(surrogate_results_dir or run_root / "optimization_map_8starts").resolve()
    predictions = Path(member_predictions_dir or run_root / "member_predictions_at_ensemble_map").resolve()
    prediction_protocol, prediction_report = read_member_predictions(predictions)
    specification = prediction_protocol["specification"]
    expected = {f"x{scale_label(value)}/{arm}" for value in scales for arm in ("output", "diol")}
    if (prediction_report.get("status") != "complete" or specification.get("member_count") != 5
            or specification.get("input_kind") != "selected_ensemble_MAP_same_input"
            or not expected.issubset(prediction_report["groups"])
            or not expected.issubset(specification["groups"])):
        raise ValueError("Ensemble inversion requires complete same-input predictions for every requested scale")
    source_roots = {saved_path(path) for path in specification["source_roots"]}
    roots = [primary, *(Path(path).resolve() for path in additional_surrogate_results_dirs)]
    if len(roots) != len(set(roots)):
        raise ValueError("Duplicate surrogate result directories")
    if any(root not in source_roots for root in roots):
        raise ValueError("Requested surrogate directory is absent from the authenticated prediction sources")
    if any(saved_path(specification["groups"][f"x{scale_label(scale)}/{arm}"]["source_root"]) != primary
           for arm in ("output", "diol")):
        raise ValueError("The plotted scale is not bound to the requested surrogate directory")
    for group in sorted(expected):
        root = saved_path(specification["groups"][group]["source_root"])
        if root not in source_roots:
            raise ValueError("Prediction group uses an unregistered source directory")
        if root not in roots:
            roots.append(root)

    groups, cohorts, mode = {}, [], None
    for root in roots:
        protocol, frozen, freeze_hash = read_frozen_candidates(root)
        validation = read_true_validation(root)
        current_mode = "formal" if protocol["formal_experiment"] else "smoke"
        if (protocol.get("risk", 0) != 0 or validation.get("status") != "complete"
                or protocol["reference"] != specification["reference"]
                or protocol["dataset_fingerprint"] != specification["dataset_fingerprint"]
                or (mode is not None and mode != current_mode)
                or set(frozen["groups"]) != set(validation["groups"])):
            raise ValueError("Frozen cohorts use different references, data, risk, mode or incomplete validation")
        _check_surrogate_reference(protocol, reference)
        overlap = set(groups).intersection(frozen["groups"])
        if overlap:
            raise ValueError(f"Duplicate frozen MAP groups across cohorts: {sorted(overlap)}")
        mode = current_mode
        for group, selected in frozen["groups"].items():
            members, checked = protocol["members"].get(group, []), validation["groups"][group]
            if ([member["seed"] for member in members] != list(SEEDS)
                    or checked.get("status") != "verified" or selected.get("map_file") is None
                    or checked["selected_start"] != selected["selected_start"]):
                raise ValueError(f"All five networks and completed same-input PDE verification are required: {group}")
            groups[group] = (root, protocol, selected, checked, freeze_hash)
        cohorts.append({"directory": str(root), "freeze_hash": freeze_hash})
    if not expected.issubset(groups):
        raise ValueError("Missing requested frozen ensemble MAP groups")
    if mode == "smoke" and output.is_relative_to(DEFAULT_OUTPUT.resolve()):
        raise ValueError("Smoke inverse plots require a separate output directory")

    def checked_arrays(directory, filename, checksum):
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or file_sha256(path) != checksum:
            raise ValueError(f"Inversion input failed its SHA-256 or path check: {path}")
        return load_npz(path), path

    envelope, report = _read_json(reference / "protocol.json"), _read_json(reference / "report.json")
    digest = canonical_hash(envelope["protocol"])
    observation = report["inputs"]["observations"]
    if (envelope["protocol_hash"] != digest or report["protocol_hash"] != digest
            or observation["protocol_hash"] != digest):
        raise ValueError("PDE-MAP report or observations differ from the frozen protocol")
    data, _ = checked_arrays(reference, observation["file"], observation["sha256"])
    pde, _ = checked_arrays(reference, report["map_file"], report["map_sha256"])
    if int(pde["selected_start"]) != report["selected_start"]:
        raise ValueError("PDE-MAP field differs from its selected start")
    solver = make_solver(envelope["protocol"]["config"])
    H = observation_matrix(solver.nodes, data["observation_coordinates"])
    shape, y, sigma = (solver.n, solver.n), data["observations"], float(data["noise_std"])
    fields = {"true": data["log_diffusivity"], "pde": pde["log_diffusivity"]}
    if (any(field.shape != shape or not np.isfinite(field).all() for field in fields.values())
            or pde["state"].shape != shape or not np.isfinite(pde["state"]).all()
            or pde["xi"].ndim != 1 or not np.isfinite(pde["xi"]).all()
            or y.shape != (H.shape[0],) or not np.isfinite(y).all()
            or not np.isfinite(sigma) or sigma <= 0
            or sigma != specification["observation_noise_std"]
            or not np.allclose(H @ pde["state"].ravel(), pde["predicted_observations"], rtol=1e-11, atol=1e-12)):
        raise ValueError("Invalid PDE-MAP field, observations, whitened coordinates or noise")
    pde_field = np.asarray(fields["pde"], dtype=np.float64).ravel()
    denominator = float(pde_field @ (solver.mass_matrix @ pde_field))
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("PDE-MAP parameter field must have a positive finite FE L2 norm")

    def objective_row(state, xi, *, current_scale, arm, row_type, input_kind, selected_start, labels=None):
        residual = (H @ state.ravel()-y)/sigma
        misfit, prior = .5*float(residual @ residual), .5*float(xi @ xi)
        return {"scale": current_scale, "arm": arm, "training_forward_labels": labels,
                "row_type": row_type, "input_kind": input_kind, "selected_start": selected_start,
                "data_misfit": misfit, "prior_penalty": prior, "objective": misfit+prior,
                "additive_normalization_constant_omitted": True}

    reference_row = objective_row(pde["state"], pde["xi"], current_scale=None, arm="PDE_MAP",
        row_type="reference", input_kind="PDE_MAP", selected_start=report["selected_start"])
    reference_value = reference_row["objective"]
    if not np.isclose(reference_value, report["selected_objective"], rtol=1e-10, atol=1e-10):
        raise ValueError("Recomputed PDE-MAP objective differs from its saved result")
    objectives, errors = [reference_row], []
    for current_scale in scales:
        for arm in ("output", "diol"):
            group = f"x{scale_label(current_scale)}/{arm}"
            root, protocol, selected, checked, freeze_hash = groups[group]
            record, binding = prediction_report["groups"][group], specification["groups"][group]
            members = protocol["members"][group]
            budgets = [member["protocol"]["training_forward_labels"] for member in members]
            labels = budgets[0]
            if (isinstance(labels, bool) or not isinstance(labels, int) or labels <= 0
                    or any(value != labels for value in budgets)
                    or saved_path(binding["source_root"]) != root or binding["freeze_hash"] != freeze_hash
                    or binding["source_protocol_hash"] != canonical_hash(protocol)
                    or binding["source_validation_report_sha256"] != file_sha256(root / "true_validation/report.json")
                    or binding["members"] != members
                    or record["selected_start"] != selected["selected_start"]
                    or binding["selected_start"] != selected["selected_start"] or record["noise_std"] != sigma):
                raise ValueError(f"Predictions or training budget differ from the requested frozen ensemble MAP: {group}")
            candidate, path = checked_arrays(root, selected["map_file"], selected["files"][selected["map_file"]])
            true_state, _ = checked_arrays(root / "true_validation" / group, checked["file"], checked["sha256"])
            arrays, _ = checked_arrays(predictions, record["arrays_file"], record["arrays_sha256"])
            if (saved_path(binding["selected_map_file"]) != path
                    or binding["selected_map_sha256"] != selected["files"][selected["map_file"]]
                    or int(candidate["selected_start"]) != selected["selected_start"]
                    or not np.array_equal(arrays["seeds"], SEEDS)
                    or candidate["xi"].shape != pde["xi"].shape or not np.isfinite(candidate["xi"]).all()
                    or candidate["log_diffusivity"].shape != shape or not np.isfinite(candidate["log_diffusivity"]).all()
                    or not np.array_equal(arrays["xi"], candidate["xi"])
                    or not np.array_equal(arrays["log_diffusivity"], candidate["log_diffusivity"])
                    or not np.array_equal(true_state["xi"], candidate["xi"])
                    or not np.array_equal(true_state["log_diffusivity"], candidate["log_diffusivity"])
                    or not np.array_equal(arrays["observed_data"], y)
                    or not np.array_equal(arrays["observation_coordinates"], data["observation_coordinates"])
                    or arrays["member_states"].shape != (5, *shape)
                    or not np.isfinite(arrays["member_states"]).all()
                    or arrays["mean_state"].shape != shape
                    or arrays["mean_observations"].shape != y.shape
                    or not np.allclose(arrays["mean_state"], arrays["member_states"].mean(axis=0), rtol=1e-11, atol=1e-12)
                    or not np.allclose(arrays["mean_state"], candidate["surrogate_state"], rtol=1e-10, atol=1e-12)
                    or not np.allclose(arrays["mean_observations"], candidate["predicted_observations"], rtol=1e-10, atol=1e-12)):
                raise ValueError(f"Saved predictions or PDE verification use a different ensemble input: {group}")
            for saved, state_key in ((candidate, "surrogate_state"), (true_state, "state")):
                if (saved[state_key].shape != shape or not np.isfinite(saved[state_key]).all()
                        or saved["predicted_observations"].shape != y.shape
                        or not np.allclose(H @ saved[state_key].ravel(), saved["predicted_observations"], rtol=1e-11, atol=1e-12)
                        or saved["observation_residual"].shape != y.shape
                        or not np.allclose(saved["observation_residual"], saved["predicted_observations"]-y, rtol=1e-11, atol=1e-12)):
                    raise ValueError(f"Saved physical state and observations disagree: {group}")
            if current_scale == scale:
                fields[arm] = candidate["log_diffusivity"]
            difference = candidate["log_diffusivity"].ravel()-pde_field
            error = float(np.sqrt(max(0., float(difference @ (solver.mass_matrix @ difference)))/denominator))
            if not np.isclose(error, checked["relative_parameter_l2_to_PDE_MAP"], rtol=1e-11, atol=1e-13):
                raise ValueError(f"Ensemble parameter error differs from saved PDE verification: {group}")
            errors.append({"scale": current_scale, "arm": arm, "training_forward_labels": labels,
                           "input_kind": "selected_ensemble_MAP_same_input",
                           "selected_start": selected["selected_start"], "converged": selected["converged"],
                           "relative_parameter_l2_to_PDE_MAP": error,
                           "parameter_error_percent_to_PDE_MAP": 100*error})
            common = {"current_scale": current_scale, "arm": arm, "labels": labels,
                      "input_kind": "selected_ensemble_MAP_same_input", "selected_start": selected["selected_start"]}
            mean_row = objective_row(candidate["surrogate_state"], candidate["xi"], row_type="ensemble_mean", **common)
            true_row = objective_row(true_state["state"], candidate["xi"], row_type="PDE_at_ensemble_MAP", **common)
            matches = ((mean_row["objective"], selected["selected_objective"]),
                       (mean_row["objective"], checked["surrogate_objective"]),
                       (true_row["objective"], checked["true_objective"]),
                       (true_row["data_misfit"], checked["true_misfit"]),
                       (true_row["prior_penalty"], checked["prior"]),
                       (true_row["objective"]-reference_value, checked["true_objective_minus_PDE_MAP"]))
            if any(not np.isclose(actual, stored, rtol=1e-10, atol=1e-10) for actual, stored in matches):
                raise ValueError(f"Recomputed surrogate/PDE objectives differ from saved results: {group}")
            objectives.extend((mean_row, true_row))
    for row in objectives:
        row.update(reference_objective=reference_value, objective_minus_PDE_MAP=row["objective"]-reference_value)

    # Only the displayed scale determines the common color range.
    limits = (min(-4., *(float(field.min()) for field in fields.values())),
              max(2., *(float(field.max()) for field in fields.values())))
    colorbar_ticks = [-4., -3., -2., -1., 0., 1., 2.]
    triangulation = tri.Triangulation(solver.coordinates[:, 0], solver.coordinates[:, 1], triangles=solver.triangles)
    titles = ("Truth", "Reference",
              "FNO", "DIOL-FNO")
    output.mkdir(parents=True, exist_ok=True)
    files = {"png": str(output / f"NRD_inversion_x{scale_label(scale)}.png"),
             "errors_csv": str(output / f"NRD_inversion_errors_x{scale_label(scale)}.csv"),
             "objectives_csv": str(output / f"NRD_inversion_objectives_x{scale_label(scale)}.csv")}
    with plt.rc_context({"font.family": "DejaVu Sans",
                         "mathtext.fontset": "dejavusans", "text.usetex": False, "figure.facecolor": "white"}):
        figure, axes = plt.subplots(1, 4, figsize=(14., 4.0), layout="constrained")
        try:
            for index, (key, title) in enumerate(zip(("true", "pde", "output", "diol"), titles)):
                _draw_panel(figure, axes[index], triangulation, fields[key], title, contours=index != 0,
                            title_size=15, title_pad=8, colorbar_ticks=colorbar_ticks, color_limits=limits,
                            show_colorbar=index == len(axes) - 1, colorbar_axes=axes)
            if mode == "smoke":
                figure.suptitle("Smoke run: incomplete training protocol", color="#984333", fontsize=10)
            figure.savefig(files["png"], dpi=dpi, facecolor="white")
        finally:
            plt.close(figure)
    _write_csv(Path(files["errors_csv"]), errors)
    _write_csv(Path(files["objectives_csv"]), objectives)
    return {"status": "complete", "mode": mode, "scale": scale, "scales": list(scales), "files": files,
            "errors": errors, "objectives": objectives, "cohorts": cohorts,
            "pde_solves": 0, "optimization_runs": 0, "model_forward_calls": 0,
            "color_limits": list(limits), "error_reference": "PDE_MAP", "field_aggregation": "ensemble_MAP"}


def _evaluation_path(root, scales):
    full = root / "ensemble_metrics.json"
    if full.is_file() or set(scales) == set(DEFAULT_SCALES):
        return full
    cohort = "_".join(f"x{scale_label(scale)}" for scale in scales)
    return root / f"ensemble_metrics_{cohort}.json"


def test_errors(data_dir=DEFAULT_DATA, output_dir=None, *, ensemble_metrics_path=None,
                scales=DEFAULT_SCALES, dpi=250):
    """Write one mean±SD PNG and one CSV of authenticated model-error statistics."""
    from .evaluate_ensembles import member_test_error_statistics, sensitivity_member_statistics

    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi must be a positive integer")
    scales = normalize_scales(scales)
    root = Path(data_dir).resolve()
    output = Path(output_dir or root / "figures").resolve()
    source = Path(ensemble_metrics_path or _evaluation_path(root, scales)).resolve()
    config = root / "triples_config.input.json"
    if ensemble_metrics_path is None and config.is_file() and dataset_arms(_read_json(config)) == ("diol",):
        statistics = sensitivity_member_statistics(root)
    elif source.is_file():
        report = _read_json(source)
        if "data_dir" in report and saved_path(report["data_dir"]) != root:
            raise ValueError("The selected evaluation uses a different dataset")
        statistics = member_test_error_statistics(report)
    else:
        raise FileNotFoundError(f"Missing ensemble evaluation: {source}")
    if not set(scales).issubset(statistics["scales"]):
        raise ValueError("Requested plots include scales outside the ensemble evaluation cohort")
    if statistics["mode"] == "smoke" and output.is_relative_to(DEFAULT_OUTPUT.resolve()):
        raise ValueError("Smoke test plots require a separate output directory")
    selected = [group for group in statistics["results"] if group["scale"] in scales]
    expected = {(scale, arm) for scale in scales for arm in ("diol", "output")}
    if {(group["scale"], group["arm"]) for group in selected} != expected:
        raise ValueError("Missing model test statistics for the requested scales and methods")
    summaries = []
    for group in selected:
        common = {"scale": group["scale"], "arm": group["arm"],
                  "training_forward_labels": group["training_forward_labels"]}
        row = {**common, "member_count": statistics["member_count"], "ddof": statistics["ddof"]}
        for quantity in ("state", "jvp"):
            values = group["statistics"][f"{quantity}_sample_relative_l2_mean"]
            for name in ("mean", "sample_variance", "sample_std"):
                row[f"{quantity}_error_{name}"] = values[name]
            row[f"{quantity}_error_mean_percent"] = 100 * values["mean"]
            row[f"{quantity}_error_sample_variance_percentage_points_squared"] = 10000 * values["sample_variance"]
            row[f"{quantity}_error_sample_std_percentage_points"] = 100 * values["sample_std"]
        summaries.append(row)
    output.mkdir(parents=True, exist_ok=True)
    colors, labels = {"diol": "#1f77b4", "output": "#d62728"}, {"diol": "DIOL-FNO", "output": "FNO"}
    files = {"test_error_mean_std": {"png": str(output / "NRD_test_error_mean_std.png")},
             "test_error_statistics": {"csv": str(output / "NRD_test_error_statistics.csv")}}
    budgets = [192, 384, 768, 1536, 3072, 6144]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.titlesize": 12, "axes.labelsize": 12,
                         "xtick.labelsize": 12, "ytick.labelsize": 12,
                         "legend.fontsize": 12, "legend.title_fontsize": 12,
                         "figure.facecolor": "white"}):
        figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
        try:
            for ax, quantity in zip(axes, ("state", "jvp")):
                for arm in ("output","diol"):
                    rows = sorted((row for row in summaries if row["arm"] == arm), key=lambda row: row["scale"])
                    x = [row["training_forward_labels"] for row in rows]
                    y = [row[f"{quantity}_error_mean_percent"] for row in rows]
                    sd = [row[f"{quantity}_error_sample_std_percentage_points"] for row in rows]
                    ax.errorbar(x, y, yerr=sd, fmt="o-", capsize=4, color=colors[arm], label=labels[arm],
                                markerfacecolor="none" if arm == "diol" else colors[arm],
                                markeredgecolor=colors[arm])
                ax.set(xlabel=r"Training data size ($NM$)", ylabel=r"Relative $L_2$ error (%)",
                       title="Solution error" if quantity == "state" else "Jacobian-vector product error")
                ax.set_xscale("log", base=2)
                ax.set_xticks(budgets, [f"{value:,}" for value in budgets])
                ax.xaxis.set_minor_locator(ticker.NullLocator())
                ax.grid(alpha=.25)

            dino_data = np.load(PROJECT_ROOT / "data/NRD/poisson_results.npz")
            axes[0].plot(dino_data["n_train_values"], 100*dino_data["dino_mixed_res_l2"], marker="s", linestyle="--", color="C1", label="DIFNO Mixed Res")
            axes[0].plot(dino_data["n_train_values"], 100*dino_data["dino_subspace_l2"], marker="^", linestyle="--", color="C2", label="DIFNO KLE-POD")
            axes[0].plot(dino_data["n_train_values"], 100*dino_data["dino_as_l2"], marker="d", linestyle="--", color="C7", label="DIFNO DIS")
            axes[1].plot(dino_data["n_train_values"], 100*dino_data["dino_mixed_res_jac"], marker="s", linestyle="--", color="C1", label="DIFNO Mixed Res")
            axes[1].plot(dino_data["n_train_values"], 100*dino_data["dino_subspace_jac"], marker="^", linestyle="--", color="C2", label="DIFNO KLE-POD")
            axes[1].plot(dino_data["n_train_values"], 100*dino_data["dino_as_jac"], marker="d", linestyle="--", color="C7", label="DIFNO DIS")
            axes[0].legend()

            figure.savefig(files["test_error_mean_std"]["png"], dpi=dpi, facecolor="white")
        finally:
            plt.close(figure)
    _write_csv(Path(files["test_error_statistics"]["csv"]), summaries)
    return {"mode": statistics["mode"], "status": "complete", "scales": list(scales),
            "files": files, "missing": [], "statistics": summaries,
            "member_count": statistics["member_count"], "ddof": statistics["ddof"],
            "statistical_unit": statistics["statistical_unit"],
            "error_bars_are_standard_errors_or_confidence_intervals": False,
            "pde_solves": 0, "model_forward_calls": 0,
            "training_histories_read": statistics.get("training_histories_read", False)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--visualization_sample", "--visualization-sample", action="store_true",
                       help="Sample one Gaussian input and plot source, input, and state with sensors")
    modes.add_argument("--inversion", action="store_true",
                       help="Plot frozen ensemble MAP fields and saved same-input member objectives")
    modes.add_argument("--test-errors", action="store_true",
                       help="Write NRD_test_error_mean_std.png and NRD_test_error_statistics.csv directly in --output-dir")
    parser.add_argument("--config", type=Path, help="Override DATA_DIR/triples_config.input.json for the sample plot")
    parser.add_argument("--output-dir", type=Path, help="Figure directory (default: DATA_DIR/figures)")
    parser.add_argument("--results-dir", type=Path,
                        help="Existing MAP results for --inversion; its frozen config defines the mesh")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--M", type=int, help="Select the NRD dataset by OU group size")
    parser.add_argument("--t", type=float, help="Select the NRD dataset by OU time")
    parser.add_argument("--ensemble-metrics", type=Path)
    parser.add_argument("--surrogate-results-dir", type=Path,
                        help="Frozen surrogate MAP root for --inversion")
    parser.add_argument("--member-predictions-dir", type=Path,
                        help="Authenticated same-input prediction export for --inversion")
    parser.add_argument("--additional-surrogate-results-dir", type=Path, action="append", default=[],
                        help="Additional independently frozen MAP cohort for --inversion; repeatable")
    parser.add_argument("--scale", type=float, choices=SUPPORTED_SCALES, default=2)
    parser.add_argument("--scales", type=float, nargs="+", choices=SUPPORTED_SCALES,
                        help="Training scales to include (default: 0.25 0.5 1 2)")
    parser.add_argument("--seed", type=int, help="Defaults to the configured seed; change to draw another sample")
    parser.add_argument("--sample-id", type=int, default=0)
    parser.add_argument("--dpi", type=int, default=250)
    args = parser.parse_args(argv)
    if args.scales is None:
        args.scales = list(DEFAULT_SCALES)
    if not any((args.visualization_sample, args.inversion, args.test_errors)):
        parser.print_help()
        return None
    if args.dpi <= 0 or args.sample_id < 0 or (args.seed is not None and args.seed < 0):
        parser.error("dpi must be positive; seed and sample-id must be nonnegative")
    selected_case = any(value is not None for value in (args.data_dir, args.M, args.t))
    args.data_dir = resolve_data_dir(args.data_dir, args.M, args.t)
    args.output_dir = args.output_dir or args.data_dir / "figures"
    args.results_dir = args.results_dir or args.data_dir / "optimize_risk_newton_cg_8starts"
    if args.inversion and selected_case:
        args.member_predictions_dir = args.member_predictions_dir or args.data_dir / "member_predictions_at_ensemble_map"
        args.surrogate_results_dir = args.surrogate_results_dir or args.data_dir / "optimization_map_8starts"
    if args.test_errors:
        result = test_errors(args.data_dir, args.output_dir, ensemble_metrics_path=args.ensemble_metrics,
                             scales=args.scales, dpi=args.dpi)
        summary_keys = ("status", "mode", "files", "missing")
    elif args.inversion:
        result = ensemble_inversion(args.results_dir, args.output_dir, dpi=args.dpi,
            surrogate_results_dir=args.surrogate_results_dir,
            member_predictions_dir=args.member_predictions_dir, scale=args.scale, scales=args.scales,
            additional_surrogate_results_dirs=args.additional_surrogate_results_dir)
        summary_keys = ("status", "mode", "scale", "scales", "files", "errors", "objectives")
    else:
        config = args.data_dir / "triples_config.input.json"
        if not selected_case and not config.is_file():
            config = DEFAULT_CONFIG
        result = visualization_sample(load_config(args.config or config), args.output_dir,
                                      seed=args.seed, sample_id=args.sample_id, dpi=args.dpi)
        summary_keys = ("seed", "stream", "sample_id", "observation_count", "solver_quality", "files")
    print(json.dumps({key: result[key] for key in summary_keys}, indent=2))
    return result


if __name__ == "__main__":
    main()
