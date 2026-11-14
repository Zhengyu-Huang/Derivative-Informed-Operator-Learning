"""Plot NRD prior samples (Figure 3) or saved inverse solutions (Figure 5).

Run ``python -m script.NRD.plot_results --visualization_sample`` from the
repository root. This performs one forward solve, without generating a dataset.
Use ``--inversion`` to plot existing MAP results without solving the PDE.
``--comparison`` reads completed training, ensemble and frozen MAP artifacts;
missing results are reported explicitly. Smoke figures require their own folder.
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
    DEFAULT_CONFIG, SUPPORTED_SCALES, GaussianFEMPrior, atomic_write_json, canonical_hash,
    file_sha256, load_config, load_npz, make_solver, normalize_scale, normalize_scales,
    observation_matrix, scale_label, sensor_coordinates,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "data/NRD/data/m3_t2p5e-3"
DEFAULT_OUTPUT = DEFAULT_DATA / "figures"
DEFAULT_RESULTS = DEFAULT_DATA / "optimize_risk_newton_cg_8starts"
DEFAULT_SURROGATE = DEFAULT_DATA / "optimization_map_x0.25_x0.5_x1_x2_8starts"
DEFAULT_MEMBER_PREDICTIONS = DEFAULT_DATA / "member_predictions_at_ensemble_map_x0.25_x0.5_x1_x2"
COMPARISON_SCALES = (.25, .5, 1, 2)
ACCURACY_COLUMNS = ("scale", "training", "labels", "state_l2_percent", "jvp_l2_percent",
                    "state_prediction_std_percent", "jvp_prediction_std_percent")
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


def inversion(results_dir=DEFAULT_RESULTS, output_dir=DEFAULT_OUTPUT, *, dpi=250,
              surrogate_results_dir=None, scale=8):
    """Draw authenticated true/PDE fields and available frozen ensemble MAPs.

    Read the frozen protocol and verify the plotted NPZ files against the MAP
    report. Each available panel has its own color scale, as in Figure 5.
    Constructing the finite-element mesh does not run a forward solve.
    """
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi must be a positive integer")
    scale = normalize_scale(scale)
    if scale != 8 and Path(output_dir).resolve() == DEFAULT_OUTPUT.resolve():
        output_dir = DEFAULT_OUTPUT / f"x{scale_label(scale)}"
    results_dir = Path(results_dir).resolve()
    with (results_dir / "protocol.json").open(encoding="utf-8") as stream:
        envelope = json.load(stream)
    with (results_dir / "report.json").open(encoding="utf-8") as stream:
        report = json.load(stream)
    protocol = envelope["protocol"]
    protocol_hash = canonical_hash(protocol)
    if envelope["protocol_hash"] != protocol_hash or report["protocol_hash"] != protocol_hash:
        raise ValueError("The inversion report does not match the frozen protocol")
    observations_record = report["inputs"]["observations"]
    if observations_record["protocol_hash"] != protocol_hash:
        raise ValueError("The observations do not match the frozen protocol")
    input_paths = {"true": results_dir / observations_record["file"],
                   "pde": results_dir / report["map_file"]}
    expected_hashes = {"true": observations_record["sha256"], "pde": report["map_sha256"]}
    for name, path in input_paths.items():
        if file_sha256(path) != expected_hashes[name]:
            raise ValueError(f"The saved {name} field failed its SHA-256 check: {path}")
    truth_data = load_npz(input_paths["true"])
    map_data = load_npz(input_paths["pde"])
    if int(map_data["selected_start"]) != report["selected_start"]:
        raise ValueError("The saved MAP candidate does not match the selected start")
    fields = {"true": truth_data["log_diffusivity"], "pde": map_data["log_diffusivity"]}
    surrogate_metadata, missing = None, []
    if surrogate_results_dir is None:
        for name in (f"optimization_map_x{scale_label(scale)}_8starts", "optimization_map_8starts"):
            inferred = results_dir.parent / name
            if (inferred / "all_candidates_frozen.json").is_file():
                surrogate_results_dir = inferred
                break
    if surrogate_results_dir is not None:
        surrogate_root = Path(surrogate_results_dir).resolve()
        if not (surrogate_root / "all_candidates_frozen.json").is_file():
            missing.append(f"Missing frozen surrogate candidates: {surrogate_root}")
        else:
            from .optimize_risk import read_frozen_candidates
            surrogate_protocol, frozen, freeze_hash = read_frozen_candidates(surrogate_root)
            _check_surrogate_reference(surrogate_protocol, results_dir)
            if not surrogate_protocol["formal_experiment"] and Path(output_dir).resolve().is_relative_to(DEFAULT_OUTPUT.resolve()):
                raise ValueError("Smoke inverse plots require a separate output directory")
            surrogate_metadata = {"results_dir": str(surrogate_root), "scale": scale,
                                  "freeze_hash": freeze_hash,
                                  "mode": "formal" if surrogate_protocol["formal_experiment"] else "smoke", "groups": {}}
            for arm in ("output", "diol"):
                group = f"x{scale_label(scale)}/{arm}"
                entry = frozen["groups"].get(group)
                if entry is None or entry.get("map_file") is None:
                    missing.append(f"No frozen finite MAP candidate: {group}")
                    continue
                path = (surrogate_root / entry["map_file"]).resolve()
                if not path.is_relative_to(surrogate_root):
                    raise ValueError("Frozen MAP path escapes its output directory")
                saved = load_npz(path)
                if int(saved["selected_start"]) != entry["selected_start"]:
                    raise ValueError(f"Frozen selected start disagrees with MAP file: {group}")
                fields[arm] = saved["log_diffusivity"]
                input_paths[arm], expected_hashes[arm] = path, entry["files"][entry["map_file"]]
                surrogate_metadata["groups"][arm] = {"selected_start": entry["selected_start"],
                                                       "converged": entry["converged"],
                                                       "surrogate_objective": entry["selected_objective"]}
    solver = make_solver(protocol["config"])
    for name, values in fields.items():
        if values.shape != (solver.n, solver.n) or not np.all(np.isfinite(values)):
            raise ValueError(f"Invalid {name} log-diffusivity field for the saved mesh")
    coordinates = solver.coordinates
    triangulation = tri.Triangulation(coordinates[:, 0], coordinates[:, 1],
                                     triangles=solver.triangles)
    titles = ("Data-Generating\nInput Field (True)",
              "Inverse Solution\nby PDE (Reference)",
              "Inverse Solution\nby FNO",
              "Inverse Solution\nby DIOL-FNO")
    if surrogate_metadata is not None:
        titles = tuple(title + ("\n(not converged)" if index >= 2
                       and ("output", "diol")[index - 2] in surrogate_metadata["groups"]
                       and not surrogate_metadata["groups"][("output", "diol")[index - 2]]["converged"] else "")
                       for index, title in enumerate(titles))
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "inversion"
    files = {extension: str(stem.with_suffix("." + extension))
             for extension in ("png", "svg", "json")}
    with plt.rc_context({"font.family": "DejaVu Sans", 
                         "mathtext.fontset": "dejavusans", "text.usetex": False,
                         "svg.fonttype": "none", "figure.facecolor": "white"}):
        figure = plt.figure(figsize=(16.0, 4.3))
        # Fixed square panels leave room for two-line titles and colorbar labels.
        panel_width = 0.183
        panel_height = panel_width * 16.0 / 4.3
        try:
            if surrogate_metadata is not None and surrogate_metadata["mode"] == "smoke":
                figure.text(.5, .018, "SMOKE RUN: short training/optimization; not a completed scientific comparison",
                            ha="center", color="#984333", fontsize=9)
            for index, title in enumerate(titles):
                left = 0.02 + 0.245 * index
                ax = figure.add_axes((left, 0.10, panel_width, panel_height))
                # Reserve the same colorbar space even for the unavailable panels.
                cax = figure.add_axes((left + 0.193, 0.10, 0.010, panel_height))
                key = ("true", "pde", "output", "diol")[index]
                if key in fields:
                    _draw_panel(figure, ax, triangulation, fields[key],
                                title, cax=cax, contours=index != 0, title_size=14,
                                colorbar_ticks=(np.linspace(fields["true"].min(),
                                                            fields["true"].max(), 7)
                                                if index == 0 else None))
                else:
                    cax.set_visible(False)
                    ax.set(xlim=(0., 1.), ylim=(0., 1.), aspect="equal", xticks=[], yticks=[])
                    ax.set_facecolor("#f7f7f7")
                    for spine in ax.spines.values():
                        spine.set_color("#dddddd")
                        spine.set_linewidth(0.6)
                    ax.text(0.5, 0.5, "Not available", ha="center", va="center",
                            color="#888888", fontsize=13, transform=ax.transAxes)
                    ax.set_title(title, fontsize=14, pad=13)
            figure.savefig(files["png"], dpi=dpi, facecolor="white")
            figure.savefig(files["svg"], facecolor="white")
        finally:
            plt.close(figure)
    metadata = {
        "kind": "NRD_inversion_comparison", "field": "log_diffusivity",
        "results_dir": str(results_dir), "protocol_hash": protocol_hash,
        "nodes_per_axis": solver.n, "selected_start": report["selected_start"],
        "selected_objective": report["selected_objective"], "converged": report["converged"],
        "inputs": {name: {"file": str(path), "sha256": expected_hashes[name]}
                   for name, path in input_paths.items()},
        "panels": [{"title": title.replace("\n", " "),
                    "available": ("true", "pde", "output", "diol")[index] in fields}
                   for index, title in enumerate(titles)],
        "surrogate": surrogate_metadata, "missing": missing,
        "color_scale": "independent_per_panel",
        "ranges": {name: [float(values.min()), float(values.max())]
                   for name, values in fields.items()},
        "files": files,
        "code_sha256": {name: file_sha256(Path(__file__).with_name(name))
                        for name in ("plot_results.py", "data_utility.py")},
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


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _save_figure(figure, stem, dpi):
    files = {extension: str(stem.with_suffix("." + extension)) for extension in ("png", "svg")}
    try:
        figure.savefig(files["png"], dpi=dpi, facecolor="white")
        figure.savefig(files["svg"], facecolor="white")
    finally:
        plt.close(figure)
    return files


def _write_csv(path, rows):
    if not rows:
        return None
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def _read_evaluation(path, *, authenticate_history=True):
    report = _read_json(path)
    if report.get("kind") != "NRD_five_member_physical_mean_evaluation" or report.get("status") != "complete":
        raise ValueError("Not a completed physical ensemble evaluation")
    for entry in report["results"]:
        if len(entry["members"]) != 5:
            raise ValueError("Evaluation does not contain five ensemble members")
        statistics = entry.get("prediction_statistics")
        if statistics is not None:
            if (not isinstance(statistics, dict) or not isinstance(statistics.get("file"), str)
                    or not Path(statistics["file"]).is_absolute() or not Path(statistics["file"]).is_file()
                    or file_sha256(statistics["file"]) != statistics.get("sha256")):
                raise ValueError("Evaluation prediction statistics checksum mismatch")
        for member in entry["members"]:
            for key, hash_key in (("checkpoint", "checkpoint_sha256"), ("metrics_file", "metrics_sha256"),
                                  ("history_file", "history_sha256")):
                if key == "history_file" and not authenticate_history:
                    continue
                if key in member and file_sha256(member[key]) != member[hash_key]:
                    raise ValueError(f"Evaluation source checksum mismatch: {member[key]}")
    return report


def _finite_test_metric(value, key, entry):
    if (isinstance(value, bool) or not isinstance(value, (float, int))
            or not np.isfinite(value) or value < 0):
        raise ValueError(f"Invalid {key} for x{entry['scale']} {entry['arm']}")
    return float(value)


def _ensemble_test_rows(evaluation, scales):
    """Normalize the two mean errors while retaining legacy report readers."""
    rows, accuracy = [], []
    for entry in evaluation["results"]:
        if entry["scale"] not in scales:
            continue
        metrics = entry.get("test_metrics", entry.get("metrics"))
        if not isinstance(metrics, dict):
            raise ValueError("Ensemble evaluation is missing its test metrics")
        row = {"scale": entry["scale"], "arm": entry["arm"],
               "training_forward_labels": entry["training_forward_labels"]}
        percent = {"scale": entry["scale"], "training": entry["arm"],
                   "labels": entry["training_forward_labels"]}
        disagreement = entry.get("test_member_prediction_std")
        if disagreement is not None and not isinstance(disagreement, dict):
            raise ValueError("Invalid test-member prediction disagreement")
        for quantity in ("state", "jvp"):
            key = f"{quantity}_sample_relative_l2_mean"
            value = _finite_test_metric(metrics.get(key), key, entry)
            row[key] = value
            percent[f"{quantity}_l2_percent"] = 100 * value
            percent[f"{quantity}_prediction_std_percent"] = (
                None if disagreement is None else 100 * _finite_test_metric(
                    disagreement.get(key), f"prediction disagreement {key}", entry))
        # Older readers may rely on the recorded supplemental raw metrics. New
        # reports deliberately provide just the two sample-mean relative L2 errors.
        if "test_metrics" not in entry:
            row.update(metrics)
        rows.append(row)
        accuracy.append({column: percent[column] for column in ACCURACY_COLUMNS})
    return rows, accuracy


def _training_histories(training_root, evaluation, scales, missing):
    rows, sources = [], []
    members = ([member for entry in evaluation["results"] for member in entry["members"]]
               if evaluation is not None else [])
    if evaluation is None:
        from .evaluate_ensembles import SEEDS
        for scale in scales:
            for arm in ("diol", "output"):
                for seed in SEEDS:
                    directory = training_root / f"x{scale_label(scale)}" / arm / f"seed{seed}"
                    names = ("metrics.json", "protocol.json", "history.json", "best.pt")
                    if any(not (directory / name).is_file() for name in names):
                        missing.append(f"Missing completed training history: {directory}")
                        continue
                    metrics, envelope = _read_json(directory / "metrics.json"), _read_json(directory / "protocol.json")
                    if metrics.get("status") != "complete":
                        missing.append(f"Training is not complete: {directory}")
                        continue
                    digest = canonical_hash(envelope["protocol"])
                    if (envelope.get("protocol_hash") != digest or metrics.get("protocol_hash") != digest
                            or file_sha256(directory / "best.pt") != metrics.get("best_checkpoint_sha256")):
                        raise ValueError(f"Training history protocol/checkpoint mismatch: {directory}")
                    members.append({"scale": scale, "arm": arm, "seed": seed,
                                    "history_file": str(directory / "history.json"),
                                    "history_sha256": file_sha256(directory / "history.json")})
    for member in members:
        if member["scale"] not in scales:
            continue
        if "history_file" not in member:
            missing.append(f"Missing history for x{member['scale']} {member['arm']} seed {member['seed']}")
            continue
        path = Path(member["history_file"])
        if file_sha256(path) != member["history_sha256"]:
            raise ValueError(f"Training history checksum mismatch: {path}")
        history = _read_json(path)
        if not isinstance(history, list) or not history:
            raise ValueError(f"Invalid training history: {path}")
        previous = 0
        for item in history:
            if (not isinstance(item.get("epoch"), int) or item["epoch"] <= previous
                    or not np.isfinite([item.get("train_total", np.nan), item.get("validation_total", np.nan)]).all()):
                raise ValueError(f"Invalid/nonfinite training curve: {path}")
            previous = item["epoch"]
            rows.append({"scale": member["scale"], "arm": member["arm"], "seed": member["seed"], **item})
        sources.append({"file": str(path), "sha256": member["history_sha256"]})
    return rows, sources


def _map_comparisons(roots, results_dir, data_dir, evaluation, scales, missing):
    """Authenticate and combine independent frozen cohorts, without reselection."""
    from .optimize_risk import read_frozen_candidates, read_true_validation
    roots = [Path(path).resolve() for path in roots]
    if len(set(roots)) != len(roots):
        raise ValueError("Duplicate surrogate result directories")
    groups, sources, cohorts = {}, [], []
    shared_identity, mode = None, None
    for root in roots:
        freeze_file, validation_file = root / "all_candidates_frozen.json", root / "true_validation/report.json"
        if not freeze_file.is_file() and not validation_file.is_file():
            missing.append(f"Missing frozen true-PDE surrogate validation: {validation_file}")
            continue
        protocol, frozen, freeze_hash = read_frozen_candidates(root)
        _check_surrogate_reference(protocol, results_dir)
        current_mode = "formal" if protocol["formal_experiment"] else "smoke"
        identity = {"reference": protocol["reference"], "dataset_fingerprint": protocol["dataset_fingerprint"],
                    "mode": current_mode}
        if shared_identity is not None and identity != shared_identity:
            raise ValueError("Frozen MAP cohorts use different PDE references, datasets or formal/smoke modes")
        shared_identity, mode = identity, current_mode
        reference_data = protocol["reference"].get("data_dir")
        if reference_data is not None and Path(reference_data).resolve() != Path(data_dir).resolve():
            raise ValueError("Frozen MAP cohort uses a different data directory")
        if evaluation is not None and (evaluation["dataset_fingerprint"] != protocol["dataset_fingerprint"]
                                       or evaluation["mode"] != mode):
            raise ValueError("Ensemble evaluation and surrogate MAP results use different datasets or formal/smoke modes")
        overlap = set(groups).intersection(frozen["groups"])
        if overlap:
            raise ValueError(f"Duplicate frozen MAP groups across cohorts: {sorted(overlap)}")
        verified = read_true_validation(root) if validation_file.is_file() else None
        if verified is None:
            missing.append(f"Missing frozen true-PDE surrogate validation: {validation_file}")
        cohort_sources = [{"file": str(root / name), "sha256": file_sha256(root / name)}
                          for name in ("protocol.json", "all_candidates_frozen.json",
                                       "true_validation/protocol.json", "true_validation/report.json")
                          if (root / name).is_file()]
        sources.extend(cohort_sources)
        cohorts.append({"directory": str(root), "selected_cohort": protocol.get("selected_cohort"),
                        "groups": sorted(frozen["groups"]), "protocol_hash": canonical_hash(protocol),
                        "freeze_hash": freeze_hash, "sources": cohort_sources})
        for group, selected in frozen["groups"].items():
            groups[group] = {"selected": selected, "members": protocol["members"].get(group, []),
                             "verified": verified["groups"][group] if verified is not None else None,
                             "source_directory": str(root), "freeze_hash": freeze_hash}
    baseline, rows = None, []
    if shared_identity is not None:
        pde_report = _read_json(Path(results_dir) / "report.json")
        reference_objective = pde_report.get("selected_objective")
        if (isinstance(reference_objective, bool) or not isinstance(reference_objective, (int, float))
                or not np.isfinite(reference_objective)):
            raise ValueError("Missing or nonfinite PDE-MAP reference objective")
        baseline = {"true_objective": reference_objective, "true_objective_minus_PDE_MAP": 0.,
                    "relative_parameter_l2_to_PDE_MAP": 0.}
        for scale in scales:
            for arm in ("diol", "output"):
                group = f"x{scale_label(scale)}/{arm}"
                entry = groups.get(group)
                row = entry["verified"] if entry is not None else None
                if row is None or row.get("status") != "verified":
                    missing.append(f"No successful true-PDE MAP validation: {group}")
                    continue
                for key in ("true_objective", "true_objective_minus_PDE_MAP", "relative_parameter_l2_to_PDE_MAP"):
                    value = row.get(key)
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                        raise ValueError(f"Missing or nonfinite {key} for frozen MAP group: {group}")
                if row["relative_parameter_l2_to_PDE_MAP"] < 0:
                    raise ValueError(f"Negative relative_parameter_l2_to_PDE_MAP for frozen MAP group: {group}")
                difference = row["true_objective"] - reference_objective
                if not np.isclose(row["true_objective_minus_PDE_MAP"], difference, rtol=1e-10, atol=1e-10):
                    raise ValueError(f"Inconsistent true_objective_minus_PDE_MAP for frozen MAP group: {group}")
                matching = next((item for item in evaluation["results"]
                                 if item["scale"] == scale and item["arm"] == arm), None) if evaluation else None
                members = entry["members"]
                budget = (members[0]["protocol"]["training_forward_labels"] if members
                          else matching["training_forward_labels"] if matching else None)
                if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
                    raise ValueError(f"Missing actual training-label budget for frozen MAP group: {group}")
                if matching and matching["training_forward_labels"] != budget:
                    raise ValueError(f"MAP and ensemble evaluation budgets differ for {group}")
                rows.append({"scale": scale, "arm": arm, "training_forward_labels": budget,
                             "selected_start": entry["selected"]["selected_start"],
                             "surrogate_converged": entry["selected"]["converged"],
                             "source_directory": entry["source_directory"], "freeze_hash": entry["freeze_hash"],
                             **{key: value for key, value in row.items()
                                if isinstance(value, (int, float, bool))
                                and not key.endswith(("_to_truth", "_to_clean_truth"))}})
    return rows, baseline, mode, sources, cohorts


def _risk_frozen_groups(cohorts, risk, results_dir, expected_groups):
    """Read already-authenticated cohort metadata and compare its fixed inputs."""
    from .optimize_risk import _protocol_risk
    reference_root = Path(results_dir).resolve()
    pde_report = _read_json(reference_root / "report.json")
    inputs = pde_report.get("inputs", {})
    groups = {}
    for cohort in cohorts:
        root = Path(cohort["directory"])
        envelope = _read_json(root / "protocol.json")
        freeze_envelope = _read_json(root / "all_candidates_frozen.json")
        protocol, frozen = envelope["protocol"], freeze_envelope["freeze"]
        if (canonical_hash(protocol) != cohort["protocol_hash"]
                or canonical_hash(frozen) != cohort["freeze_hash"]):
            raise ValueError("Frozen risk-comparison metadata changed during reading")
        if _protocol_risk(protocol) != risk:
            raise ValueError(f"Expected risk={risk} frozen result directory: {root}")
        reference = protocol["reference"]
        for name, key in (("observations", "inverse_data_sha256"),
                          ("initial_points", "initial_points_sha256")):
            record = inputs.get(name, {})
            filename = record.get("file")
            if not isinstance(filename, str):
                raise ValueError(f"PDE reference is missing authenticated {name}")
            path = (reference_root / filename).resolve()
            digest = reference.get(key)
            if (not path.is_relative_to(reference_root) or not isinstance(digest, str)
                    or record.get("sha256") != digest or not path.is_file() or file_sha256(path) != digest):
                raise ValueError(f"Frozen risk search uses different or corrupt {name}")
        for group in expected_groups.intersection(frozen["groups"]):
            members = protocol["members"].get(group, [])
            inventory = []
            for member in members:
                seed = member.get("seed")
                if isinstance(seed, bool) or not isinstance(seed, int):
                    raise ValueError(f"Invalid checkpoint seed in risk comparison: {group}")
                inventory.append({"seed": seed, "checkpoint_sha256": member["sha256"],
                    "metrics_sha256": member["metrics_sha256"],
                    "training_protocol_hash": canonical_hash(member["protocol"])})
            if len(inventory) != 5 or len({item["seed"] for item in inventory}) != 5:
                raise ValueError(f"Risk comparison needs five distinct checkpoint members: {group}")
            identity = {"reference": reference, "dataset_fingerprint": protocol["dataset_fingerprint"],
                        "formal_experiment": protocol["formal_experiment"],
                        "members": sorted(inventory, key=lambda item: item["seed"])}
            selected = frozen["groups"][group]
            counts = {"completed_starts": None, "strictly_converged_starts": None, "failed_starts": None}
            report_name = f"{group}/report.json"
            if report_name in selected["files"]:
                path = root / report_name
                if file_sha256(path) != selected["files"][report_name]:
                    raise ValueError(f"Frozen start report changed during risk comparison: {path}")
                report = _read_json(path)
                starts = report.get("starts")
                if (not isinstance(starts, list) or not starts or report.get("status") != "complete"
                        or report.get("selected_start") != selected["selected_start"]
                        or report.get("protocol_hash") != cohort["protocol_hash"]):
                    raise ValueError(f"Incomplete or inconsistent frozen start report: {path}")
                if (len({item.get("id") for item in starts}) != len(starts)
                        or any(item.get("status") not in {"failed", "converged", "not_converged"}
                               or not isinstance(item.get("strictly_converged"), bool) for item in starts)):
                    raise ValueError(f"Invalid terminal starts in frozen report: {path}")
                counts = {"completed_starts": len(starts),
                          "strictly_converged_starts": sum(item["strictly_converged"] for item in starts),
                          "failed_starts": sum(item["status"] == "failed" for item in starts)}
                if (report.get("completed_starts") != counts["completed_starts"]
                        or report.get("converged_starts") != counts["strictly_converged_starts"]
                        or report.get("failed_starts") != counts["failed_starts"]):
                    raise ValueError(f"Frozen start counts disagree with the saved starts: {path}")
            groups[group] = {"identity": identity, "counts": counts}
    if set(groups) != expected_groups:
        raise ValueError(f"Risk={risk} comparison lacks requested scale/method groups")
    return groups


def risk_comparison(risk_zero_results_dirs, risk_three_results_dirs, *, data_dir=DEFAULT_DATA,
                    results_dir=DEFAULT_RESULTS, output_dir=None, scales=COMPARISON_SCALES, dpi=250):
    """Compare only frozen risk=0/3 candidates using their saved true-PDE checks.

    Both searches must use the same observations, initial points, PDE reference,
    data and five checkpoints in each paired group. No model/PDE/search is run.
    """
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi must be a positive integer")
    scales = normalize_scales(scales)
    roots = {0: list(risk_zero_results_dirs), 3: list(risk_three_results_dirs)}
    if any(not directories for directories in roots.values()):
        raise ValueError("Risk comparison requires both risk-zero and risk-three frozen result directories")
    expected = {f"x{scale_label(scale)}/{arm}" for scale in scales for arm in ("output", "diol")}
    rows, all_sources, all_cohorts, by_risk = [], [], {}, {}
    baseline = mode = None
    for risk, directories in roots.items():
        missing = []
        current, reference, current_mode, sources, cohorts = _map_comparisons(
            directories, results_dir, data_dir, None, scales, missing)
        if missing or len(current) != len(expected):
            raise ValueError(f"Incomplete risk={risk} comparison inputs: {missing}")
        if baseline is not None and (baseline != reference or mode != current_mode):
            raise ValueError("Risk comparisons use different PDE references or formal/smoke modes")
        baseline, mode = reference, current_mode
        by_risk[risk] = _risk_frozen_groups(cohorts, risk, results_dir, expected)
        for row in current:
            group = f"x{scale_label(row['scale'])}/{row['arm']}"
            rows.append({"risk": risk, "scale": row["scale"], "arm": row["arm"],
                "training_forward_labels": row["training_forward_labels"],
                "true_objective": row["true_objective"],
                "true_objective_minus_PDE_MAP": row["true_objective_minus_PDE_MAP"],
                "relative_parameter_l2_to_PDE_MAP": row["relative_parameter_l2_to_PDE_MAP"],
                "parameter_error_percent_to_PDE_MAP": 100 * row["relative_parameter_l2_to_PDE_MAP"],
                "selected_start": row["selected_start"], "surrogate_converged": row["surrogate_converged"],
                **by_risk[risk][group]["counts"], "source_directory": row["source_directory"],
                "freeze_hash": row["freeze_hash"]})
        all_sources.extend(sources)
        all_cohorts[str(risk)] = cohorts
    for group in expected:
        if by_risk[0][group]["identity"] != by_risk[3][group]["identity"]:
            raise ValueError(f"Risk=0 and risk=3 use different reference/data/initials/checkpoint inventory: {group}")
    output = Path(output_dir).resolve() if output_dir is not None else DEFAULT_OUTPUT.resolve()
    if output == DEFAULT_OUTPUT.resolve():
        output = output / "risk0_vs_risk3" / "_vs_".join(f"x{scale_label(scale)}" for scale in scales)
    if mode == "smoke" and output.is_relative_to(DEFAULT_OUTPUT.resolve()):
        raise ValueError("Smoke risk-comparison plots require a separate output directory")
    saved = output / "risk_comparison.json"
    if saved.exists() and _read_json(saved).get("scales") != list(scales):
        raise ValueError("Refusing to overwrite risk comparison from a different scale cohort")
    output.mkdir(parents=True, exist_ok=True)
    colors, markers = {0: "#444444", 3: "#176b87"}, {0: "o", 3: "s"}
    labels = {"output": "FNO", "diol": "DIOL-FNO"}
    with plt.rc_context({"font.family": "DejaVu Sans", "svg.fonttype": "none", "figure.facecolor": "white"}):
        figure, axes = plt.subplots(2, 2, figsize=(10., 7.), squeeze=False, layout="constrained")
        for index, arm in enumerate(("output", "diol")):
            for ax, key, ylabel in zip(axes[index],
                    ("parameter_error_percent_to_PDE_MAP", "true_objective_minus_PDE_MAP"),
                    ("Parameter relative FE L2 error to PDE-MAP (%)", "True PDE objective difference ΔJ to PDE-MAP")):
                selected = [row for row in rows if row["arm"] == arm]
                for risk in (0, 3):
                    series = sorted((row for row in selected if row["risk"] == risk), key=lambda row: row["scale"])
                    ax.plot([row["training_forward_labels"] for row in series], [row[key] for row in series],
                            marker=markers[risk], color=colors[risk], label=f"{risk}σ", linewidth=1.6)
                ax.axhline(0., color="#999999", linestyle="--", linewidth=1., label="PDE-MAP reference")
                ax.set(title=labels[arm], xlabel="Training forward labels", ylabel=ylabel)
                ax.set_xscale("log", base=2)
                budgets = sorted({row["training_forward_labels"] for row in selected})
                ax.set_xticks(budgets, [f"{budget:,}" for budget in budgets])
                ax.xaxis.set_minor_locator(ticker.NullLocator())
                low, high = min(0., *(row[key] for row in selected)), max(0., *(row[key] for row in selected))
                padding = .08*(high-low) if high > low else 1.
                ax.set_ylim(low-padding if low < 0 else 0., high+padding)
                ax.grid(alpha=.2)
                ax.legend(fontsize=8)
        figure.suptitle("0σ versus 3σ: differences from PDE-MAP" + (" — smoke" if mode == "smoke" else ""))
        files = _save_figure(figure, output / "risk_comparison", dpi)
    files["csv"] = _write_csv(output / "risk_comparison.csv", rows)
    files["json"] = str(saved)
    metadata = {"kind": "NRD_frozen_risk0_risk3_PDE_MAP_comparison", "status": "complete", "mode": mode,
        "scales": list(scales), "risks": [0, 3], "pde_reference": baseline, "pde_solves": 0,
        "optimization_runs": 0, "selection_changed": False, "files": files, "rows": rows,
        "sources": all_sources, "risk_cohorts": all_cohorts,
        "paired_input_checks": {group: canonical_hash(by_risk[0][group]["identity"]) for group in sorted(expected)},
        "comparison_metrics": "parameter relative FE L2 distance and true-PDE objective difference to the same PDE-MAP; different surrogate risk objectives are not ranked",
        "code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in ("plot_results.py", "optimize_risk.py")}}
    atomic_write_json(saved, metadata)
    return metadata


def _memberwise_verified_metrics(record, group, reference_objective):
    status = record.get("status")
    if status not in {"verified", "PDE_verification_failed", "no_complete_five_member_mean"}:
        raise ValueError(f"Unknown memberwise mean verification status: {group}")
    keys = ("true_objective", "true_objective_minus_PDE_MAP", "relative_parameter_l2_to_PDE_MAP")
    values = {}
    for key in keys:
        value = record.get(key)
        if status != "verified" and (key != "relative_parameter_l2_to_PDE_MAP" or value is None):
            values[key] = None
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"Missing or nonfinite memberwise {key}: {group}")
        values[key] = value
    error = values["relative_parameter_l2_to_PDE_MAP"]
    if error is not None and error < 0:
        raise ValueError(f"Negative memberwise parameter error: {group}")
    if status == "verified" and not np.isclose(
            values["true_objective_minus_PDE_MAP"], values["true_objective"] - reference_objective,
            rtol=1e-10, atol=1e-10):
        raise ValueError(f"Inconsistent memberwise PDE-MAP comparison metrics: {group}")
    return values


def _memberwise_error_statistics(record, selections, *, scale, arm):
    """Five selected networks are five samples; optimization starts are not samples."""
    group = f"x{scale_label(scale)}/{arm}"
    members = record.get("members")
    statistics = record.get("member_error_statistics", {})
    if (not isinstance(members, list) or len(members) != 5 or len(selections) != 5
            or statistics.get("count") != 5 or statistics.get("ddof") != 1
            or statistics.get("units") != "relative_fraction"):
        raise ValueError(f"Member error statistics must retain all five network outcomes: {group}")
    errors, single_rows = [], []
    for member, selected in zip(members, selections):
        if any(member.get(key) != selected.get(key) for key in ("seed", "selected_start", "converged")):
            raise ValueError(f"Member errors do not match the frozen network selections: {group}")
        error = member.get("relative_parameter_l2_to_PDE_MAP")
        if error is not None:
            error = _finite_test_metric(error, "member relative parameter L2 error", {"scale": scale, "arm": arm})
        errors.append(error)
        single_rows.append({"scale": scale, "arm": arm, "seed": member["seed"],
            "selected_start": member["selected_start"], "converged": member["converged"],
            "status": "available" if error is not None else "no_finite_selected_candidate",
            "group_verification_status": record["status"],
            "relative_parameter_l2_to_PDE_MAP": error,
            "parameter_error_percent_to_PDE_MAP": 100*error if error is not None else None})
    declared = record.get("member_relative_l2_errors")
    if (not isinstance(declared, list) or len(declared) != 5
            or any((value is not None) if error is None else
                   (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not np.isclose(value, error, rtol=1e-12, atol=1e-14))
                   for value, error in zip(declared, errors))):
        raise ValueError(f"Inconsistent saved member error vector: {group}")
    available = sum(error is not None for error in errors)
    complete = available == 5
    if statistics.get("complete") is not complete or statistics.get("available_members") != available:
        raise ValueError(f"Inconsistent available member count: {group}")
    mean = variance = std = None
    if complete:
        mean, variance = float(np.mean(errors)), float(np.var(errors, ddof=1))
        std = float(np.sqrt(variance))
    for suffix, expected in (("mean", mean), ("variance", variance), ("std", std)):
        value = record.get(f"member_relative_l2_error_{suffix}")
        if not complete and value is None:
            continue
        if (isinstance(value, bool) or not isinstance(value, (float, int))
                or not complete or not np.isfinite(value)
                or not np.isclose(value, expected, rtol=1e-12, atol=1e-14)):
            raise ValueError(f"Saved member error {suffix} does not match the five selected networks: {group}")
    summary = {"scale": scale, "arm": arm, "count": 5, "ddof": 1,
        "available_members": available, "complete": complete, "group_verification_status": record["status"],
        "member_relative_l2_error_mean": mean, "member_relative_l2_error_variance": variance,
        "member_relative_l2_error_std": std, "mean_percent": 100*mean if complete else None,
        "sample_variance_percentage_points_squared": 10000*variance if complete else None,
        "sample_std_percentage_points": 100*std if complete else None}
    return single_rows, summary


def ensemble_inversion(results_dir=DEFAULT_RESULTS, output_dir=DEFAULT_OUTPUT, *,
                       surrogate_results_dir=None, member_predictions_dir=None,
                       additional_surrogate_results_dirs=(), scales=COMPARISON_SCALES, scale=2, dpi=250):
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
    reference, output = Path(results_dir).resolve(), Path(output_dir).resolve()
    primary = (Path(surrogate_results_dir).resolve() if surrogate_results_dir is not None
               else reference.parent / f"optimization_map_x{scale_label(scale)}_8starts")
    predictions = (Path(member_predictions_dir).resolve() if member_predictions_dir is not None
                   else reference.parent / "member_predictions_at_ensemble_map")
    if reference.parent.name == "m3_t2p5e-3":
        from .run_experiment import cohort_paths
        paths = cohort_paths(reference.parent, scales)
        if member_predictions_dir is None:
            predictions = paths["member_predictions"]
        if surrogate_results_dir is None:
            primary = paths["optimization"]
    prediction_protocol, prediction_report = read_member_predictions(predictions)
    specification = prediction_protocol["specification"]
    expected = {f"x{scale_label(value)}/{arm}" for value in scales for arm in ("output", "diol")}
    if (prediction_report.get("status") != "complete" or specification.get("member_count") != 5
            or specification.get("input_kind") != "selected_ensemble_MAP_same_input"
            or not expected.issubset(prediction_report["groups"])
            or not expected.issubset(specification["groups"])):
        raise ValueError("Ensemble inversion requires complete same-input predictions for every requested scale")
    source_roots = {Path(path).resolve() for path in specification["source_roots"]}
    roots = [primary, *(Path(path).resolve() for path in additional_surrogate_results_dirs)]
    if len(roots) != len(set(roots)):
        raise ValueError("Duplicate surrogate result directories")
    if any(root not in source_roots for root in roots):
        raise ValueError("Requested surrogate directory is absent from the authenticated prediction sources")
    if any(Path(specification["groups"][f"x{scale_label(scale)}/{arm}"]["source_root"]).resolve() != primary
           for arm in ("output", "diol")):
        raise ValueError("The plotted scale is not bound to the requested surrogate directory")
    for group in sorted(expected):
        root = Path(specification["groups"][group]["source_root"]).resolve()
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
                    or Path(binding["source_root"]).resolve() != root or binding["freeze_hash"] != freeze_hash
                    or binding["source_protocol_hash"] != canonical_hash(protocol)
                    or binding["source_validation_report_sha256"] != file_sha256(root / "true_validation/report.json")
                    or binding["members"] != members
                    or record["selected_start"] != selected["selected_start"]
                    or binding["selected_start"] != selected["selected_start"] or record["noise_std"] != sigma):
                raise ValueError(f"Predictions or training budget differ from the requested frozen ensemble MAP: {group}")
            candidate, path = checked_arrays(root, selected["map_file"], selected["files"][selected["map_file"]])
            true_state, _ = checked_arrays(root / "true_validation" / group, checked["file"], checked["sha256"])
            arrays, _ = checked_arrays(predictions, record["arrays_file"], record["arrays_sha256"])
            if (Path(binding["selected_map_file"]).resolve() != path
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
    titles = ("Data-generating\ninput field (true)", "Inverse solution\nby PDE (MAP reference)",
              "Inverse solution by FNO\nensemble MAP", "Inverse solution by DIOL-FNO\nensemble MAP")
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


def memberwise_inversion(memberwise_results_dir, results_dir=DEFAULT_RESULTS,
                         output_dir=DEFAULT_OUTPUT, *, scale=2, dpi=250):
    """Draw five-member MAP parameter means and errors to the PDE-MAP field.

    The five independently selected network MAPs are the statistical samples.
    Their mean error and the error of their mean field are distinct quantities.
    The truth is displayed only; all reported errors use the PDE-MAP reference.
    """
    from .optimize_risk import read_frozen_member_candidates, read_member_true_validation
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi must be a positive integer")
    scale = normalize_scale(scale)
    root, reference, output = map(lambda path: Path(path).resolve(),
                                  (memberwise_results_dir, results_dir, output_dir))
    protocol, frozen, freeze_hash = read_frozen_member_candidates(root)
    verified = read_member_true_validation(root)
    if protocol.get("risk", 0) != 0 or verified.get("status") != "complete":
        raise ValueError("Memberwise inversion requires complete standard-MAP verification")
    _check_surrogate_reference(protocol, reference)
    mode = "formal" if protocol["formal_experiment"] else "smoke"
    if mode == "smoke" and output.is_relative_to(DEFAULT_OUTPUT.resolve()):
        raise ValueError("Smoke inverse plots require a separate output directory")
    expected = {f"x{scale_label(scale)}/{arm}" for arm in ("output", "diol")}
    if not expected.issubset(frozen["groups"]) or not expected.issubset(verified["groups"]):
        raise ValueError("Memberwise inversion lacks both requested method groups")

    envelope, report = _read_json(reference / "protocol.json"), _read_json(reference / "report.json")
    digest = canonical_hash(envelope["protocol"])
    observation = report["inputs"]["observations"]
    if (envelope["protocol_hash"] != digest or report["protocol_hash"] != digest
            or observation["protocol_hash"] != digest):
        raise ValueError("PDE-MAP report or observations differ from the frozen protocol")
    fields = {}
    for name, filename, checksum in (("true", observation["file"], observation["sha256"]),
                                     ("pde", report["map_file"], report["map_sha256"])):
        path = (reference / filename).resolve()
        if not path.is_relative_to(reference) or file_sha256(path) != checksum:
            raise ValueError(f"Saved {name} field failed its SHA-256 or path check")
        arrays = load_npz(path)
        if name == "pde" and int(arrays["selected_start"]) != report["selected_start"]:
            raise ValueError("PDE-MAP field differs from its selected start")
        fields[name] = arrays["log_diffusivity"]
    solver = make_solver(envelope["protocol"]["config"])
    shape = (solver.n, solver.n)
    if any(field.shape != shape or not np.isfinite(field).all() for field in fields.values()):
        raise ValueError("Invalid true or PDE-MAP parameter field")
    pde = np.asarray(fields["pde"], dtype=np.float64).ravel()
    denominator = float(pde @ (solver.mass_matrix @ pde))
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("PDE-MAP parameter field must have a positive finite FE L2 norm")

    def relative_error(field):
        difference = np.asarray(field, dtype=np.float64).ravel() - pde
        return float(np.sqrt(max(0., float(difference @ (solver.mass_matrix @ difference))) / denominator))

    rows, summaries = [], []
    for arm in ("output", "diol"):
        group = f"x{scale_label(scale)}/{arm}"
        selected, record = frozen["groups"][group], verified["groups"][group]
        selections = selected.get("members", [])
        singles, summary = _memberwise_error_statistics(record, selections, scale=scale, arm=arm)
        filename = selected.get("mean_map_file")
        if not summary["complete"] or not isinstance(filename, str):
            raise ValueError(f"A complete five-member MAP mean is required: {group}")
        path = (root / filename).resolve()
        if (not path.is_relative_to(root) or not path.is_file()
                or file_sha256(path) != selected.get("mean_map_sha256")):
            raise ValueError(f"Memberwise mean field checksum mismatch: {group}")
        arrays = load_npz(path)
        mean_field, member_fields = arrays["log_diffusivity"], arrays["selected_log_diffusivity"]
        if (mean_field.shape != shape or member_fields.shape != (5, *shape)
                or not np.isfinite(mean_field).all() or not np.isfinite(member_fields).all()
                or not np.allclose(mean_field, member_fields.mean(axis=0), rtol=1e-13, atol=1e-13)
                or not np.array_equal(arrays["seeds"], [item["seed"] for item in selections])
                or not np.array_equal(arrays["selected_starts"], [item["selected_start"] for item in selections])):
            raise ValueError(f"Mean field differs from the five frozen member selections: {group}")
        errors = [relative_error(field) for field in member_fields]
        if not np.allclose(errors, [item["relative_parameter_l2_to_PDE_MAP"] for item in singles],
                           rtol=1e-11, atol=1e-13):
            raise ValueError(f"Member FE L2 errors differ from saved verification: {group}")
        mean_error = relative_error(mean_field)
        saved_mean_error = record.get("relative_parameter_l2_to_PDE_MAP")
        if (isinstance(saved_mean_error, bool) or not isinstance(saved_mean_error, (int, float))
                or not np.isclose(mean_error, saved_mean_error, rtol=1e-11, atol=1e-13)):
            raise ValueError(f"Mean-field FE L2 error differs from saved verification: {group}")
        fields[arm] = mean_field
        for item, error in zip(singles, errors):
            rows.append({"row_type": "member", **item,
                         "relative_parameter_l2_to_PDE_MAP": error,
                         "parameter_error_percent_to_PDE_MAP": 100*error})
        mean, variance, std = float(np.mean(errors)), float(np.var(errors, ddof=1)), float(np.std(errors, ddof=1))
        summary = {"row_type": "summary", **summary,
            "member_relative_l2_error_mean": mean, "member_relative_l2_error_variance": variance,
            "member_relative_l2_error_std": std, "mean_percent": 100*mean,
            "sample_variance_percentage_points_squared": 10000*variance,
            "sample_std_percentage_points": 100*std,
            "converged_members": sum(item["converged"] for item in selections),
            "mean_field_relative_parameter_l2_to_PDE_MAP": mean_error,
            "mean_field_parameter_error_percent_to_PDE_MAP": 100*mean_error}
        rows.append(summary)
        summaries.append(summary)

    # All panels share the full range, including any reconstructed overshoot.
    limits = (min(-4., *(float(field.min()) for field in fields.values())),
              max(2., *(float(field.max()) for field in fields.values())))
    colorbar_ticks = [-4., -3., -2., -1., 0., 1., 2.]
    triangulation = tri.Triangulation(solver.coordinates[:, 0], solver.coordinates[:, 1],
                                     triangles=solver.triangles)
    titles = ("Data-Generating\nInput Field (True)", "Inverse Solution\nby PDE (MAP Reference)",
              "Inverse Solution by FNO\nMean of 5 MAP Fields",
              "Inverse Solution by DIOL-FNO\nMean of 5 MAP Fields")
    output.mkdir(parents=True, exist_ok=True)
    files = {"png": str(output / f"NRD_memberwise_inversion_x{scale_label(scale)}.png"),
             "csv": str(output / f"NRD_memberwise_inversion_errors_x{scale_label(scale)}.csv")}
    with plt.rc_context({"font.family": "DejaVu Sans",
                         "mathtext.fontset": "dejavusans", "text.usetex": False,
                         "figure.facecolor": "white"}):
        figure, axes = plt.subplots(1, 4, figsize=(17., 4.4), layout="constrained")
        try:
            for index, (key, title) in enumerate(zip(("true", "pde", "output", "diol"), titles)):
                _draw_panel(figure, axes[index], triangulation, fields[key], title,
                            contours=index != 0, title_size=13, colorbar_ticks=colorbar_ticks,
                            color_limits=limits)
            if mode == "smoke":
                figure.suptitle("Smoke run: incomplete training protocol", color="#984333", fontsize=10)
            figure.savefig(files["png"], dpi=dpi, facecolor="white")
        finally:
            plt.close(figure)
    _write_csv(Path(files["csv"]), rows)
    return {"status": "complete", "mode": mode, "scale": scale, "files": files,
            "summaries": summaries, "freeze_hash": freeze_hash, "pde_solves": 0,
            "optimization_runs": 0, "color_limits": list(limits),
            "error_reference": "PDE_MAP", "field_aggregation": "mean_of_five_selected_member_MAPs"}


def memberwise_comparison(memberwise_results_dir=None, *, surrogate_results_dir=None,
                          data_dir=DEFAULT_DATA, results_dir=DEFAULT_RESULTS, output_dir=None,
                          scales=(1,), dpi=250):
    """Plot frozen mean-of-member-MAP fields against frozen ensemble MAP fields.

    The mean field's objective is read from its true-PDE verification, never
    obtained by averaging member objectives. This function runs no PDE or search.
    """
    from .optimize_risk import read_frozen_member_candidates, read_member_true_validation
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi must be a positive integer")
    scales = normalize_scales(scales)
    data_root, reference_root = Path(data_dir).resolve(), Path(results_dir).resolve()
    member_root = (Path(memberwise_results_dir).resolve() if memberwise_results_dir is not None
                   else data_root / "optimization_map_members_x1_8starts")
    protocol, frozen, freeze_hash = read_frozen_member_candidates(member_root)
    verified = read_member_true_validation(member_root)
    if protocol.get("risk", 0) != 0 or verified.get("status") != "complete":
        raise ValueError("Memberwise comparison requires complete standard-MAP verification")
    binding = protocol.get("ensemble_reference", {})
    if not isinstance(binding.get("directory"), str):
        raise ValueError("Memberwise protocol lacks its frozen ensemble comparison")
    ensemble_root = (Path(surrogate_results_dir).resolve() if surrogate_results_dir is not None
                     else Path(binding["directory"]).resolve())
    if ensemble_root != Path(binding["directory"]).resolve():
        raise ValueError("Requested ensemble directory differs from the memberwise frozen comparison")
    bound_files = (("protocol.json", "protocol_sha256"), ("all_candidates_frozen.json", "freeze_sha256"),
                   ("true_validation/protocol.json", "validation_protocol_sha256"),
                   ("true_validation/report.json", "validation_report_sha256"))
    for filename, key in bound_files:
        path = ensemble_root / filename
        if not path.is_file() or file_sha256(path) != binding.get(key):
            raise ValueError(f"Memberwise ensemble comparison checksum mismatch: {path}")
    _check_surrogate_reference(protocol, reference_root)
    missing = []
    ensemble_rows, baseline, mode, sources, cohorts = _map_comparisons(
        [ensemble_root], reference_root, data_root, None, scales, missing)
    expected = {f"x{scale_label(scale)}/{arm}" for scale in scales for arm in ("output", "diol")}
    if missing or len(ensemble_rows) != len(expected):
        raise ValueError(f"Incomplete ensemble MAP comparison: {missing}")
    if not expected.issubset(frozen["groups"]) or not expected.issubset(verified.get("groups", {})):
        raise ValueError("Memberwise comparison lacks requested scale/method groups")
    if cohorts[0]["freeze_hash"] != binding.get("freeze_hash"):
        raise ValueError("Ensemble freeze differs from the bound memberwise comparison")
    old_identity = _risk_frozen_groups(cohorts, 0, reference_root, expected)
    if mode != ("formal" if protocol["formal_experiment"] else "smoke"):
        raise ValueError("Memberwise and ensemble results use different formal/smoke modes")
    ensemble_protocol = _read_json(ensemble_root / "protocol.json")["protocol"]
    ensemble_freeze = _read_json(ensemble_root / "all_candidates_frozen.json")["freeze"]
    if (protocol["reference"] != ensemble_protocol["reference"]
            or protocol["dataset_fingerprint"] != ensemble_protocol["dataset_fingerprint"]):
        raise ValueError("Memberwise and ensemble MAP use different observations/initials/PDE reference/data")
    pde_envelope = _read_json(reference_root / "protocol.json")
    pde_report = _read_json(reference_root / "report.json")
    pde_path = (reference_root / pde_report["map_file"]).resolve()
    if not pde_path.is_relative_to(reference_root) or file_sha256(pde_path) != pde_report["map_sha256"]:
        raise ValueError("PDE-MAP field differs from its frozen reference")
    pde_field = load_npz(pde_path)["log_diffusivity"]
    solver = make_solver(pde_envelope["protocol"]["config"])
    shape = (solver.n, solver.n)
    if pde_field.shape != shape or not np.isfinite(pde_field).all():
        raise ValueError("Invalid PDE-MAP field shape or values")
    fields, rows, paired = {}, [], {}
    member_error_rows, error_statistics = [], []
    old_rows = {f"x{scale_label(row['scale'])}/{row['arm']}": row for row in ensemble_rows}
    metric_keys = ("true_objective", "true_objective_minus_PDE_MAP", "relative_parameter_l2_to_PDE_MAP")
    for scale in scales:
        for arm in ("output", "diol"):
            group = f"x{scale_label(scale)}/{arm}"
            inventory = [{"seed": item["seed"], "checkpoint_sha256": item["sha256"],
                          "metrics_sha256": item["metrics_sha256"],
                          "training_protocol_hash": canonical_hash(item["protocol"])}
                         for item in protocol["members"].get(group, [])]
            if (len(inventory) != 5 or len({item["seed"] for item in inventory}) != 5
                    or sorted(inventory, key=lambda item: item["seed"]) != old_identity[group]["identity"]["members"]):
                raise ValueError(f"Memberwise and ensemble checkpoint inventories differ: {group}")
            paired[group] = canonical_hash(old_identity[group]["identity"])
            selected, record, old = frozen["groups"][group], verified["groups"][group], old_rows[group]
            current_metrics = _memberwise_verified_metrics(record, group, baseline["true_objective"])
            for registered in (binding.get("groups", {}).get(group), record.get("ensemble_reference")):
                if not isinstance(registered, dict) or any(
                        key not in registered or not np.isclose(registered[key], old[key], rtol=1e-10, atol=1e-10)
                        for key in metric_keys):
                    raise ValueError(f"Memberwise report compares a different ensemble PDE result: {group}")
            selections = selected.get("members", [])
            if len(selections) != 5 or any(not isinstance(item.get("converged"), bool) for item in selections):
                raise ValueError(f"Frozen member outcomes must retain all five networks: {group}")
            singles, statistics = _memberwise_error_statistics(record, selections, scale=scale, arm=arm)
            member_error_rows.extend(singles)
            error_statistics.append(statistics)
            filename = selected.get("mean_map_file")
            mean_field = None
            if filename is None:
                if record["status"] != "no_complete_five_member_mean" or statistics["complete"]:
                    raise ValueError(f"Missing mean field conflicts with frozen member outcomes: {group}")
            else:
                if not isinstance(filename, str):
                    raise ValueError(f"Invalid frozen five-member mean field path: {group}")
                path = (member_root / filename).resolve()
                if (not path.is_relative_to(member_root) or not path.is_file()
                        or file_sha256(path) != selected.get("mean_map_sha256")):
                    raise ValueError(f"Memberwise mean field checksum mismatch: {group}")
                mean_arrays = load_npz(path)
                mean_field = mean_arrays["log_diffusivity"]
                member_fields = mean_arrays["selected_log_diffusivity"]
                if (mean_field.shape != shape or member_fields.shape != (5, *shape)
                        or not np.isfinite(mean_field).all() or not np.isfinite(member_fields).all()
                        or not np.allclose(mean_field, member_fields.mean(axis=0), rtol=1e-13, atol=1e-13)
                        or not statistics["complete"]):
                    raise ValueError(f"Invalid mean of five selected member MAP fields: {group}")
            old_path = (ensemble_root / ensemble_freeze["groups"][group]["map_file"]).resolve()
            if not old_path.is_relative_to(ensemble_root):
                raise ValueError("Ensemble field path escapes its frozen root")
            old_field = load_npz(old_path)["log_diffusivity"]
            if old_field.shape != shape or not np.isfinite(old_field).all():
                raise ValueError(f"Invalid frozen ensemble MAP field: {group}")
            fields[group] = {"ensemble_map": old_field, "mean_member_maps": mean_field}
            common = {"scale": scale, "arm": arm, "training_forward_labels": old["training_forward_labels"]}
            rows.append({**common, "aggregation": "ensemble_map", **{key: old[key] for key in metric_keys},
                "status": "verified", "error": None, "message": None,
                "parameter_error_percent_to_PDE_MAP": 100*old["relative_parameter_l2_to_PDE_MAP"],
                "selected_start": old["selected_start"], "member_selected_starts": None,
                "all_members_converged": None, "converged_members": None,
                "source_directory": str(ensemble_root), "freeze_hash": cohorts[0]["freeze_hash"]})
            rows.append({**common, "aggregation": "mean_member_maps", **current_metrics,
                "status": record["status"], "error": record.get("error"), "message": record.get("message"),
                "parameter_error_percent_to_PDE_MAP": (100*current_metrics["relative_parameter_l2_to_PDE_MAP"]
                    if current_metrics["relative_parameter_l2_to_PDE_MAP"] is not None else None),
                "selected_start": None, "member_selected_starts": json.dumps([item["selected_start"] for item in selections]),
                "all_members_converged": all(item["converged"] for item in selections),
                "converged_members": sum(item["converged"] for item in selections),
                "source_directory": str(member_root), "freeze_hash": freeze_hash})
    output = Path(output_dir).resolve() if output_dir is not None else DEFAULT_OUTPUT.resolve()
    if output == DEFAULT_OUTPUT.resolve():
        output = output / "memberwise_vs_ensemble" / "_vs_".join(f"x{scale_label(scale)}" for scale in scales)
    if mode == "smoke" and output.is_relative_to(DEFAULT_OUTPUT.resolve()):
        raise ValueError("Smoke memberwise-comparison plots require a separate output directory")
    summary_path = output / "memberwise_comparison.json"
    if summary_path.exists() and _read_json(summary_path).get("scales") != list(scales):
        raise ValueError("Refusing to overwrite memberwise comparison from another scale cohort")
    output.mkdir(parents=True, exist_ok=True)
    triangulation = tri.Triangulation(solver.coordinates[:, 0], solver.coordinates[:, 1], triangles=solver.triangles)
    method_labels = {"output": "FNO", "diol": "DIOL-FNO"}
    aggregation_labels = {"ensemble_map": "Ensemble MAP", "mean_member_maps": "Mean of member MAPs"}
    field_files = {}
    style = {"font.family": "DejaVu Sans", "svg.fonttype": "none", "figure.facecolor": "white"}
    with plt.rc_context(style):
        figure, axis = plt.subplots(figsize=(max(6.8, 2.4*len(scales)), 4.5), layout="constrained")
        statistics_order = [(scale, arm) for scale in scales for arm in ("output", "diol")]
        point_colors = {"output": "#bb5a24", "diol": "#176b87"}
        points_labelled = statistics_labelled = False
        for position, (scale, arm) in enumerate(statistics_order):
            points = [row for row in member_error_rows if row["scale"] == scale and row["arm"] == arm]
            statistics = next(row for row in error_statistics if row["scale"] == scale and row["arm"] == arm)
            available_points = [(position + offset, row["parameter_error_percent_to_PDE_MAP"])
                                for offset, row in zip(np.linspace(-.1, .1, 5), points)
                                if row["parameter_error_percent_to_PDE_MAP"] is not None]
            if available_points:
                axis.scatter(*zip(*available_points), color=point_colors[arm], s=42, alpha=.8,
                             label="Selected network MAP errors" if not points_labelled else None, zorder=3)
                points_labelled = True
            if statistics["complete"]:
                axis.errorbar(position, statistics["mean_percent"], yerr=statistics["sample_std_percentage_points"],
                              fmt="D", color="#222222", markersize=5, capsize=6, linewidth=1.4,
                              label="Mean ± sample standard deviation (ddof=1)" if not statistics_labelled else None, zorder=4)
                statistics_labelled = True
            else:
                axis.text(position, .98, f"Incomplete: {statistics['available_members']}/5",
                          transform=axis.get_xaxis_transform(), ha="center", va="top", fontsize=8)
        axis.set_xticks(np.arange(len(statistics_order)),
                       [f"{method_labels[arm]}\nx{scale_label(scale)}" for scale, arm in statistics_order])
        axis.set_ylabel("Selected member MAP relative FE L2 error to PDE-MAP (%)")
        axis.set_title("Five networks per method: one selected MAP field per network")
        axis.grid(axis="y", alpha=.2)
        if points_labelled or statistics_labelled:
            axis.legend(fontsize=8)
        error_files = _save_figure(figure, output / "memberwise_errors", dpi)
        for scale in scales:
            selected_fields = [pde_field, *[value for arm in ("output", "diol")
                               for value in fields[f"x{scale_label(scale)}/{arm}"].values() if value is not None]]
            low, high = np.floor(min(value.min() for value in selected_fields)), np.ceil(max(value.max() for value in selected_fields))
            if low == high:
                low, high = low-.5, high+.5
            levels = np.linspace(low, high, 81)
            figure, axes = plt.subplots(2, 3, figsize=(11.5, 7.), squeeze=False, layout="constrained")
            for row_index, arm in enumerate(("output", "diol")):
                group_fields = fields[f"x{scale_label(scale)}/{arm}"]
                for axis, title, values in zip(axes[row_index],
                        ("PDE-MAP reference", "Ensemble MAP", "Mean of member MAPs"),
                        (pde_field, group_fields["ensemble_map"], group_fields["mean_member_maps"])):
                    if values is None:
                        axis.text(.5, .5, "No complete five-member mean", transform=axis.transAxes,
                                  ha="center", va="center", wrap=True, fontsize=9)
                    else:
                        filled = axis.tricontourf(triangulation, values.ravel(), levels=levels, cmap="viridis")
                    axis.set(xlim=(0., 1.), ylim=(0., 1.), aspect="equal", xticks=[], yticks=[],
                             title=f"{method_labels[arm]} — {title}")
            colorbar = figure.colorbar(filled, ax=axes.ravel().tolist(), fraction=.025, pad=.02)
            colorbar.set_label("Log-diffusivity a (shared scale)")
            figure.suptitle(f"x{scale_label(scale)}: ensemble MAP and averaged member MAP fields")
            stem = "memberwise_fields" if len(scales) == 1 else f"memberwise_fields_x{scale_label(scale)}"
            field_files[f"x{scale_label(scale)}"] = _save_figure(figure, output / stem, dpi)
        figure, axes = plt.subplots(1, 2, figsize=(11., 4.3), layout="constrained")
        groups = [(scale, arm) for scale in scales for arm in ("output", "diol")]
        for axis, key, ylabel in zip(axes,
                ("parameter_error_percent_to_PDE_MAP", "true_objective_minus_PDE_MAP"),
                ("Parameter relative FE L2 error to PDE-MAP (%)", "True PDE objective difference ΔJ to PDE-MAP")):
            for index, aggregation in enumerate(("ensemble_map", "mean_member_maps")):
                values = [next(row[key] for row in rows if row["scale"] == scale and row["arm"] == arm
                               and row["aggregation"] == aggregation) for scale, arm in groups]
                positions = np.arange(len(groups)) + (-.18 if index == 0 else .18)
                available = np.asarray([value is not None for value in values])
                axis.bar(positions[available], [value for value in values if value is not None], width=.36,
                         color=("#bb5a24", "#176b87")[index], label=aggregation_labels[aggregation])
                for position in positions[~available]:
                    axis.text(position, .98, "Unavailable", transform=axis.get_xaxis_transform(),
                              ha="center", va="top", rotation=90, fontsize=8)
            axis.axhline(0., color="#777777", linewidth=1., linestyle="--")
            axis.set_xticks(np.arange(len(groups)), [f"{method_labels[arm]}\nx{scale_label(scale)}" for scale, arm in groups])
            axis.set_ylabel(ylabel)
            axis.grid(axis="y", alpha=.2)
            axis.legend(fontsize=8)
        figure.suptitle("Both aggregation orders compared with the same PDE-MAP")
        files = _save_figure(figure, output / "memberwise_comparison", dpi)
    files.update(csv=_write_csv(output / "memberwise_comparison.csv", rows), json=str(summary_path), fields=field_files)
    error_files["csv"] = _write_csv(output / "memberwise_errors.csv", member_error_rows)
    files["member_errors"] = error_files
    files["member_error_statistics_csv"] = _write_csv(output / "memberwise_error_statistics.csv", error_statistics)
    sources.extend({"file": str(member_root / name), "sha256": file_sha256(member_root / name)} for name in
                   ("protocol.json", "all_member_candidates_frozen.json", "all_member_means_frozen.json",
                    "true_validation/protocol.json", "true_validation/report.json"))
    primary_complete = all(row["complete"] for row in error_statistics)
    auxiliary_complete = all(row["status"] == "verified" for row in rows)
    metadata = {"kind": "NRD_memberwise_mean_vs_ensemble_MAP_comparison",
        "status": "complete" if primary_complete and auxiliary_complete else "partial", "mode": mode,
        "primary_statistics_status": "complete" if primary_complete else "partial",
        "auxiliary_verification_status": "complete" if auxiliary_complete else "partial",
        "failures": [{"group": f"x{scale_label(row['scale'])}/{row['arm']}",
                      "status": row["status"], "error": row["error"], "message": row["message"]}
                     for row in rows if row["status"] != "verified"],
        "scales": list(scales), "pde_reference": baseline, "rows": rows, "files": files, "sources": sources,
        "member_error_rows": member_error_rows, "member_error_statistics": error_statistics,
        "primary_statistic": "five selected single-network MAP relative FE L2 errors to PDE-MAP; arithmetic mean and sample variance with ddof=1",
        "variance_units": "relative_fraction_squared; percentage-point-squared values multiply by 10000",
        "error_bars": "sample standard deviation of the five selected-network errors, not a confidence interval",
        "pde_solves": 0, "optimization_runs": 0, "selection_changed": False, "paired_input_checks": paired,
        "mean_definition": "arithmetic mean of five independently selected log-diffusivity MAP fields",
        "objective_definition": "true PDE objective evaluated at the saved mean parameter field, not averaged member objectives",
        "code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in ("plot_results.py", "optimize_risk.py")}}
    atomic_write_json(summary_path, metadata)
    return metadata


def _member_prediction_panels(arrays, group, *, dpi, output):
    """Render nodal fields on the registered uniform P1 mesh, without a solver."""
    states = arrays["member_states"]
    n = states.shape[-1]
    nodes = np.linspace(0., 1., n)
    x, y = np.meshgrid(nodes, nodes, indexing="ij")
    indices = np.arange(n*n).reshape(n, n)
    a, b, c, d = (value.ravel() for value in (indices[:-1, :-1], indices[1:, :-1],
                                            indices[1:, 1:], indices[:-1, 1:]))
    triangulation = tri.Triangulation(x.ravel(), y.ravel(),
                                      np.concatenate((np.column_stack((a, b, c)), np.column_stack((a, c, d)))))
    panels = [*states, arrays["mean_state"], arrays["state_sample_std"], arrays["pde_state"]]
    state_values = np.concatenate([value.ravel() for index, value in enumerate(panels) if index != 6])
    low, high = float(state_values.min()), float(state_values.max())
    if low == high:
        low, high = low-.5, high+.5
    state_levels = np.linspace(np.nextafter(low, -np.inf), np.nextafter(high, np.inf), 65)
    std_high = float(arrays["state_sample_std"].max())
    std_levels = np.linspace(0., max(std_high, np.finfo(float).eps), 65)
    seeds = arrays["seeds"].tolist()
    titles = [f"Member {index+1} · seed {seed}" for index, seed in enumerate(seeds)]
    titles += ["Physical prediction mean", "Pointwise sample SD (ddof=1)", "PDE at the same input"]
    figure = plt.figure(figsize=(12., 7.25), layout="constrained")
    grid = figure.add_gridspec(3, 4, height_ratios=(1., 1., .055))
    for index, (title, values) in enumerate(zip(titles, panels)):
        axis = figure.add_subplot(grid[index//4, index % 4])
        filled = axis.tricontourf(triangulation, values.ravel(),
                                  levels=std_levels if index == 6 else state_levels,
                                  cmap="magma" if index == 6 else "viridis")
        if index == 6:
            spread_filled = filled
        else:
            state_filled = filled
        axis.set(xlim=(0., 1.), ylim=(0., 1.), aspect="equal")
        axis.set_axis_off()
        axis.set_title(title, fontsize=9.5, pad=8)
    cax = figure.add_subplot(grid[2, :2])
    colorbar = figure.colorbar(state_filled, cax=cax, orientation="horizontal")
    colorbar.set_label("PDE solution / surrogate state (shared scale for seven panels)", fontsize=9)
    cax = figure.add_subplot(grid[2, 2:])
    colorbar = figure.colorbar(spread_filled, cax=cax, orientation="horizontal")
    colorbar.set_label("Pointwise sample standard deviation (separate scale)", fontsize=9)
    for axis in figure.axes[-2:]:
        axis.tick_params(labelsize=8)
    method = "FNO" if group.endswith("/output") else "DIOL-FNO"
    figure.suptitle(f"{method} · {group.split('/')[0]}: predictions at the frozen ensemble MAP input", fontsize=14)
    files = _save_figure(figure, output / "state_predictions", dpi)
    return files, {"state_color_range": [low, high], "state_std_color_range": [0., std_high],
                   "state_panels_with_shared_scale": 7, "panel_count": 8, "member_seeds": seeds}


def member_predictions(predictions_dir=None, output_dir=None, *, scales=COMPARISON_SCALES, dpi=250):
    """Plot authenticated member predictions at fixed ensemble MAP inputs.

    PDE references are already saved at those same inputs. No network inference,
    optimization, or PDE solve occurs here; sample spread uses five networks.
    """
    from .optimize_risk import read_member_predictions
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi must be a positive integer")
    scales = normalize_scales(scales)
    root = Path(predictions_dir or DEFAULT_MEMBER_PREDICTIONS).resolve()
    protocol, report = read_member_predictions(root)
    if report.get("status") != "complete":
        raise ValueError("Member prediction plots require a complete authenticated export")
    groups = [f"x{scale_label(scale)}/{arm}" for scale in scales for arm in ("output", "diol")]
    if not set(groups).issubset(report.get("groups", {})):
        raise ValueError("Member prediction export lacks requested scale/method groups")
    output = Path(output_dir or DEFAULT_OUTPUT).resolve()
    if output == DEFAULT_OUTPUT.resolve():
        output /= "member_predictions_at_ensemble_map"
        if set(scales) != set(COMPARISON_SCALES):
            output /= "_vs_".join(f"x{scale_label(scale)}" for scale in scales)
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("Prediction figures must use a directory separate from saved prediction data")
    summary_path = output / "member_predictions.json"
    protocol_hash = canonical_hash(protocol)
    if summary_path.exists():
        previous = _read_json(summary_path)
        if (previous.get("kind") != "NRD_member_predictions_at_ensemble_MAP_plots"
                or previous.get("scales") != list(scales) or previous.get("protocol_hash") != protocol_hash):
            raise ValueError("Refusing to overwrite plots from another prediction export or scale cohort")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Refusing to overwrite an unrecognized nonempty prediction figure directory")
    member_rows, summary_rows, entries = [], [], {}
    metric_keys = ("state_prediction_std_relative_l2", "observation_prediction_std_relative_l2",
                   "mean_state_relative_l2_to_PDE_at_input", "mean_observation_relative_l2_to_PDE_at_input")
    member_keys = ("state_relative_l2_to_mean", "state_relative_l2_to_PDE_at_input",
                   "observation_relative_l2_to_PDE_at_input", "data_misfit")
    for group in groups:
        record = report["groups"][group]
        scale = normalize_scale(float(group.split('/')[0][1:]))
        arm = group.split('/')[1]
        if record.get("scale") != scale or record.get("arm") != arm:
            raise ValueError(f"Prediction group identity mismatch: {group}")
        path = (root / record["arrays_file"]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_sha256(path) != record["arrays_sha256"]:
            raise ValueError(f"Prediction array checksum mismatch: {group}")
        arrays = load_npz(path)
        states, observations, seeds = arrays["member_states"], arrays["member_observations"], arrays["seeds"]
        if (states.ndim != 3 or states.shape[0] != 5 or states.shape[1] != states.shape[2]
                or states.shape[1] < 2 or observations.ndim != 2 or observations.shape[0] != 5
                or seeds.shape != (5,) or not np.issubdtype(seeds.dtype, np.integer) or len(set(seeds.tolist())) != 5):
            raise ValueError(f"Prediction plots require five square fields and matching member observations: {group}")
        shape, count = states.shape[1:], observations.shape[1]
        required = {"mean_state": shape, "state_sample_std": shape, "state_sample_variance": shape,
            "pde_state": shape, "mean_observations": (count,), "observation_sample_std": (count,),
            "observation_sample_variance": (count,), "pde_observations": (count,),
            "observed_data": (count,), "observation_coordinates": (count, 2)}
        if (not np.isfinite(states).all() or not np.isfinite(observations).all()
                or any(arrays[key].shape != expected or not np.isfinite(arrays[key]).all()
                       for key, expected in required.items())):
            raise ValueError(f"Invalid member prediction arrays: {group}")
        for values, prefix in ((states, "state"), (observations, "observation")):
            mean_key = "mean_state" if prefix == "state" else "mean_observations"
            for actual, expected in ((arrays[mean_key], values.mean(axis=0)),
                    (arrays[f"{prefix}_sample_std"], values.std(axis=0, ddof=1)),
                    (arrays[f"{prefix}_sample_variance"], values.var(axis=0, ddof=1))):
                if not np.allclose(actual, expected, rtol=1e-10, atol=1e-13):
                    raise ValueError(f"Saved prediction mean or sample spread is inconsistent: {group}")
        sigma = record.get("noise_std")
        if isinstance(sigma, bool) or not isinstance(sigma, (float, int)) or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError(f"Invalid observation noise standard deviation: {group}")
        members = record.get("members", [])
        if len(members) != 5 or [member["seed"] for member in members] != seeds.tolist():
            raise ValueError(f"Member prediction table does not match saved seeds: {group}")
        common = {"scale": scale, "arm": arm, "selected_start": record["selected_start"]}
        for member in members:
            row = {**common, "seed": member["seed"]}
            for key in member_keys:
                value = _finite_test_metric(member.get(key), key, {"scale": scale, "arm": arm})
                row[key] = value
                if key != "data_misfit":
                    row[key + "_percent"] = 100*value
            member_rows.append(row)
        row = {**common, "member_count": 5, "sample_ddof": 1, "observation_count": count, "noise_std": sigma}
        for key in metric_keys:
            value = _finite_test_metric(record.get(key), key, {"scale": scale, "arm": arm})
            row[key], row[key + "_percent"] = value, 100*value
        summary_rows.append(row)
        entries[group] = (record, arrays, path)
    output.mkdir(parents=True, exist_ok=True)
    files, layouts, sources = {}, {}, []
    style = {"font.family": "DejaVu Sans", "svg.fonttype": "none", "figure.facecolor": "white"}
    with plt.rc_context(style):
        for group, (record, arrays, path) in entries.items():
            target = output / group
            target.mkdir(parents=True, exist_ok=True)
            state_files, layouts[group] = _member_prediction_panels(arrays, group, dpi=dpi, output=target)
            figure, axis = plt.subplots(figsize=(11.5, 4.4), layout="constrained")
            differences = (arrays["member_observations"] - arrays["mean_observations"]) / record["noise_std"]
            for seed, difference in zip(arrays["seeds"], differences):
                axis.plot(np.arange(len(difference)), difference, linewidth=1.05, alpha=.85, label=f"seed {seed}")
            axis.axhline(0., color="#555555", linewidth=.8)
            axis.set(xlabel="Observation index (saved sensor order; zero based)",
                     ylabel="(Member prediction − mean) / noise SD",
                     title=f"{group}: member observation deviations at the same ensemble MAP input")
            axis.grid(axis="y", alpha=.2)
            axis.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.19))
            observation_files = _save_figure(figure, target / "observation_deviations", dpi)
            files[group] = {"state_predictions": state_files, "observation_deviations": observation_files}
            sources.append({"file": str(path), "sha256": record["arrays_sha256"]})
    files["members_csv"] = _write_csv(output / "members.csv", member_rows)
    files["group_summary_csv"] = _write_csv(output / "group_summary.csv", summary_rows)
    files["json"] = str(summary_path)
    metadata = {"kind": "NRD_member_predictions_at_ensemble_MAP_plots", "status": "complete",
        "protocol_hash": protocol_hash, "source_report_hash": canonical_hash(report),
        "source_directory": str(root), "scales": list(scales),
        "groups": groups, "files": files, "sources": sources, "layouts": layouts,
        "members": member_rows, "group_summary": summary_rows, "sample_unit": "network", "sample_ddof": 1,
        "state_spread_definition": "FE L2 norm of pointwise sample SD of five physical predictions divided by the same-input PDE state FE L2 norm",
        "observation_spread_definition": "Euclidean norm of sample SD of five observation predictions divided by the same-input PDE observation norm",
        "spread_is_not": "standard deviation of scalar errors, standard error, or confidence interval",
        "reference_definition": "saved PDE solution evaluated at each frozen ensemble MAP input; not the PDE-MAP input or ground truth",
        "pde_solves": 0, "model_evaluations": 0, "optimization_runs": 0, "selection_changed": False,
        "code_sha256": file_sha256(Path(__file__))}
    atomic_write_json(summary_path, metadata)
    return metadata


def _plot_test_curves(evaluation, scales, output, dpi):
    """Draw mean-prediction errors and predictive SD as separate curve figures."""
    colors = {"diol": "#176b87", "output": "#bb5a24"}
    labels = {"diol": "DIOL-FNO", "output": "FNO"}
    files, accuracy_csv, missing_disagreement = {}, None, []
    rows, accuracy = _ensemble_test_rows(evaluation, scales)
    if rows:
        accuracy_csv = _write_csv(output / "accuracy.csv", accuracy)
        missing_disagreement = [f"x{scale_label(row['scale'])}/{row['training']}" for row in accuracy
                                if row["state_prediction_std_percent"] is None]
        figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained")
        for ax, quantity in zip(axes, ("state", "jvp")):
            for arm in ("diol", "output"):
                selected = sorted((row for row in rows if row["arm"] == arm), key=lambda row: row["scale"])
                ax.plot([row["training_forward_labels"] for row in selected],
                        [100 * row[f"{quantity}_sample_relative_l2_mean"] for row in selected],
                        "o-", color=colors[arm], label=labels[arm])
            ax.set(xlabel="Training forward labels", ylabel="Mean relative FE L2 error (%)",
                   title=f"State ({evaluation['test']['endpoint_count']} endpoints)" if quantity == "state" else "JVP (centered test reference)")
            ax.set_xscale("log", base=2)
            budgets = sorted({row["training_forward_labels"] for row in rows})
            ax.set_xticks(budgets, [f"{value:,}" for value in budgets])
            ax.xaxis.set_minor_locator(ticker.NullLocator())
            ax.set_yscale("log")
            values = [100 * row[f"{quantity}_sample_relative_l2_mean"] for row in rows]
            if min(values) > 0:
                ax.set_ylim(min(values) / 1.2, max(values) * 1.2)
            ax.grid(alpha=.2)
            ax.legend()
        figure.suptitle("Five-member physical ensemble" + (" — smoke" if evaluation["mode"] == "smoke" else ""))
        files["ensemble_test_errors"] = _save_figure(figure, output / "ensemble_test_errors", dpi)
        files["ensemble_test_errors"]["csv"] = _write_csv(output / "ensemble_test_errors.csv", rows)
        spread_columns = ("scale", "training", "labels", "state_prediction_std_percent",
                          "jvp_prediction_std_percent")
        spread_rows = [{key: row[key] for key in spread_columns} for row in accuracy]
        if any(row["state_prediction_std_percent"] is not None for row in spread_rows):
            figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), layout="constrained")
            for ax, quantity in zip(axes, ("state", "jvp")):
                key = f"{quantity}_prediction_std_percent"
                available = [row for row in spread_rows if row[key] is not None]
                for arm in ("diol", "output"):
                    selected = sorted((row for row in available if row["training"] == arm),
                                      key=lambda row: row["scale"])
                    if selected:
                        ax.plot([row["labels"] for row in selected], [row[key] for row in selected],
                                "o-", color=colors[arm], label=labels[arm])
                ax.set(xlabel="Training forward labels",
                       ylabel="Mean relative FE L2 of\npointwise sample SD (%)",
                       title=f"State ({evaluation['test']['endpoint_count']} endpoints)" if quantity == "state" else "JVP (centered test inputs)")
                ax.set_xscale("log", base=2)
                ax.set_xticks(budgets, [f"{value:,}" for value in budgets])
                ax.xaxis.set_minor_locator(ticker.NullLocator())
                # Linear scale retains exact zero disagreement as a measured point.
                maximum = max(row[key] for row in available)
                ax.set_ylim(0, 1.2 * maximum if maximum > 0 else 1.)
                ax.grid(alpha=.2)
                ax.legend()
            title = "Five-member prediction spread (sample SD, denominator 4)"
            if evaluation["mode"] == "smoke":
                title += " — smoke"
            if missing_disagreement:
                title += "\nUnavailable: " + ", ".join(missing_disagreement)
            figure.suptitle(title, fontsize=11)
            figure.supxlabel("Prediction disagreement; not error bars or a confidence interval", fontsize=9)
            name = "ensemble_test_prediction_std"
            files[name] = _save_figure(figure, output / name, dpi)
            files[name]["csv"] = _write_csv(output / f"{name}.csv", spread_rows)
    return files, accuracy_csv, missing_disagreement


def _check_test_plot_cohort(output, scales):
    for name in ("comparison.json", "test_accuracy.json"):
        path = output / name
        if path.exists() and _read_json(path).get("scales") != list(scales):
            raise ValueError("Refusing to overwrite plots from a different scale cohort")


def test_errors(data_dir=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT, *, ensemble_metrics_path=None,
                scales=COMPARISON_SCALES, dpi=250):
    """Write one mean±SD PNG and one CSV of authenticated model-error statistics."""
    from .evaluate_ensembles import member_test_error_statistics

    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi must be a positive integer")
    scales = normalize_scales(scales)
    root, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    source = Path(ensemble_metrics_path).resolve() if ensemble_metrics_path else root / "ensemble_metrics.json"
    if ensemble_metrics_path is None and root.name == "m3_t2p5e-3":
        from .run_experiment import cohort_paths
        source = cohort_paths(root, scales)["evaluation"]
    if not source.is_file():
        raise FileNotFoundError(f"Missing ensemble evaluation: {source}")
    evaluation = _read_json(source)
    statistics = member_test_error_statistics(evaluation)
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
    # budgets = sorted({row["training_forward_labels"] for row in summaries})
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
                
                low = min(row[f"{quantity}_error_mean_percent"] - row[f"{quantity}_error_sample_std_percentage_points"] for row in summaries)
                high = max(row[f"{quantity}_error_mean_percent"] + row[f"{quantity}_error_sample_std_percentage_points"] for row in summaries)
                # ax.set_ylim(min(0, low * 1.1), high * 1.2 if high > 0 else 1.)
                ax.set(xlabel=r"Training data size ($NM$)", ylabel=r"Relative $L_2$ error (%)",
                       title=f"Solution error" if quantity == "state" else f"Jacobian-vector product error")
                ax.set_xscale("log", base=2)
                ax.set_xticks(budgets, [f"{value:,}" for value in budgets])
                ax.xaxis.set_minor_locator(ticker.NullLocator())
                ax.grid(alpha=.25)
                

            dino_data = np.load("data/NRD/poisson_results.npz")
            axes[0].plot(dino_data["n_train_values"], 100*dino_data["dino_mixed_res_l2"], marker="s", linestyle="--", color="C1", label="DINO Mixed Res")
            axes[0].plot(dino_data["n_train_values"], 100*dino_data["dino_subspace_l2"], marker="^", linestyle="--", color="C2", label="DINO KLE-POD")
            axes[0].plot(dino_data["n_train_values"], 100*dino_data["dino_as_l2"], marker="d", linestyle="--", color="C7", label="DINO DIS")
            axes[1].plot(dino_data["n_train_values"], 100*dino_data["dino_mixed_res_jac"], marker="s", linestyle="--", color="C1", label="DINO Mixed Res")
            axes[1].plot(dino_data["n_train_values"], 100*dino_data["dino_subspace_jac"], marker="^", linestyle="--", color="C2", label="DINO KLE-POD")
            axes[1].plot(dino_data["n_train_values"], 100*dino_data["dino_as_jac"], marker="d", linestyle="--", color="C7", label="DINO DIS")
            axes[0].legend()
            # axes[1].legend()

            figure.savefig(files["test_error_mean_std"]["png"], dpi=dpi, facecolor="white")
        finally:
            plt.close(figure)
    _write_csv(Path(files["test_error_statistics"]["csv"]), summaries)
    return {"mode": statistics["mode"], "status": "complete", "scales": list(scales),
            "files": files, "missing": [], "statistics": summaries,
            "member_count": statistics["member_count"], "ddof": statistics["ddof"],
            "statistical_unit": statistics["statistical_unit"],
            "error_bars_are_standard_errors_or_confidence_intervals": False,
            "pde_solves": 0, "model_forward_calls": 0, "training_histories_read": False}


def comparison(data_dir=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT, *, training_root=None,
               ensemble_metrics_path=None, surrogate_results_dir=None, results_dir=DEFAULT_RESULTS,
               scales=COMPARISON_SCALES, dpi=250, additional_surrogate_results_dirs=()):
    """Plot recorded learning curves, test ensemble errors and true-PDE MAP checks.

    Missing products are listed explicitly and their figures are skipped. A
    malformed or changed authenticated artifact raises; no labels are generated.
    Additional directories contribute independently frozen MAP cohorts sharing
    the same data and PDE reference; overlapping groups are rejected.
    """
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi must be a positive integer")
    scales = normalize_scales(scales)
    root, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    cohort = "_".join(f"x{scale_label(scale)}" for scale in scales)
    full_cohort = set(scales) == set(COMPARISON_SCALES)
    if not full_cohort and output == DEFAULT_OUTPUT.resolve():
        output = output / "_vs_".join(f"x{scale_label(scale)}" for scale in scales)
    _check_test_plot_cohort(output, scales)
    training_root = Path(training_root).resolve() if training_root else root / "training"
    ensemble_name = "ensemble_metrics.json" if full_cohort else f"ensemble_metrics_{cohort}.json"
    map_name = "optimization_map_8starts" if full_cohort else f"optimization_map_{cohort}_8starts"
    if root.name == "m3_t2p5e-3":
        from .run_experiment import cohort_paths
        paths = cohort_paths(root, scales)
        ensemble_name, map_name = paths["evaluation"].name, paths["optimization"].name
    ensemble_path = Path(ensemble_metrics_path).resolve() if ensemble_metrics_path else root / ensemble_name
    surrogate_root = Path(surrogate_results_dir).resolve() if surrogate_results_dir else root / map_name
    missing, files, sources = [], {}, []
    accuracy_csv = None
    missing_disagreement = []
    evaluation = _read_evaluation(ensemble_path) if ensemble_path.is_file() else None
    if evaluation is None:
        missing.append(f"Missing ensemble evaluation: {ensemble_path}")
    else:
        if "scales" in evaluation and not set(scales).issubset(evaluation["scales"]):
            raise ValueError("Requested plots include scales outside the ensemble evaluation cohort")
        sources.append({"file": str(ensemble_path), "sha256": file_sha256(ensemble_path)})
    histories, history_sources = _training_histories(training_root, evaluation, scales, missing)
    sources.extend(history_sources)
    map_rows, baseline, map_mode, map_sources, map_cohorts = _map_comparisons(
        [surrogate_root, *additional_surrogate_results_dirs], results_dir, root, evaluation, scales, missing)
    sources.extend(map_sources)
    if (evaluation is not None and evaluation["mode"] == "smoke" or map_mode == "smoke") and output.is_relative_to(DEFAULT_OUTPUT.resolve()):
        raise ValueError("Smoke comparison plots require a separate output directory")
    output.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "DejaVu Sans", "svg.fonttype": "none", "figure.facecolor": "white"}
    colors = {"diol": "#176b87", "output": "#bb5a24"}
    labels = {"diol": "DIOL-FNO", "output": "FNO"}
    with plt.rc_context(style):
        if histories:
            figure, axes = plt.subplots(2, len(scales), figsize=(3.6 * len(scales), 6.4), squeeze=False, layout="constrained")
            if evaluation is not None and evaluation["mode"] == "smoke":
                figure.suptitle("Training and validation — smoke")
            for i, arm in enumerate(("diol", "output")):
                for j, scale in enumerate(scales):
                    ax = axes[i, j]
                    group_rows = [row for row in histories if row["arm"] == arm and row["scale"] == scale]
                    for column, label, color in (("train_total", "Training", colors[arm]),
                                                  ("validation_total", "Validation", "#444444")):
                        epochs = sorted({row["epoch"] for row in group_rows})
                        if epochs:
                            values = [np.mean([row[column] for row in group_rows if row["epoch"] == epoch]) for epoch in epochs]
                            ax.plot(epochs, values, label=label, color=color, linewidth=1.7)
                    ax.set(title=f"{labels[arm]}, x{scale_label(scale)}", xlabel="Epoch", ylabel="Total loss (relative L2 terms)")
                    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
                    ax.set_yscale("log")
                    ax.grid(alpha=.2)
                    if group_rows:
                        ax.legend(fontsize=8)
                    else:
                        ax.text(.5, .5, "Missing", transform=ax.transAxes, ha="center")
            files["training_validation_curves"] = _save_figure(figure, output / "training_validation_curves", dpi)
            files["training_validation_curves"]["csv"] = _write_csv(output / "training_validation_curves.csv", histories)
        if evaluation is not None:
            test_files, accuracy_csv, missing_disagreement = _plot_test_curves(evaluation, scales, output, dpi)
            files.update(test_files)
        if map_rows:
            figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained")
            for ax, key, label in zip(axes, ("true_objective_minus_PDE_MAP", "relative_parameter_l2_to_PDE_MAP"),
                                       ("True PDE objective difference ΔJ to PDE-MAP",
                                        "Parameter relative FE L2 error to PDE-MAP")):
                for arm in ("diol", "output"):
                    selected = sorted((row for row in map_rows if row["arm"] == arm), key=lambda row: row["scale"])
                    ax.plot([row["training_forward_labels"] for row in selected], [row[key] for row in selected],
                            "o-", color=colors[arm], label=labels[arm])
                ax.axhline(baseline[key], color="#333333", linestyle="--", label="PDE-MAP reference (0)")
                ax.set(xlabel="Training forward labels", ylabel=label)
                ax.set_xscale("log", base=2)
                budgets = sorted({row["training_forward_labels"] for row in map_rows})
                ax.set_xticks(budgets, [f"{value:,}" for value in budgets])
                ax.xaxis.set_minor_locator(ticker.NullLocator())
                # A slightly negative objective difference is possible because
                # the reference is a numerical MAP result. Preserve its sign.
                values = [baseline[key], *[row[key] for row in map_rows]]
                lower, upper = min(values), max(values)
                padding = .08 * (upper - lower) if upper > lower else 1.
                ax.set_yscale("linear")
                ax.set_ylim(lower - padding if lower < 0 else 0., upper + padding)
                ax.grid(alpha=.2)
                ax.legend()
            figure.suptitle("Surrogate MAP differences from PDE-MAP" + (" — smoke" if map_mode == "smoke" else ""))
            files["map_comparison"] = _save_figure(figure, output / "map_comparison", dpi)
            files["map_comparison"]["csv"] = _write_csv(output / "map_comparison.csv", map_rows)
    metadata = {"kind": "NRD_training_ensemble_MAP_comparison", "pde_solves": 0,
                "mode": evaluation["mode"] if evaluation is not None else map_mode,
                "scales": list(scales), "files": files, "sources": sources,
                "accuracy_csv": accuracy_csv, "accuracy_units": "percent",
                "prediction_disagreement_missing_groups": missing_disagreement,
                "prediction_disagreement_metric": "mean sample relative FE L2 norm of pointwise member prediction standard deviation (ddof=1); not a confidence interval or error-bar estimate",
                "missing": missing, "status": "partial" if missing else "complete",
                "learning_curve_aggregation": "arithmetic mean across available seed histories at each epoch",
                "primary_test_metric": "mean individual relative FE L2 norm, evaluated after averaging physical member predictions",
                "pde_reference": baseline, "map_cohorts": map_cohorts,
                "map_cohort_aggregation": "union of independently frozen cohorts; selected candidates remain unchanged",
                "code_sha256": {name: file_sha256(Path(__file__).with_name(name))
                                for name in ("plot_results.py", "data_utility.py")}}
    atomic_write_json(output / "comparison.json", metadata)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--visualization_sample", "--visualization-sample", action="store_true",
                       help="Sample one Gaussian input and plot source, input, and state with sensors")
    modes.add_argument("--inversion", action="store_true",
                       help="Plot frozen ensemble MAP fields and saved same-input member objectives; explicit --memberwise-results-dir uses historical field means")
    modes.add_argument("--comparison", action="store_true",
                       help="Plot training/validation curves, ensemble test errors and true-PDE MAP comparisons")
    modes.add_argument("--test-errors", action="store_true",
                       help="Write NRD_test_error_mean_std.png and NRD_test_error_statistics.csv directly in --output-dir")
    modes.add_argument("--risk-comparison", action="store_true",
                       help="Compare saved 0-sigma and 3-sigma candidates using the same PDE-MAP reference")
    modes.add_argument("--memberwise-comparison", action="store_true",
                       help="Compare the mean of five single-network MAP fields with ensemble MAP (default scale: x1)")
    modes.add_argument("--member-predictions", action="store_true",
                       help="Plot saved five-member physical predictions at each frozen ensemble MAP input")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS,
                        help="Existing MAP results for --inversion; its frozen config defines the mesh")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--training-root", type=Path)
    parser.add_argument("--ensemble-metrics", type=Path)
    parser.add_argument("--surrogate-results-dir", type=Path,
                        help="Frozen surrogate MAP root; optional for inversion and inferred for comparison")
    parser.add_argument("--memberwise-results-dir", type=Path,
                        help="Frozen mean-of-member-MAP root for --memberwise-comparison or --inversion")
    parser.add_argument("--member-predictions-dir", type=Path,
                        help="Authenticated same-input prediction export for --member-predictions or --inversion")
    parser.add_argument("--additional-surrogate-results-dir", type=Path, action="append", default=[],
                        help="Additional independently frozen MAP cohort for --comparison; repeatable")
    parser.add_argument("--risk-zero-results-dir", type=Path, action="append", default=[],
                        help="Frozen risk=0 MAP root for --risk-comparison; repeatable")
    parser.add_argument("--risk-three-results-dir", type=Path, action="append", default=[],
                        help="Frozen risk=3 MAP root for --risk-comparison; repeatable")
    parser.add_argument("--scale", type=float, choices=SUPPORTED_SCALES, default=2)
    parser.add_argument("--scales", type=float, nargs="+", choices=SUPPORTED_SCALES,
                        help="Scales shown by comparisons (default: 0.25 0.5 1 2; memberwise: 1)")
    parser.add_argument("--seed", type=int, help="Defaults to the configured seed; change to draw another sample")
    parser.add_argument("--sample-id", type=int, default=0)
    parser.add_argument("--dpi", type=int, default=250)
    args = parser.parse_args(argv)
    if args.scales is None:
        args.scales = [1] if args.memberwise_comparison else list(COMPARISON_SCALES)
    if not any((args.visualization_sample, args.inversion, args.comparison, args.test_errors, args.risk_comparison,
                args.memberwise_comparison, args.member_predictions)):
        parser.print_help()
        return None
    if args.dpi <= 0 or args.sample_id < 0 or (args.seed is not None and args.seed < 0):
        parser.error("dpi must be positive; seed and sample-id must be nonnegative")
    if args.test_errors:
        result = test_errors(args.data_dir, args.output_dir, ensemble_metrics_path=args.ensemble_metrics,
                             scales=args.scales, dpi=args.dpi)
        summary_keys = ("status", "mode", "files", "missing")
    elif args.member_predictions:
        result = member_predictions(args.member_predictions_dir, args.output_dir, scales=args.scales, dpi=args.dpi)
        summary_keys = ("status", "groups", "files")
    elif args.memberwise_comparison:
        result = memberwise_comparison(args.memberwise_results_dir, surrogate_results_dir=args.surrogate_results_dir,
            data_dir=args.data_dir, results_dir=args.results_dir, output_dir=args.output_dir,
            scales=args.scales, dpi=args.dpi)
        summary_keys = ("status", "mode", "files")
    elif args.risk_comparison:
        if not args.risk_zero_results_dir or not args.risk_three_results_dir:
            parser.error("--risk-comparison requires --risk-zero-results-dir and --risk-three-results-dir")
        result = risk_comparison(args.risk_zero_results_dir, args.risk_three_results_dir,
            data_dir=args.data_dir, results_dir=args.results_dir, output_dir=args.output_dir,
            scales=args.scales, dpi=args.dpi)
        summary_keys = ("status", "mode", "files")
    elif args.comparison:
        result = comparison(args.data_dir, args.output_dir, training_root=args.training_root,
                            ensemble_metrics_path=args.ensemble_metrics,
                            surrogate_results_dir=args.surrogate_results_dir, results_dir=args.results_dir,
                            scales=args.scales, dpi=args.dpi,
                            additional_surrogate_results_dirs=args.additional_surrogate_results_dir)
        summary_keys = ("status", "mode", "files", "missing")
    elif args.inversion:
        if args.memberwise_results_dir is not None:
            if args.surrogate_results_dir is not None:
                parser.error("--inversion chooses either --memberwise-results-dir or --surrogate-results-dir")
            result = memberwise_inversion(args.memberwise_results_dir, args.results_dir, args.output_dir,
                                          dpi=args.dpi, scale=args.scale)
            summary_keys = ("status", "mode", "scale", "files", "summaries")
        else:
            result = ensemble_inversion(args.results_dir, args.output_dir, dpi=args.dpi,
                surrogate_results_dir=args.surrogate_results_dir,
                member_predictions_dir=args.member_predictions_dir, scale=args.scale, scales=args.scales,
                additional_surrogate_results_dirs=args.additional_surrogate_results_dir)
            summary_keys = ("status", "mode", "scale", "scales", "files", "errors", "objectives")
    else:
        result = visualization_sample(load_config(args.config), args.output_dir,
                                      seed=args.seed, sample_id=args.sample_id, dpi=args.dpi)
        summary_keys = ("seed", "stream", "sample_id", "observation_count", "solver_quality", "files")
    print(json.dumps({key: result[key] for key in summary_keys}, indent=2))
    return result


if __name__ == "__main__":
    main()
