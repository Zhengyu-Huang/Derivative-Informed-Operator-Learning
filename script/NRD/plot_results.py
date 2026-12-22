"""Plot NRD results in the selected dataset's figures directory.

Only --visualization-sample performs a forward solve. Use --seed 123 for
the manuscript sample. --test-errors reads per-model test means, including
DIOL-only sweeps with a shared FNO baseline. --comparison and --inversion
read saved ensemble and MAP results.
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
    DEFAULT_CONFIG, DEFAULT_DATA, SUPPORTED_SCALES, atomic_write_json, canonical_hash,
    dataset_arms, file_sha256, GaussianFEMPrior, load_config, load_npz, make_solver,
    normalize_scale, normalize_scales, observation_matrix, resolve_data_dir, saved_path,
    scale_label, sensor_coordinates,
)
from .train_utility import resolve_model_roots, validate_algorithm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = DEFAULT_DATA / "figures"
DEFAULT_RESULTS = DEFAULT_DATA / "optimize_risk_newton_cg_8starts"
DEFAULT_SURROGATE = DEFAULT_DATA / "optimization_map_8starts"
DEFAULT_MEMBER_PREDICTIONS = DEFAULT_DATA / "member_predictions_at_ensemble_map"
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
                    or not Path(statistics["file"]).is_absolute() or not saved_path(statistics["file"]).is_file()
                    or file_sha256(saved_path(statistics["file"])) != statistics.get("sha256")):
                raise ValueError("Evaluation prediction statistics checksum mismatch")
        for member in entry["members"]:
            if "protocol_file" in member:
                protocol_path = saved_path(member["protocol_file"])
                if file_sha256(protocol_path) != member["protocol_file_sha256"]:
                    raise ValueError(f"Evaluation training protocol checksum mismatch: {protocol_path}")
                envelope = _read_json(protocol_path)
                protocol = envelope["protocol"]
                if canonical_hash(protocol) != member["protocol_hash"] or protocol.get("arm") != entry["arm"]:
                    raise ValueError(f"Evaluation training protocol mismatch: {protocol_path}")
                validate_algorithm(protocol, entry["arm"])
            for key, hash_key in (("checkpoint", "checkpoint_sha256"), ("metrics_file", "metrics_sha256"),
                                  ("history_file", "history_sha256")):
                if key == "history_file" and not authenticate_history:
                    continue
                if key in member and file_sha256(saved_path(member[key])) != member[hash_key]:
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


def _training_histories(training_root, baseline_training_root, evaluation, scales, missing):
    rows, sources = [], []
    members = ([member for entry in evaluation["results"] for member in entry["members"]]
               if evaluation is not None else [])
    if evaluation is None:
        from .evaluate_ensembles import SEEDS
        for scale in scales:
            for arm in ("diol", "output"):
                for seed in SEEDS:
                    model_root = training_root if arm == "diol" else baseline_training_root
                    directory = model_root / f"x{scale_label(scale)}" / arm / f"seed{seed}"
                    names = ("metrics.json", "protocol.json", "history.json", "best.pt")
                    if any(not (directory / name).is_file() for name in names):
                        missing.append(f"Missing completed training history: {directory}")
                        continue
                    metrics, envelope = _read_json(directory / "metrics.json"), _read_json(directory / "protocol.json")
                    if metrics.get("status") != "complete":
                        missing.append(f"Training is not complete: {directory}")
                        continue
                    validate_algorithm(envelope["protocol"], arm)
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
        path = saved_path(member["history_file"])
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


def _check_evaluation_map_members(evaluation, members, group):
    """Bind plotted test and inverse results to the same trained networks.

    Checkpoints may be copied or stored under separate roots; their content and
    complete training protocols, including the derivative algorithm, must agree.
    """
    evaluated = evaluation["members"]
    by_seed = {member.get("seed"): member for member in evaluated}
    inverse_by_seed = {member.get("seed"): member for member in members}
    if (len(by_seed) != len(evaluated) or len(inverse_by_seed) != len(members)
            or set(by_seed) != set(inverse_by_seed)):
        raise ValueError(f"MAP and ensemble evaluation member identities differ for {group}")
    for seed, member in inverse_by_seed.items():
        tested = by_seed[seed]
        protocol = member.get("protocol")
        digest = canonical_hash(protocol) if isinstance(protocol, dict) else None
        if (not isinstance(member.get("sha256"), str)
                or tested.get("checkpoint_sha256") != member["sha256"]
                or digest is None or member.get("protocol_hash", digest) != digest
                or tested.get("protocol_hash") != digest):
            raise ValueError(
                f"MAP and ensemble evaluation checkpoint/training protocol differ for {group} seed {seed}")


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
        if reference_data is not None and saved_path(reference_data) != Path(data_dir).resolve():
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
                if matching is not None and "members" in matching and members:
                    _check_evaluation_map_members(matching, members, group)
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


def ensemble_inversion(results_dir=DEFAULT_RESULTS, output_dir=None, *,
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
    titles = ("Truth", "MAP reference",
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
    output = Path(output_dir or root.parent / "figures").resolve()
    if output == root.parent / "figures" or output == DEFAULT_OUTPUT.resolve():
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


def _evaluation_path(root, scales):
    full = root / "ensemble_metrics.json"
    if full.is_file() or set(scales) == set(COMPARISON_SCALES):
        return full
    cohort = "_".join(f"x{scale_label(scale)}" for scale in scales)
    return root / f"ensemble_metrics_{cohort}.json"


def test_errors(data_dir=DEFAULT_DATA, output_dir=None, *, ensemble_metrics_path=None,
                scales=COMPARISON_SCALES, dpi=250):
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
                

            dino_data = np.load(PROJECT_ROOT / "data/NRD/poisson_results.npz")
            axes[0].plot(dino_data["n_train_values"], 100*dino_data["dino_mixed_res_l2"], marker="s", linestyle="--", color="C1", label="DIFNO Mixed Res")
            axes[0].plot(dino_data["n_train_values"], 100*dino_data["dino_subspace_l2"], marker="^", linestyle="--", color="C2", label="DIFNO KLE-POD")
            axes[0].plot(dino_data["n_train_values"], 100*dino_data["dino_as_l2"], marker="d", linestyle="--", color="C7", label="DIFNO DIS")
            axes[1].plot(dino_data["n_train_values"], 100*dino_data["dino_mixed_res_jac"], marker="s", linestyle="--", color="C1", label="DIFNO Mixed Res")
            axes[1].plot(dino_data["n_train_values"], 100*dino_data["dino_subspace_jac"], marker="^", linestyle="--", color="C2", label="DIFNO KLE-POD")
            axes[1].plot(dino_data["n_train_values"], 100*dino_data["dino_as_jac"], marker="d", linestyle="--", color="C7", label="DIFNO DIS")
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
            "pde_solves": 0, "model_forward_calls": 0,
            "training_histories_read": statistics.get("training_histories_read", False)}


def comparison(data_dir=DEFAULT_DATA, output_dir=None, *, training_root=None, baseline_training_root=None,
               ensemble_metrics_path=None, surrogate_results_dir=None, results_dir=None,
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
    root = Path(data_dir).resolve()
    output = Path(output_dir or root / "figures").resolve()
    full_cohort = set(scales) == set(COMPARISON_SCALES)
    if not full_cohort and output == root / "figures":
        output = output / "_vs_".join(f"x{scale_label(scale)}" for scale in scales)
    _check_test_plot_cohort(output, scales)
    results_dir = Path(results_dir or root / "optimize_risk_newton_cg_8starts").resolve()
    training_root, baseline_training_root = resolve_model_roots(root, training_root, baseline_training_root)
    ensemble_path = Path(ensemble_metrics_path or _evaluation_path(root, scales)).resolve()
    surrogate_root = Path(surrogate_results_dir or root / "optimization_map_8starts").resolve()
    missing, files, sources = [], {}, []
    accuracy_csv = None
    missing_disagreement = []
    evaluation = _read_evaluation(ensemble_path) if ensemble_path.is_file() else None
    if evaluation is None:
        missing.append(f"Missing ensemble evaluation: {ensemble_path}")
    else:
        if "data_dir" in evaluation and saved_path(evaluation["data_dir"]) != root:
            raise ValueError("The selected evaluation uses a different dataset")
        if "scales" in evaluation and not set(scales).issubset(evaluation["scales"]):
            raise ValueError("Requested plots include scales outside the ensemble evaluation cohort")
        sources.append({"file": str(ensemble_path), "sha256": file_sha256(ensemble_path)})
    histories, history_sources = _training_histories(training_root, baseline_training_root, evaluation, scales, missing)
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
                       help="Plot frozen ensemble MAP fields and saved same-input member objectives")
    modes.add_argument("--comparison", action="store_true",
                       help="Plot training/validation curves, ensemble test errors and true-PDE MAP comparisons")
    modes.add_argument("--test-errors", action="store_true",
                       help="Write NRD_test_error_mean_std.png and NRD_test_error_statistics.csv directly in --output-dir")
    modes.add_argument("--member-predictions", action="store_true",
                       help="Plot saved five-member physical predictions at each frozen ensemble MAP input")
    parser.add_argument("--config", type=Path, help="Override DATA_DIR/triples_config.input.json for the sample plot")
    parser.add_argument("--output-dir", type=Path, help="Figure directory (default: DATA_DIR/figures)")
    parser.add_argument("--results-dir", type=Path,
                        help="Existing MAP results for --inversion; its frozen config defines the mesh")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--M", type=int, help="Select the NRD dataset by OU group size")
    parser.add_argument("--t", type=float, help="Select the NRD dataset by OU time")
    parser.add_argument("--training-root", type=Path)
    parser.add_argument("--baseline-training-root", type=Path)
    parser.add_argument("--ensemble-metrics", type=Path)
    parser.add_argument("--surrogate-results-dir", type=Path,
                        help="Frozen surrogate MAP root; optional for inversion and inferred for comparison")
    parser.add_argument("--member-predictions-dir", type=Path,
                        help="Authenticated same-input prediction export for --member-predictions or --inversion")
    parser.add_argument("--additional-surrogate-results-dir", type=Path, action="append", default=[],
                        help="Additional independently frozen MAP cohort for --comparison; repeatable")
    parser.add_argument("--scale", type=float, choices=SUPPORTED_SCALES, default=2)
    parser.add_argument("--scales", type=float, nargs="+", choices=SUPPORTED_SCALES,
                        help="Scales shown by comparisons (default: 0.25 0.5 1 2)")
    parser.add_argument("--seed", type=int, help="Defaults to the configured seed; change to draw another sample")
    parser.add_argument("--sample-id", type=int, default=0)
    parser.add_argument("--dpi", type=int, default=250)
    args = parser.parse_args(argv)
    if args.scales is None:
        args.scales = list(COMPARISON_SCALES)
    if not any((args.visualization_sample, args.inversion, args.comparison, args.test_errors, args.member_predictions)):
        parser.print_help()
        return None
    if args.dpi <= 0 or args.sample_id < 0 or (args.seed is not None and args.seed < 0):
        parser.error("dpi must be positive; seed and sample-id must be nonnegative")
    selected_case = any(value is not None for value in (args.data_dir, args.M, args.t))
    args.data_dir = resolve_data_dir(args.data_dir, args.M, args.t)
    args.output_dir = args.output_dir or args.data_dir / "figures"
    args.results_dir = args.results_dir or args.data_dir / "optimize_risk_newton_cg_8starts"
    if args.member_predictions or (args.inversion and selected_case):
        args.member_predictions_dir = args.member_predictions_dir or args.data_dir / "member_predictions_at_ensemble_map"
    if args.inversion and selected_case:
        args.surrogate_results_dir = args.surrogate_results_dir or args.data_dir / "optimization_map_8starts"
    if args.test_errors:
        result = test_errors(args.data_dir, args.output_dir, ensemble_metrics_path=args.ensemble_metrics,
                             scales=args.scales, dpi=args.dpi)
        summary_keys = ("status", "mode", "files", "missing")
    elif args.member_predictions:
        result = member_predictions(args.member_predictions_dir, args.output_dir, scales=args.scales, dpi=args.dpi)
        summary_keys = ("status", "groups", "files")
    elif args.comparison:
        result = comparison(args.data_dir, args.output_dir, training_root=args.training_root,
                            baseline_training_root=args.baseline_training_root,
                            ensemble_metrics_path=args.ensemble_metrics,
                            surrogate_results_dir=args.surrogate_results_dir, results_dir=args.results_dir,
                            scales=args.scales, dpi=args.dpi,
                            additional_surrogate_results_dirs=args.additional_surrogate_results_dir)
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
