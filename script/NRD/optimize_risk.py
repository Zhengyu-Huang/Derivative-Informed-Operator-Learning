"""NRD MAP estimation with a Gaussian likelihood and a whitened Gaussian prior.

Use reference to solve the PDE inverse problem from eight fixed starts.
Use search to optimize the five-member surrogate mean from those same starts.
Use verify to evaluate only the selected candidates with the PDE solver.
Use predict-members to inspect individual predictions at those fixed inputs.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "script.NRD"

from .data_utility import (
    DEFAULT_DATA, GaussianFEMPrior, _exclusive_lock, _require, atomic_write_json,
    atomic_write_npz, authenticate_dataset, canonical_hash, file_sha256, inclusion_truth,
    l2_norm_squared, load_config, load_npz, make_solver, normalize_scale, observation_matrix,
    read_json as _json, relocate_records, scale_label, scaled_triple_count as scaled_triple_count,
    validate_config,
)
from .generate_data import generate_inverse_observations
from .map_predictions import (
    DEFAULT_MEMBER_PREDICTIONS, _member_prediction_inputs, export_member_predictions,
    read_member_predictions as read_member_predictions,
)
from .map_records import (
    ARMS, DEFAULT_OUTPUT, N_STARTS, PROJECT_ROOT as PROJECT_ROOT, SCALES, SEEDS, START_STREAM,
    _authenticate, _check_formal_budget, _check_frozen_cohort as _check_frozen_cohort, _cohort,
    _default_output, _freeze, _freeze_arrays, _group_identity, _group_report, _load_models,
    _load_start, _protocol_risk, _read_freeze, _read_start, _read_validation, _reference, _relative_error,
    _relative_path, _source_hashes, _summary, _write_once_json, build_initial_points,
    load_inverse_data, local_search_protocol, read_completed_result, read_frozen_candidates,
    read_true_validation as read_true_validation, reference_config_path, same_problem_config,
)
from .map_solver import (
    MAPObjective, NEWTON_CG_DEFAULTS, SurrogateMAPObjective, _optimizer_settings, minimize_newton_cg,
)
from .train_utility import (
    comparison_training_config, model_root, resolve_model_roots, selection_metadata, validate_algorithm,
)

DEFAULT_DATA_DIR = DEFAULT_DATA
OUTPUT_NAME = "optimize_risk_newton_cg_8starts"

# These physical values define the inverse example, independently of prior draws.
TRUTH_SETTINGS = {
    "kind": "low_annulus_high_square",
    "center": [0.8, 0.2],
    "radii": [0.5, 0.6],
    "square": [0.6, 0.8, 0.2, 0.4],
    "annulus_value": -4.0,
    "square_value": 2.0,
    "background": -2.0,
}


def configure_inverse(config):
    """Resolve the fixed truth before either generation or protocol freezing."""
    config = deepcopy(config)
    config["inverse"]["truth"].update(deepcopy(TRUTH_SETTINGS))
    config["inverse"]["planned_comparison_starts"] = N_STARTS
    return validate_config(config)


def _settings(config, maxiter, gtol):
    maxiter = config["inverse"]["maxiter"] if maxiter is None else maxiter
    return {
        **_optimizer_settings(maxiter, gtol),
        "starts": N_STARTS, "master_seed": config["seed"], "start_stream": START_STREAM,
        "initialization": "zero_then_7_fixed_full_Gaussian_prior_draws",
        "selection": "strictly_converged_first_then_lowest_MAP_objective",
        "fallback": "lowest_finite_endpoint_explicitly_marked_unconverged",
        "failure_policy": "record_failed_start_and_continue_without_replacement",
        "hessian": "initial_Gauss_Newton_then_exact_discrete_reduced_Hessian",
        "trial_failure_policy": "reject_trial_and_backtrack_preserving_accepted_iterate",
    }


def _surrogate_settings(maxiter, gtol):
    return {
        **_optimizer_settings(maxiter, gtol),
        "starts": N_STARTS, "ensemble_size": len(SEEDS), "precision": "float64_real_complex128_spectral",
        "objective": "misfit_of_mean_physical_state_plus_whitened_prior",
        "selection": "strictly_converged_first_then_lowest_surrogate_MAP_objective",
        "hessian": "initial_Gauss_Newton_then_exact_autograd_HVP",
        "ensemble_derivative_execution": "serial_members_with_cross_terms",
    }


def _check_start_budget(limit):
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        raise ValueError("max_new_starts must be a nonnegative integer")


def _solve_start(objective, initial, index, settings, callback=None):
    """Solve one MAP problem and record the common Newton-CG diagnostics."""
    options = {key: settings[key] for key in ("maxiter", "gtol", *NEWTON_CG_DEFAULTS)}
    result = minimize_newton_cg(objective, initial.copy(), callback=callback, **options)
    value, gradient = objective.value_and_grad(result.x)
    gradient_inf = float(np.linalg.norm(gradient, np.inf))
    strict = bool(result.success and gradient_inf <= settings["strict_gradient_inf_threshold"])
    record = {
        "id": index, "status": "converged" if strict else "not_converged",
        "objective": value, "prior": 0.5 * float(result.x @ result.x),
        "gradient_inf": gradient_inf, "strictly_converged": strict,
        "optimizer_success": bool(result.success), "message": str(result.message),
        "iterations": int(result.nit), "optimizer_history": result.history,
        "iteration_diagnostics": result.iteration_diagnostics, "hessian_products": int(result.nhev),
    }
    for key in ("cg_iterations", "failed_trial_evaluations", "negative_curvature_events",
                "descent_fallbacks", "hessian_failures"):
        record[key] = int(getattr(result, key))
    return result, gradient, record


# PDE reference


def _append_event(root, **values):
    with (root / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time_utc": datetime.now(timezone.utc).isoformat(), **values},
                                allow_nan=False) + "\n")


def _optimize_start(objective, initial, index, settings, root, progress):
    history = []
    started = time.perf_counter()
    counters_before = objective.solver.counters.copy()

    def capture(xi, iteration):
        value, gradient = objective.value_and_grad(xi)
        residual = objective.H @ objective.last_state.ravel() - objective.y
        entry = {"iteration": iteration, "objective": value,
                 "misfit": 0.5 * float(residual @ residual) / objective.variance,
                 "prior": 0.5 * float(xi @ xi),
                 "gradient_inf": float(np.linalg.norm(gradient, np.inf)),
                 "forward_calls": objective.forward_calls,
                 "wall_seconds": time.perf_counter() - started}
        history.append(entry)
        _append_event(root, event="iteration", start=index, **entry)
        if progress and iteration % 5 == 0:
            print(f"Start {index + 1}/{N_STARTS}, iteration {iteration}: "
                  f"J={value:.8g}, |grad|inf={entry['gradient_inf']:.3g}", flush=True)

    capture(initial, 0)
    initial_state = objective.last_state.copy()
    result, gradient, record = _solve_start(
        objective, initial, index, settings, callback=lambda xi: capture(xi, len(history)))
    residual = objective.H @ objective.last_state.ravel() - objective.y
    arrays = {"xi": result.x, "log_diffusivity": objective.last_field,
              "state": objective.last_state, "predicted_observations": residual + objective.y,
              "observation_residual": residual, "gradient_xi": gradient,
              "initial_xi": initial, "initial_log_diffusivity": objective.prior.decode(initial),
              "initial_state": initial_state}
    record.update(
        initial_objective=history[0]["objective"],
        misfit=0.5 * float(residual @ residual) / objective.variance,
        optimizer_status=int(result.status), optimizer_function_evaluations=int(result.nfev),
        forward_calls=objective.forward_calls, rejected_trials=int(result.rejected_trials),
        noise_whitened_residual_rms=float(np.linalg.norm(residual) / objective.sigma / np.sqrt(len(residual))),
        pde_quality=objective.last_quality, history=history,
        solver_counters={key: value - counters_before[key] for key, value in objective.solver.counters.items()},
        wall_seconds=time.perf_counter() - started,
    )
    return arrays, record


def run_optimization(config, data_dir=DEFAULT_DATA_DIR, output_dir=None, *,
                     maxiter=None, gtol=1e-6, max_new_starts=None, progress=True):
    """Generate/reuse one noisy observation set and solve all eight fixed starts."""
    config = configure_inverse(config)
    settings = _settings(config, maxiter, gtol)
    _check_start_budget(max_new_starts)
    data_dir = Path(data_dir).resolve()
    root = Path(output_dir).resolve() if output_dir is not None else data_dir / OUTPUT_NAME
    if root == data_dir or root in data_dir.parents:
        raise ValueError("Optimization output must be separate from the inverse data root")
    # Committed observations are authenticated as originally produced, without
    # regenerating them when only optimizer description metadata has changed.
    generation = ({"new_forward_solves": 0} if (data_dir / "inverse.json").exists() else
                  generate_inverse_observations(config, data_dir))
    frozen_config, data, provenance = load_inverse_data(data_dir)
    if not same_problem_config(frozen_config, config):
        raise ValueError("Inverse observations do not match the resolved experiment")
    solver = make_solver(config)
    prior = GaussianFEMPrior(solver, config)
    if not np.array_equal(data["log_diffusivity"], inclusion_truth(solver.nodes, config)):
        raise ValueError("Inverse truth differs from the fixed annulus/square/background")
    initial_points = build_initial_points(prior, config["seed"])
    H = observation_matrix(solver.nodes, data["observation_coordinates"])
    completed = read_completed_result(root, config, settings, data, initial_points, solver, provenance)
    if completed is not None:
        if progress:
            print("Reusing authenticated completed Newton-CG results; no new PDE solves.", flush=True)
        return completed
    protocol = {
        "schema_version": 1, "kind": "PDE_MAP_fixed_8starts", "config": config,
        "truth_settings": TRUTH_SETTINGS, "optimization_settings": settings,
        "inverse_data": provenance, "solver": solver.metadata(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "code_sha256": _source_hashes(surrogate=False),
    }
    protocol_hash = canonical_hash(protocol)
    if root.exists() and not (root / "protocol.json").exists():
        if any(p.name != ".generation.lock" for p in root.iterdir()):
            raise ValueError("Nonempty optimization output has no matching protocol")
    with _exclusive_lock(root):
        protocol_path = root / "protocol.json"
        envelope = {"protocol_hash": protocol_hash, "protocol": protocol}
        _write_once_json(protocol_path, envelope, "Optimization protocol mismatch; use a new output directory")
        inputs = {"observations": _freeze_arrays(root, "observations", data, protocol_hash),
                  "initial_points": _freeze_arrays(root, "initial_points", initial_points, protocol_hash)}
        records = []
        existing = [_load_start(root, i, protocol_hash, prior.dimension, len(solver.nodes)) for i in range(N_STARTS)]
        new_starts = new_calls = 0
        for index, saved in enumerate(existing):
            if saved is not None:
                records.append(saved)
                continue
            if max_new_starts is not None and new_starts >= max_new_starts:
                continue
            objective = MAPObjective(solver, prior, H, data["observations"], float(data["noise_std"]))
            counters_before = solver.counters.copy()
            _append_event(root, event="start", start=index, protocol_hash=protocol_hash)
            path = root / "starts" / f"start_{index:02d}.npz"
            try:
                arrays, record = _optimize_start(objective, initial_points["xi"][index],
                                                 index, settings, root, progress)
                for key, field in (("parameter", "log_diffusivity"), ("state", "state")):
                    denominator = l2_norm_squared(data[field], solver)
                    record[f"relative_{key}_l2_error_to_truth"] = float(np.sqrt(
                        l2_norm_squared(arrays[field] - data[field], solver) / denominator))
                atomic_write_npz(path, **arrays)
                record.update(file=path.relative_to(root).as_posix(), sha256=file_sha256(path))
            except (RuntimeError, ValueError, FloatingPointError) as error:
                record = {"id": index, "status": "failed", "strictly_converged": False,
                          "optimizer_success": False, "forward_calls": objective.forward_calls,
                          "hessian_products": objective.hessian_products,
                          "hessian_linearizations": objective.hessian_linearizations,
                          "solver_counters": {key: value - counters_before[key]
                                              for key, value in solver.counters.items()},
                          "error": type(error).__name__, "message": str(error)}
            record["protocol_hash"] = protocol_hash
            atomic_write_json(path.with_suffix(".json"), record)
            records.append(record)
            new_starts += 1
            new_calls += record["forward_calls"]
            _append_event(root, event="finished", start=index, status=record["status"],
                          forward_calls=record["forward_calls"])
            if progress:
                print(f"Start {index + 1}/{N_STARTS}: {record['status']}; "
                      f"J={record.get('objective')}, {record['message']}", flush=True)
            _summary(root, records, protocol_hash, settings, inputs, generation, new_starts, new_calls)
        return _summary(root, records, protocol_hash, settings, inputs, generation, new_starts, new_calls)

# Surrogate ensemble search and frozen-candidate verification


def _training_inventory(training_dir, groups, data_dir, smoke, *, baseline_training_dir=None):
    # The original source fingerprint remains the scientific dataset identity
    # after materialization, so historical completed checkpoints remain valid.
    _, _, fingerprint = authenticate_dataset(data_dir)
    training_dir, baseline_training_dir = resolve_model_roots(
        data_dir, training_dir, baseline_training_dir)
    selection = selection_metadata(training_dir, baseline_training_dir)
    inventory = {}
    comparison_config = None
    for group in groups:
        scale, arm = _group_identity(group)
        members = []
        group_configuration = None
        for seed in SEEDS:
            root = model_root(arm, training_dir, baseline_training_dir) / f"x{scale_label(scale)}" / arm / f"seed{seed}"
            metrics, envelope = _json(root / "metrics.json"), _json(root / "protocol.json")
            protocol = envelope["protocol"]
            digest = canonical_hash(protocol)
            _require(envelope.get("protocol_hash") == digest == metrics.get("protocol_hash"), f"Training protocol mismatch: {root}")
            _require(normalize_scale(protocol.get("scale")) == scale and protocol.get("arm") == arm
                     and protocol.get("seed") == seed, f"Wrong member identity: {root}")
            validate_algorithm(protocol, arm)
            epochs = protocol.get("epochs")
            _require(metrics.get("status") == "complete" and metrics.get("epochs") == epochs
                     and metrics.get("completed_epochs") == epochs and isinstance(epochs, int) and epochs > 0,
                     f"Member training is incomplete: {root}")
            _require(smoke or epochs == 500, f"Formal search requires 500 training epochs: {root}")
            if not smoke:
                _check_formal_budget(protocol, scale, arm)
            member_configuration = {"training_config": {key: value for key, value in
                protocol.get("training_config", {}).items() if key != "scales"},
                **{key: protocol.get(key) for key in
                   ("normalization", "epochs", "training_samples", "training_forward_labels", "steps_per_epoch")}}
            if group_configuration is None:
                group_configuration = member_configuration
            else:
                _require(member_configuration == group_configuration,
                         "Ensemble members use different training configurations or normalization")
            current_config = comparison_training_config(protocol.get("training_config", {}))
            if comparison_config is None:
                comparison_config = current_config
            else:
                _require(current_config == comparison_config,
                         "Comparison members use different architecture or training hyperparameters")
            _require(protocol.get("dataset_fingerprint") == fingerprint, f"Member trained on different data: {root}")
            _require(metrics.get("best_checkpoint") == "best.pt", f"Unexpected checkpoint name: {root}")
            checkpoint = _authenticate(root / "best.pt", metrics.get("best_checkpoint_sha256"))
            members.append({"seed": seed, "file": str(checkpoint), "sha256": metrics["best_checkpoint_sha256"],
                            "model_selection": selection["arms"][arm],
                            "protocol_hash": digest, "protocol": protocol,
                            "metrics_file": str(root / "metrics.json"), "metrics_sha256": file_sha256(root / "metrics.json")})
        inventory[group] = members
    return inventory, fingerprint


def _save_start(root, index, objective, initial, settings, protocol_hash):
    _protocol_risk(settings)
    started = time.perf_counter()
    try:
        result, gradient, record = _solve_start(objective, initial, index, settings)
        residual = objective.last_prediction - objective.y
        filename = f"starts/start_{index:02d}.npz"
        atomic_write_npz(root / filename, xi=result.x, log_diffusivity=objective.last_field,
                         surrogate_state=objective.last_state, predicted_observations=objective.last_prediction,
                         observation_residual=residual, gradient_xi=gradient, initial_xi=initial)
        record.update(misfit=0.5 * float(residual @ residual) / objective.variance,
                      file=filename, sha256=file_sha256(root / filename))
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, ValueError, FloatingPointError) as error:
        record = {"id": index, "status": "failed", "strictly_converged": False,
                  "optimizer_success": False, "error": type(error).__name__, "message": str(error)}
    record.update(protocol_hash=protocol_hash, counters=dict(objective.counters), wall_seconds=time.perf_counter() - started)
    atomic_write_json(root / "starts" / f"start_{index:02d}.json", record)
    return record


def search(data_dir=DEFAULT_DATA, output_dir=None, *, training_dir=None, baseline_training_dir=None,
           reference_dir=None,
           scales=SCALES, arms=ARMS, device="cpu", maxiter=300, gtol=1e-6, allow_incomplete_training=False,
           max_new_starts=None, progress=True):
    """Optimize each ensemble without PDE solves and freeze all selections together."""
    smoke = bool(allow_incomplete_training)
    selected_cohort, expected = _cohort(scales, arms, formal=not smoke)
    data_dir = Path(data_dir).resolve()
    root = Path(output_dir).resolve() if output_dir is not None else _default_output(data_dir, selected_cohort["scales"])
    training_dir, baseline_training_dir = resolve_model_roots(
        data_dir, training_dir, baseline_training_dir)
    reference_dir = Path(reference_dir).resolve() if reference_dir else data_dir / OUTPUT_NAME
    _require(root != data_dir and root not in data_dir.parents and root != reference_dir,
             "Search output must be separate from inverse/reference inputs")
    if (root / "protocol.json").exists():
        _protocol_risk(_json(root / "protocol.json")["protocol"])
    _check_start_budget(max_new_starts)
    _require(not smoke or (output_dir is not None and root != DEFAULT_OUTPUT.resolve()),
             "Smoke searches require a separate explicit output directory")
    config, data, solver, prior, initial, H, _, identity = _reference(data_dir, reference_dir)
    members, fingerprint = _training_inventory(training_dir, expected, data_dir, smoke,
        baseline_training_dir=baseline_training_dir)
    settings = _surrogate_settings(maxiter, gtol)
    protocol = {"schema_version": 1, "kind": "NRD_surrogate_MAP_ensembles", "config": config,
                "formal_experiment": not smoke, "selected_cohort": selected_cohort, "risk": 0,
                "expected_groups": expected, "members": members,
                "model_selection": selection_metadata(training_dir, baseline_training_dir),
                "dataset_fingerprint": fingerprint, "reference": identity, "optimization_settings": settings,
                "device": str(torch.device(device)), "source_sha256": _source_hashes(),
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__}}
    digest = canonical_hash(protocol)
    if root.exists() and not (root / "protocol.json").exists():
        _require(not any(root.iterdir()), "Nonempty output has no surrogate protocol")
    new_starts = 0
    with _exclusive_lock(root):
        if (root / "all_candidates_frozen.json").exists():
            saved, _, _ = _read_freeze(root)
            saved = local_search_protocol(saved)
            _protocol_risk(saved)
            for key in ("config", "formal_experiment", "expected_groups", "members", "dataset_fingerprint", "reference", "optimization_settings"):
                _require(saved.get(key) == protocol[key], f"Completed search {key} differs from the requested cohort")
            _require(saved.get("model_selection") == protocol.get("model_selection"),
                     "Completed search model selection differs from the requested cohort")
            # A complete historical run is read-only: today's device/source
            # versions must not be substituted into its frozen provenance.
            return {"status": "frozen", "new_starts": 0, "output_dir": str(root), "pde_forward_solves": 0,
                    "formal_experiment": saved["formal_experiment"], "selected_cohort": selected_cohort, "risk": 0}
        envelope = {"protocol": protocol, "protocol_hash": digest}
        _write_once_json(root / "protocol.json", envelope, "Search protocol changed; use a new output directory")
        for group in expected:
            directory = root / group
            records = [_read_start(directory, index, digest, initial["xi"][index], prior, H, data, settings) for index in range(N_STARTS)]
            pending = [index for index, record in enumerate(records) if record is None]
            if max_new_starts is not None:
                pending = pending[:max(0, max_new_starts - new_starts)]
            if pending:
                models = _load_models(members[group], device)
                try:
                    for index in pending:
                        objective = SurrogateMAPObjective(models, prior, H, data["observations"], float(data["noise_std"]), device)
                        records[index] = _save_start(directory, index, objective, initial["xi"][index], settings, digest)
                        new_starts += 1
                        _group_report(directory, [record for record in records if record is not None], digest, group, settings)
                        if progress:
                            print(f"Surrogate MAP {group} start {index}: {records[index]['status']}, J={records[index].get('objective')}", flush=True)
                        del objective
                finally:
                    del models
                    gc.collect()
                    if torch.device(device).type == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
            elif all(record is not None for record in records):
                _group_report(directory, records, digest, group, settings)
        _require(solver.counters["forward_solves"] == 0, "Search unexpectedly used the PDE solver")
        frozen = _freeze(root, protocol, digest, initial, prior, H, data)
    return {"status": "frozen" if frozen else "partial", "new_starts": new_starts,
            "output_dir": str(root), "pde_forward_solves": 0, "formal_experiment": not smoke,
            "selected_cohort": selected_cohort, "risk": 0}


def verify(output_dir=None, *, progress=True):
    """Evaluate the frozen candidates with the PDE without changing the selection."""
    root = Path(output_dir).resolve() if output_dir is not None else _default_output(DEFAULT_DATA, SCALES)
    protocol, frozen, freeze_hash = _read_freeze(root)
    _protocol_risk(protocol)
    reference = relocate_records(protocol["reference"])
    _, data, solver, prior, _, H, pde_map, identity = _reference(
        Path(reference["data_dir"]), Path(reference["reference_dir"]))
    _require(identity == reference, "Reference observations, initial points, or PDE MAP changed after search")
    validation = root / "true_validation"
    if (validation / "report.json").exists():
        return _read_validation(root, protocol, frozen, freeze_hash)
    validation_protocol = {"freeze_hash": freeze_hash, "reference": protocol["reference"], "source_sha256": _source_hashes(),
                           "selection_is_immutable": True, "formal_experiment": protocol["formal_experiment"], "risk": 0}
    validation_digest = canonical_hash(validation_protocol)
    records = {}
    with _exclusive_lock(root):
        path = validation / "protocol.json"
        envelope = {"protocol": validation_protocol, "protocol_hash": validation_digest}
        _write_once_json(path, envelope, "True validation protocol changed; preserve the previous verification")
        for group, selected in frozen["groups"].items():
            directory = validation / group
            commit_path = directory / "metrics.json"
            if commit_path.exists():
                record = _json(commit_path)
                _require(record.get("protocol_hash") == validation_digest and record.get("group") == group,
                         "Invalid existing true validation record")
                if record.get("file"):
                    _authenticate(directory / record["file"], record["sha256"])
                records[group] = record
                continue
            record = {"group": group, "protocol_hash": validation_digest, "risk": 0,
                      "selected_start": selected["selected_start"], "selection_changed": False}
            if selected["map_file"] is None:
                record.update(status="no_finite_surrogate_candidate", forward_solves=0)
            else:
                candidate = load_npz(_relative_path(root, selected["map_file"]))
                _require(np.allclose(candidate["log_diffusivity"], prior.decode(candidate["xi"]),
                                    rtol=1e-11, atol=1e-12), "Frozen candidate field differs from xi")
                objective = MAPObjective(solver, prior, H, data["observations"], float(data["noise_std"]))
                before = solver.counters.copy()
                try:
                    value, gradient = objective.value_and_grad(candidate["xi"])
                    residual = H @ objective.last_state.ravel() - data["observations"]
                    prediction = residual + data["observations"]
                    penalty = 0.5 * float(candidate["xi"] @ candidate["xi"])
                    reference_residual = H @ pde_map["state"].ravel() - data["observations"]
                    reference_value = 0.5 * float(reference_residual @ reference_residual) / objective.variance + 0.5 * float(pde_map["xi"] @ pde_map["xi"])
                    record.update(status="verified", true_objective=value, true_misfit=value - penalty, prior=penalty,
                        surrogate_objective=selected["selected_objective"], true_objective_minus_PDE_MAP=value - reference_value,
                        true_gradient_inf=float(np.linalg.norm(gradient, np.inf)),
                        noise_whitened_residual_rms=float(np.linalg.norm(residual) / objective.sigma / np.sqrt(len(residual))),
                        relative_parameter_l2_to_PDE_MAP=_relative_error(candidate["log_diffusivity"], pde_map["log_diffusivity"], solver),
                        relative_parameter_l2_to_truth=_relative_error(candidate["log_diffusivity"], data["log_diffusivity"], solver),
                        relative_state_l2_to_truth=_relative_error(objective.last_state, data["state"], solver),
                        relative_surrogate_state_l2_error=_relative_error(candidate["surrogate_state"], objective.last_state, solver),
                        relative_surrogate_sensor_error=_relative_error(candidate["predicted_observations"], prediction),
                        relative_sensor_error_to_clean_truth=_relative_error(prediction, data["clean_observations"]),
                        relative_gradient_xi_error=_relative_error(candidate["gradient_xi"], gradient),
                        pde_quality=objective.last_quality)
                    atomic_write_npz(directory / "pde_check.npz", xi=candidate["xi"], log_diffusivity=objective.last_field,
                                     state=objective.last_state, predicted_observations=prediction,
                                     observation_residual=residual, gradient_xi=gradient)
                    record.update(file="pde_check.npz", sha256=file_sha256(directory / "pde_check.npz"))
                except (RuntimeError, ValueError, FloatingPointError) as error:
                    record.update(status="PDE_verification_failed", error=type(error).__name__, message=str(error))
                record["forward_solves"] = objective.forward_calls
                record["solver_counters"] = {key: value - before[key] for key, value in solver.counters.items()}
            atomic_write_json(commit_path, record)
            records[group] = record
            if progress:
                print(f"True PDE validation {group}: {record['status']}", flush=True)
        report = {"protocol_hash": validation_digest, "freeze_hash": freeze_hash,
                  "formal_experiment": protocol["formal_experiment"], "groups": records, "risk": 0,
                  "status": "complete", "selection_changed": False,
                  "verified_groups": sum(record["status"] == "verified" for record in records.values()),
                  "total_forward_solves": sum(record["forward_solves"] for record in records.values()),
                  "cost_note": "Counts cover committed per-group verifications; a process interruption before commit may cause extra work on retry."}
        atomic_write_json(validation / "report.json", report)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    predictions = commands.add_parser("predict-members", help="Save five predictions at each already frozen ensemble MAP input")
    predictions.add_argument("--results-dirs", dest="result_dirs", nargs="+", type=Path, required=True)
    predictions.add_argument("--output-root", "--output-dir", dest="output_dir", type=Path, default=DEFAULT_MEMBER_PREDICTIONS)
    predictions.add_argument("--device", default="cpu")
    predictions.add_argument("--dry-run", action="store_true")
    predictions.add_argument("--quiet", action="store_true")
    reference = commands.add_parser("reference", help="Compute or authenticate the fixed eight-start PDE MAP baseline")
    reference.add_argument("--config", type=Path,
                           help="Default: saved inverse/triple configuration, or nrd_triples.json for a fresh root")
    reference.add_argument("--data-dir", "--data-root", dest="data_dir", type=Path, default=DEFAULT_DATA_DIR)
    reference.add_argument("--output-root", "--output-dir", dest="output_dir", type=Path,
                           help="Default: DATA_DIR/optimize_risk_newton_cg_8starts")
    reference.add_argument("--maxiter", type=int, help="Per-start iteration limit; defaults to frozen configuration")
    reference.add_argument("--gtol", type=float, default=1e-6)
    reference.add_argument("--max-new-starts", type=int)
    search_parser = commands.add_parser("search", help="Freeze surrogate-only eight-start MAP searches")
    search_parser.add_argument("--data-dir", "--data-root", dest="data_dir", type=Path, default=DEFAULT_DATA)
    search_parser.add_argument("--output-root", "--output-dir", dest="output_dir", type=Path,
                               help="Default: selected cohort's optimization_map directory under DATA_DIR")
    search_parser.add_argument("--training-root", "--training-dir", dest="training_dir", type=Path)
    search_parser.add_argument("--baseline-training-root", "--baseline-training-dir", dest="baseline_training_dir", type=Path)
    search_parser.add_argument("--reference-dir", type=Path)
    search_parser.add_argument("--scales", type=lambda value: normalize_scale(float(value)), nargs="+", default=list(SCALES),
                               help="Default cohort: 0.25 0.5 1 2")
    search_parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS),
                               help="Formal searches require both output and diol")
    search_parser.add_argument("--device", default="cpu")
    search_parser.add_argument("--maxiter", type=int, default=300)
    search_parser.add_argument("--gtol", type=float, default=1e-6)
    search_parser.add_argument("--max-new-starts", type=int)
    search_parser.add_argument("--allow-incomplete-training", action="store_true",
                               help="Smoke only: completed shorter training, in a separate output directory")
    verify_parser = commands.add_parser("verify", help="Evaluate only globally frozen candidates with the real PDE")
    verify_parser.add_argument("--output-root", "--output-dir", dest="output_dir", type=Path,
                               help="Default: the four-scale standard MAP output directory")
    for command in (reference, search_parser, verify_parser):
        command.add_argument("--dry-run", action="store_true", help="Show the plan without loading models or solving a PDE")
        command.add_argument("--quiet", action="store_true", help="Omit progress messages")
    return parser


def main(argv=None):
    args = vars(build_parser().parse_args(argv))
    command, dry_run = args.pop("command"), args.pop("dry_run")
    args["progress"] = not args.pop("quiet")
    if command == "predict-members":
        if dry_run:
            specification, contexts = _member_prediction_inputs(args["result_dirs"])
            result = {"command": command, "planning_only": True, "inputs_authenticated": True,
                      "groups": list(contexts), "planned_member_forward_calls": len(SEEDS) * len(contexts),
                      "input_kind": specification["input_kind"], "optimization_calls": 0,
                      "pde_forward_solves": 0, "models_loaded": False,
                      "output_dir": str(args["output_dir"].resolve())}
        else:
            result = export_member_predictions(**args)
    elif command == "reference":
        config = load_config(reference_config_path(args["data_dir"], args.pop("config")))
        if dry_run:
            settings = _settings(configure_inverse(config), args["maxiter"], args["gtol"])
            result = {"command": command, "planning_only": True, "starts": N_STARTS,
                      "objective": "Gaussian likelihood misfit plus whitened Gaussian prior",
                      "optimization_settings": settings,
                      "output_dir": str(Path(args["output_dir"] or Path(args["data_dir"]) / OUTPUT_NAME).resolve()),
                      "pde_forward_solves": 0, "models_loaded": False}
        else:
            result = run_optimization(config, **args)
    elif command == "search":
        if dry_run:
            cohort, groups = _cohort(args["scales"], args["arms"], formal=not args["allow_incomplete_training"])
            settings = _surrogate_settings(args["maxiter"], args["gtol"])
            training_dir, baseline_training_dir = resolve_model_roots(
                args["data_dir"], args["training_dir"], args["baseline_training_dir"])
            result = {"command": command, "planning_only": True, "inputs_authenticated": False,
                      "selected_cohort": cohort, "groups": groups, "starts_per_group": N_STARTS,
                      "total_starts": N_STARTS * len(groups), "ensemble_size": len(SEEDS),
                      "optimization_settings": settings,
                      "output_dir": str(Path(args["output_dir"] or _default_output(args["data_dir"], cohort["scales"])).resolve()),
                      "training_dir": str(training_dir),
                      "model_selection": selection_metadata(training_dir, baseline_training_dir),
                      "pde_forward_solves": 0, "models_loaded": False}
        else:
            result = search(**args)
    else:
        if dry_run:
            output = args["output_dir"] or _default_output(DEFAULT_DATA, SCALES)
            protocol, frozen, digest = read_frozen_candidates(output)
            _protocol_risk(protocol)
            result = {"command": command, "planning_only": True, "global_freeze_valid": True,
                      "freeze_hash": digest, "groups": list(frozen["groups"]),
                      "formal_experiment": protocol["formal_experiment"],
                      "output_dir": str(Path(output).resolve()),
                      "pde_forward_solves": 0, "models_loaded": False}
        else:
            result = verify(**args)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
