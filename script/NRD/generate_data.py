"""Generate NRD data for operator learning and Bayesian inversion.

Training and DIOL validation use M correlated OU neighbors per group. FNO
validation uses independent samples. Tests use a center and two perturbations
along a normalized prior draw. The base of an OU group needs no PDE solve.

Run with --triples, --subsets or --verify. Storage, restart checks and
training-label reuse are handled by shard_io.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing
import platform
import sys
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import islice
from pathlib import Path

import numpy as np
import scipy

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "script.NRD"

from . import shard_io
from .data_utility import (
    DEFAULT_CONFIG,
    GaussianFEMPrior,
    _exclusive_lock,
    atomic_write_json,
    atomic_write_npz,
    canonical_hash,
    case_name,
    dataset_arms,
    file_sha256,
    inclusion_truth,
    is_main,
    load_config,
    make_solver,
    normalized_test,
    observation_matrix,
    ou_neighbors,
    read_json,
    resolve_data_dir,
    sensor_coordinates,
    split_group_size,
    split_names,
    standard_normal,
    test_references,
    training_construction,
    training_group_size,
    validate_config,
)
from .shard_io import ledger_summary as _triple_ledger_summary
from .shard_io import read_record as _triple_verified_record

_PRODUCER_FILES = ("generate_data.py", "data_utility.py", "fem_solver.py", "shard_io.py")
_TRIPLE_WORKER = None


def triple_streams(config):
    """Assign disjoint Gaussian draws to the base and innovations in each split."""
    streams = {
        "train": [10, 11, 12, 13], "validation": [20, 21, 22, 23],
        "validation_output": [50, 51, 52, 53], "test": [30, 31],
    }
    members = training_group_size(config)
    # Preserve all historical draws and couple the first neighbors across M.
    # Extra innovations use disjoint even/odd streams above the reserved IDs.
    for offset, split in enumerate(("train", "validation")):
        streams[split] = streams[split][:members + 1]
        streams[split].extend(1000 + offset + 2 * index for index in range(max(0, members - 3)))
    return {split: streams[split] for split in split_names(config)}


def _triple_sample_candidate(prior, config, split, candidate_id):
    """Draw one group and return its fields, innovations and base field."""
    data = config["data"]["triple_dataset"]
    seed, streams = config["seed"], triple_streams(config)[split]
    if split == "test":
        center = prior.sample(seed, streams[0], candidate_id)
        direction = prior.sample(seed, streams[1], candidate_id)
        fields = normalized_test(center, direction, prior.mass, data["test_distance"])
        return fields, direction[None], center

    t = float(data.get(f"{split}_time", data["train_time"]))
    if split == "validation_output":
        # As in FNO training, take the first neighbor of each independent group.
        groups = [ou_neighbors(prior, seed, streams, 3 * candidate_id + j, t) for j in range(3)]
        fields = np.stack([neighbors[0] for neighbors, _, _ in groups])
        noise = np.stack([innovations[0] for _, innovations, _ in groups])
        return fields, noise, fields[0]
    return ou_neighbors(prior, seed, streams, candidate_id, t)


def _triple_quality_policy(config):
    if training_group_size(config) == 3:
        return "require_all_three_converged_residual_and_finite"
    return "require_all_members_converged_residual_and_finite"


def _sampling_metadata(config, split):
    """Use the same member order in the sampling plan and each saved shard."""
    if split == "test":
        return {"member_order": ["center", "minus", "plus"],
                "sampling_kind": "normalized_FE_L2_centered_symmetric"}
    if split == "validation_output":
        return {"member_order": [f"independent_point_{j + 1}" for j in range(3)],
                "sampling_kind": "independent_first_neighbors_grouped_for_storage"}
    members = training_group_size(config)
    kind = "stationary_OU_three_neighbors_without_base" if members == 3 else "stationary_OU_neighbors_without_base"
    return {"member_order": [f"OU_neighbor_{j + 1}" for j in range(members)], "sampling_kind": kind}


def _triple_integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def configure_sampling(config, *, M=None, t=None, diol_only=False, training_labels=None):
    """Change M and t while preserving the base and validation label budgets."""
    result = copy.deepcopy(config)
    if not isinstance(diol_only, bool):
        raise ValueError("diol_only must be boolean")  # noqa: TRY004 - preserve the configuration API
    if diol_only != (training_labels is not None):
        raise ValueError("--diol-only and --training-labels must be supplied together")
    if M is None and t is None and not diol_only:
        return result
    old_members = training_group_size(config)
    members = old_members if M is None else _triple_integer(M, "M", 2)
    if t is not None and (isinstance(t, bool) or not isinstance(t, (int, float))
                          or not np.isfinite(t) or t <= 0):
        raise ValueError("t must be finite and positive")
    data = result["data"]
    settings = data["triple_dataset"]
    if result.get("training_reuse") and (members != old_members
            or (t is not None and t != settings["train_time"])
            or (training_labels is not None and training_labels != members * settings["train_triples"])):
        raise ValueError("Cannot change M/t of a frozen training_reuse configuration")
    if members != old_members:
        base_labels = old_members * _triple_integer(data["base_diol_triples"], "base_diol_triples", 1)
        validation_labels = old_members * _triple_integer(settings["validation_triples"], "validation_triples")
        for name, labels in (("base training", base_labels), ("DIOL validation", validation_labels)):
            if labels % members:
                raise ValueError(f"M={members} must divide the existing {name} label budget ({labels})")
        source_groups = _triple_integer(settings["train_triples"], "train_triples")
        data.update(neighbors_per_center=members, base_diol_triples=base_labels // members,
                    base_output_centers=base_labels,
                    validation_triples=validation_labels // members,
                    centers_with_neighbors=source_groups,
                    center_pool_size=max(data["center_pool_size"], source_groups),
                    training_forward_labels=source_groups * members)
        settings.update(validation_triples=validation_labels // members,
                        training_construction=training_construction(members),
                        quality_policy=_triple_quality_policy(result))
        training_plan = result.get("training_plan", {})
        if "batch_points" in training_plan:
            batch_labels = _triple_integer(training_plan["batch_points"], "training_plan.batch_points", 1)
            if batch_labels % members:
                raise ValueError(f"M={members} must divide training_plan.batch_points ({batch_labels})")
            training_plan["batch_triples"] = batch_labels // members
    if t is not None:
        data["ou_time"] = float(t)
        settings.update(train_time=float(t), validation_time=float(t), validation_output_time=float(t))
    if diol_only:
        labels = _triple_integer(training_labels, "training_labels", 1)
        if labels % members:
            raise ValueError("training_labels must be divisible by M")
        groups = labels // members
        if groups < data["base_diol_triples"]:
            raise ValueError("training_labels must cover the configured base_diol_triples budget")
        data.update(center_pool_size=groups, centers_with_neighbors=groups, training_forward_labels=labels)
        settings.update(arms=["diol"], train_triples=groups, validation_output_triples=0)
    return result


def plan_triples(config):
    """Validate and describe the dataset without creating files or a solver."""
    validate_config(config)
    names = split_names(config)
    data = config["data"]["triple_dataset"]
    shard_size = _triple_integer(data["shard_size"], "shard_size", 1)
    _triple_integer(data["max_attempts_per_slot"], "max_attempts_per_slot", 1)
    quality_policy = _triple_quality_policy(config)
    if data["quality_policy"] != quality_policy:
        raise ValueError(f"quality_policy must be {quality_policy}")
    optional_conventions = {
        "test_construction": "center_minus_plus_normalized_prior_direction",
        "failure_policy": "record_rejected_whole_triple_and_fill_slot_with_deterministic_candidate",
    }
    for name, required in optional_conventions.items():
        if name in data and data[name] != required:
            raise ValueError(f"{name} must be {required}")
    splits = {}
    for split in names:
        count = _triple_integer(data[f"{split}_triples"], f"{split}_triples")
        scale = "test_distance" if split == "test" else f"{split}_time"
        value = data[scale]
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{scale} must be finite and positive")
        entry = {"triples": count}
        if split != "test":
            entry["time"] = float(value)
        entry.update(shards=(count + shard_size - 1) // shard_size,
                     minimum_forward_solves=split_group_size(config, split) * count,
                     **_sampling_metadata(config, split), base_has_label=split == "test")
        if split == "test":
            entry.update(distance=float(value), parameter_norm="consistent_P1_FE_L2",
                         evaluated_outputs=count, jvp_count=count)
        splits[split] = entry
    if config["data"]["ou_time"] != data["train_time"]:
        raise ValueError("data.ou_time must equal training time")
    if data["validation_time"] != data["train_time"]:
        raise ValueError("DIOL validation time must equal training time")
    if "validation_output" in splits and data["validation_output_time"] != data["train_time"]:
        raise ValueError("FNO validation time must equal training time")
    if config.get("training_reuse"):
        splits["train"].update(minimum_forward_solves=0,
                               reused_labels=training_group_size(config) * data["train_triples"])
    return {"mode": "plan", "splits": splits, "shard_size": shard_size,
            "total_triples": sum(s["triples"] for s in splits.values()),
            "minimum_forward_solves": sum(s["minimum_forward_solves"] for s in splits.values()),
            "nodes_per_axis": config["pde"]["cells_per_axis"] + 1,
            "streams": triple_streams(config), "output_dir": config["output_dir"],
            "quality_policy": quality_policy,
            "max_attempts_per_slot": data["max_attempts_per_slot"]}


def _triple_solve_and_check(solver, field, load_norm):
    """Single quality gate; RuntimeError/FloatingPointError reject a candidate."""
    expected_shape = (solver.n, solver.n)
    if np.asarray(field).shape != expected_shape or not np.isfinite(field).all():
        raise RuntimeError("Nonfinite or incorrectly shaped parameter field")
    try:
        state, quality = solver.solve(field)
    except ValueError as error:
        numerical_messages = ("nonfinite exponential", "underflowed to zero", "diffusion stiffness overflowed")
        if any(message in str(error) for message in numerical_messages):
            raise RuntimeError(f"Numerically invalid coefficient: {error}") from error
        raise
    if np.asarray(state).shape != expected_shape or not np.isfinite(state).all():
        raise RuntimeError("Nonfinite or incorrectly shaped state")
    if np.any(np.asarray(state).ravel()[solver.boundary] != 0):
        raise RuntimeError("State violates the exact zero Dirichlet boundary")
    residual = quality.get("absolute_residual", np.nan)
    threshold = max(solver.absolute_tolerance, solver.relative_tolerance * load_norm)
    if (quality.get("converged") is not True or not np.isfinite(residual)
            or residual < 0 or residual > threshold):
        raise RuntimeError(f"State failed residual quality gate: residual={residual}, threshold={threshold}")
    return np.asarray(state, dtype=np.float64), quality


def _triple_initialize_worker(config, root, protocol_hash):
    global _TRIPLE_WORKER
    solver = make_solver(config)
    load_norm = float(np.linalg.norm(solver._load(solver.forcing)[solver.interior]))
    if not np.isfinite(load_norm):
        raise ValueError("Invalid forcing load norm")
    _TRIPLE_WORKER = {"config": config, "root": Path(root), "protocol_hash": protocol_hash,
                      "solver": solver, "prior": GaussianFEMPrior(solver, config), "load_norm": load_norm}


def _solve_group(context, fields, key, run_id, log):
    """Reject the whole group if any member fails the numerical checks."""
    solver = context["solver"]
    states, qualities = [], []
    for point, field in enumerate(fields):
        evaluation_id = f"{run_id}:{key['id']}:{key['retry']}:{point}"
        event = {**key, "point": point, "evaluation_id": evaluation_id}
        log("point_started", **event)
        before = solver.counters.copy()
        try:
            state, quality = _triple_solve_and_check(solver, field, context["load_norm"])
        except BaseException as error:
            delta = {name: solver.counters[name] - value for name, value in before.items()}
            failure = {"error_type": type(error).__name__, "error": str(error)}
            log("point_finished", **event, qualified=False, solver_counters=delta, **failure)
            if isinstance(error, (RuntimeError, FloatingPointError)):
                log("candidate_rejected", **key, failed_point=point, error=str(error))
                return None
            # An I/O or programming error must stop the run without using a retry.
            log("shard_aborted", **key, **failure)
            raise
        delta = {name: solver.counters[name] - value for name, value in before.items()}
        log("point_finished", **event, qualified=True, solver_counters=delta, quality=quality)
        states.append(state)
        qualities.append(quality)
    return np.stack(states), qualities


def _triple_generate_shard(task):
    """Fill each slot deterministically, then commit its shard as one unit."""
    split, start, stop = task
    context = _TRIPLE_WORKER
    config, root, protocol_hash = context["config"], context["root"], context["protocol_hash"]
    if split == "train" and config.get("training_reuse"):
        return shard_io.import_training_shard(config, root, protocol_hash, task)

    _, commit_path, ledger_path = shard_io.paths(root, *task)
    if commit_path.exists():
        raise FileExistsError(f"Shard already committed: {commit_path}")
    old = _triple_ledger_summary(ledger_path, protocol_hash, *task)
    rejected = {(entry["id"], entry["retry"]) for entry in old["rejected_candidates"]}
    settings = config["data"]["triple_dataset"]
    count, max_attempts = settings[f"{split}_triples"], settings["max_attempts_per_slot"]
    groups = []
    run_id, started = uuid.uuid4().hex, time.perf_counter()
    with shard_io.attempt_log(ledger_path, protocol_hash, task, run_id) as log:
        for slot in range(start, stop):
            for retry in range(max_attempts):
                if (slot, retry) in rejected:
                    continue
                # A retry uses the next disjoint block of RNG keys for this split.
                candidate_id = slot + retry * count
                key = {"id": slot, "retry": retry, "candidate_id": candidate_id}
                candidate, noise, base = _triple_sample_candidate(context["prior"], config, split, candidate_id)
                solution = _solve_group(context, candidate, key, run_id, log)
                if solution is None:
                    continue
                state, quality = solution
                groups.append((candidate, state, noise, base, candidate_id, quality))
                log("candidate_accepted", **key)
                break
            else:
                log("shard_aborted", id=slot, error="max_attempts_per_slot exhausted")
                raise RuntimeError(f"{split} slot {slot} exhausted {max_attempts} fixed candidates")

    fields, states, innovations, bases, candidate_ids, qualities = zip(*groups)
    arrays = {"log_diffusivity": np.asarray(fields, dtype=np.float64),
              "state": np.asarray(states, dtype=np.float64),
              "innovations": np.asarray(innovations, dtype=np.float64),
              "ids": np.arange(start, stop, dtype=np.int64),
              "candidate_ids": np.asarray(candidate_ids, dtype=np.int64)}
    sampling = {**_sampling_metadata(config, split), "rho_applied": split != "test"}
    if split == "train":
        arrays["base_log_diffusivity"] = np.asarray(bases, dtype=np.float64)
    if split == "test":
        arrays.update(test_references(arrays["log_diffusivity"], arrays["state"], context["prior"].mass))
        sampling.update(distance=settings["test_distance"], parameter_norm="consistent_P1_FE_L2",
                        reference_method="centered_finite_difference")
    else:
        t = float(settings[f"{split}_time"])
        sampling.update(time=t, beta=float(np.sqrt(-np.expm1(-2 * t))), rho=float(np.exp(-t)))
    return shard_io.commit_shard(root, task, protocol_hash, arrays, sampling, list(qualities), started)


def _run_workers(pending, workers, initargs, accept):
    """Keep at most one outstanding shard per worker, even on interruption."""
    if not pending:
        return
    if workers == 1:
        _triple_initialize_worker(*initargs)
        for task in pending:
            accept(task, _triple_generate_shard(task))
        return

    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_triple_initialize_worker, initargs=initargs) as pool:
        tasks = iter(pending)
        futures = {pool.submit(_triple_generate_shard, task): task for task in islice(tasks, workers)}
        try:
            while futures:
                finished, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in finished:
                    accept(futures.pop(future), future.result())
                    following = next(tasks, None)
                    if following is not None:
                        futures[pool.submit(_triple_generate_shard, following)] = following
        finally:
            for future in futures:
                future.cancel()


def run_triples(config, output_dir, *, workers=1, max_new_shards=None):
    """Validate completed data or generate missing shards under an exclusive lock."""
    workers = _triple_integer(workers, "workers", 1)
    if max_new_shards is not None:
        _triple_integer(max_new_shards, "max_new_shards")
    config = copy.deepcopy(config)
    root = Path(output_dir).resolve()
    expected_name = case_name(training_group_size(config), config["data"]["ou_time"])
    if is_main(root) and root.name != expected_name:
        raise ValueError(f"Use the matching sampling directory {expected_name} or a custom output directory")
    if (root.name == expected_name and not (root / "triples_protocol.json").exists()
            and root.with_name(root.name + "_diol").exists()):
        raise ValueError(f"An existing {root.name}_diol dataset must be migrated before creating {root}")
    protocol = _triple_protocol(config)
    protocol_hash = canonical_hash(protocol)
    tasks = list(shard_io.shard_tasks(protocol["plan"]))
    with _exclusive_lock(root):
        manifest_path = root / "triples_manifest.json"
        if ((root / "triples_protocol.json").exists() and manifest_path.exists()
                and read_json(manifest_path).get("status") == "complete"):
            manifest = authenticate_completed_triples(root, config=config)
            return {**manifest, "new_shards": 0, "new_forward_solves": 0,
                    "workers": workers, "output_dir": str(root)}

        shard_io.prepare_output(root, protocol, protocol_hash, tasks)
        records, ledgers = {}, {}

        def refresh(shards):
            for task in shards:
                record = _triple_verified_record(root, task, protocol_hash)
                if record is not None:
                    records[task] = record
                ledger = shard_io.paths(root, *task)[2]
                ledgers[task] = _triple_ledger_summary(ledger, protocol_hash, *task)

        def publish(error=None):
            return shard_io.publish(root, protocol, protocol_hash, tasks, records, ledgers, error)

        def accept(task, record):
            nonlocal manifest
            records[task], ledgers[task] = record, record["attempts"]
            manifest = publish()
            split, start, stop = task
            print(f"NRD triples: {len(records)}/{len(tasks)} shards committed; {split} [{start}, {stop})", flush=True)

        refresh(tasks)
        pending = [task for task in tasks if task not in records][:max_new_shards]
        manifest = publish()
        try:
            _run_workers(pending, workers, (config, str(root), protocol_hash), accept)
        except BaseException as error:
            # Reconcile completed workers and interrupted attempts before reporting.
            refresh(pending)
            publish(error)
            raise
        return {**manifest, "new_shards": len(pending), "workers": workers, "output_dir": str(root)}


def _producer_metadata():
    """Record the runtime and source files that determine new labels."""
    return {
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in _PRODUCER_FILES},
    }


def _triple_protocol(config):
    plan = plan_triples(config)
    solver = make_solver(config)
    protocol = {"schema_version": 3, "kind": "quality_filtered_NRD_triples",
                "config": config, "plan": plan, "solver": solver.metadata(),
                **_producer_metadata(),
                "candidate_key": "candidate_id = slot_id + retry * split_total; retry=0..max_attempts_per_slot-1",
                "test_order": ["center", "minus", "plus"],
                "test_formula": "center +/- distance/2 * mass_normalized_prior_direction",
                "array_order": "C, axes [sample,point,x,y]",
                "quality_gate": "all three finite states with exact zero boundary, converged=True, 0<=absolute_residual<=max(atol,rtol*norm(load[interior]))"}
    protocol.update(training_construction=config["data"]["triple_dataset"]["training_construction"],
        split_member_order={name: spec["member_order"] for name, spec in plan["splits"].items()},
        train_formula="[exp(-t)*base+beta*z1, exp(-t)*base+beta*z2, exp(-t)*base+beta*z3]",
        validation_formula="three OU neighbors without base; FNO separate independent first neighbors",
        training_base="base_log_diffusivity metadata only; no state label or PDE solve",
        fno_selection="first endpoint of first 3N accepted independent groups; shared with DIOL first N groups")
    if training_group_size(config) != 3:
        protocol.update(
            quality_gate="all group members finite with exact zero boundary, converged=True, 0<=absolute_residual<=max(atol,rtol*norm(load[interior]))",
            train_formula="[exp(-t)*base+beta*z_j for j=1,...,M]",
            validation_formula="M OU neighbors without base; FNO separate independent first neighbors",
            fno_selection="first endpoint of first MN accepted independent groups; shared with DIOL first N groups",
        )
    if dataset_arms(config) == ("diol",):
        protocol.update(validation_formula="M OU neighbors without base; no output-only validation",
                        fno_selection="not_generated_DIOL_only")
    return protocol


def _authenticated_triple_protocol(data_dir, *, config=None):
    """Authenticate scientific metadata without accepting any label shards."""
    root = Path(data_dir).resolve()
    saved = read_json(root / "triples_protocol.json")
    historical = saved["protocol"]
    protocol_hash = canonical_hash(historical)
    if saved.get("protocol_hash") != protocol_hash:
        raise ValueError("Triple protocol fingerprint mismatch")
    if config is None:
        config = historical["config"]
    expected = _triple_protocol(config)
    scientific_keys = set(expected) - {"code_sha256", "versions"}
    if (set(historical) != set(expected)
            or any(historical[key] != expected[key] for key in scientific_keys)):
        raise ValueError("Triple configuration or scientific protocol mismatch")
    producer = historical.get("code_sha256", {})
    # Complete datasets retain their original producer inventory and hashes.
    inventories = (set(_PRODUCER_FILES),
                   {"triple_dataset.py", "data_utility.py", "fem_solver.py"},
                   {"generate_data.py", "data_utility.py", "fem_solver.py"},
                   {"generate_data.py", "data_utility.py", "fem_solver.py", "heldout.py"})
    if (set(producer) not in inventories or any(
            not isinstance(value, str) or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in producer.values())):
        raise ValueError("Invalid historical producer source fingerprints")
    versions = historical.get("versions", {})
    if (set(versions) != {"python", "numpy", "scipy"}
            or any(not isinstance(value, str) or not value for value in versions.values())):
        raise ValueError("Invalid historical producer versions")
    if read_json(root / "triples_config.input.json") != config:
        raise ValueError("Saved triple input configuration disagrees with protocol")
    return config, protocol_hash, expected


def authenticate_completed_triples(data_dir, *, config=None):
    """Check a complete dataset against its original producer and scientific protocol."""
    root = Path(data_dir).resolve()
    config, protocol_hash, expected = _authenticated_triple_protocol(root, config=config)
    return shard_io.verify_complete(root, config, protocol_hash, expected["plan"])


def prepare_training_reuse(config, source):
    """Reuse committed training groups up to a shard boundary without new PDE solves."""
    config = copy.deepcopy(config)
    root = Path(source).resolve()
    names = ("triples_config.input.json", "triples_protocol.json", "triples_manifest.json")
    files = {name: file_sha256(root / name) for name in names}
    old, protocol_hash, protocol = _authenticated_triple_protocol(root)
    manifest = read_json(root / "triples_manifest.json")
    fingerprint = {"manifest_sha256": files["triples_manifest.json"],
                   "protocol_sha256": files["triples_protocol.json"], "protocol_hash": protocol_hash}
    for key in ("seed", "pde", "prior"):
        if config[key] != old[key]:
            raise ValueError(f"Training reuse requires identical {key}")
    if training_group_size(config) != training_group_size(old):
        raise ValueError("Training reuse requires identical neighbors_per_center")
    new_data, old_data = config["data"]["triple_dataset"], old["data"]["triple_dataset"]
    for key in ("training_construction", "train_time", "shard_size", "quality_policy", "max_attempts_per_slot"):
        if new_data[key] != old_data[key]:
            raise ValueError(f"Training reuse requires identical {key}")
    if triple_streams(config)["train"] != protocol["plan"]["streams"]["train"]:
        raise ValueError("Training reuse requires identical training RNG streams")
    if new_data["train_triples"] > old_data["train_triples"]:
        raise ValueError("Training reuse target exceeds the source training group count")
    records = shard_io.training_prefix(root, protocol, protocol_hash, manifest, new_data["train_triples"])
    if any(file_sha256(root / name) != digest for name, digest in files.items()):
        raise ValueError("Training reuse source metadata changed during authentication")
    config["training_reuse"] = {"source_root": str(root), "source_fingerprint": fingerprint,
        "source_files": files, "train_shards": records,
        "reused_labels": training_group_size(config) * new_data["train_triples"],
        "local_forward_solves": 0, "mode": "byte_identical_copy_with_original_producer_provenance"}
    if manifest["status"] == "partial" or new_data["train_triples"] != old_data["train_triples"]:
        config["training_reuse"]["source_sampling"] = {
            "source_status": manifest["status"], "train_triples": old_data["train_triples"],
            "streams": protocol["plan"]["streams"]["train"],
            "selection": "committed_training_prefix_at_original_shard_boundaries",
        }
    return config


# Keep the frozen inverse-observation protocol fields stable for existing results.
_INVERSE_PROTOCOL_STREAMS = {"centers": 10, "train": [10, 11, 12],
                             "validation": [20, 21, 22], "test": 30, "noise": 41}
_INVERSE_SAMPLE_COUNTS = {"centers": 0, "train": 0, "validation": 0, "test": 0, "inverse": 1}


def _verified_inverse_record(root, protocol_hash):
    data_path, record_path = root / "inverse.npz", root / "inverse.json"
    if not record_path.exists():
        return None
    record = read_json(record_path)
    if (record.get("protocol_hash") != protocol_hash or record.get("stage") != "inverse"
            or record.get("start") != 0 or record.get("stop") != 1
            or record.get("file") != "inverse.npz"):
        raise ValueError(f"Invalid inverse commit record: {record_path}")
    if not data_path.is_file() or file_sha256(data_path) != record["sha256"]:
        raise ValueError(f"Inverse checksum mismatch: {data_path}")
    return record


def generate_inverse_observations(config, output_dir, *, solver_factory=make_solver):
    """Generate the fixed noisy observations independently of the training labels."""
    validate_config(config)
    root = Path(output_dir)
    if (root.exists() and not (root / "protocol.json").exists()
            and not (root / "triples_protocol.json").exists()
            and any(path.name != ".generation.lock" for path in root.iterdir())):
        raise ValueError("Nonempty output directory has no NRD protocol; refusing foreign data")
    with _exclusive_lock(root):
        inverse_cohort = (root / "triples_protocol.json").exists()
        triple_source = None
        if inverse_cohort:
            cohort = authenticate_completed_triples(root, config=config)
            triple_source = {"protocol_hash": cohort["protocol_hash"],
                             "manifest_sha256": file_sha256(root / "triples_manifest.json")}
        protocol_path = root / "protocol.json"
        if not protocol_path.exists():
            if inverse_cohort:
                reserved = ("config.input.json", "manifest.json", "inverse.npz", "inverse.json",
                            "solver_attempts.jsonl", "errors.jsonl")
                if any((root / name).exists() for name in reserved):
                    raise ValueError("Unowned inverse artifacts exist without an inverse generation protocol")
            elif any(path.name != ".generation.lock" for path in root.iterdir()):
                raise ValueError("Nonempty output directory has no NRD protocol; refusing foreign data")
        solver = solver_factory(config)
        protocol = {"schema_version": 1, "config": config, "streams": _INVERSE_PROTOCOL_STREAMS,
                    "solver": solver.metadata(),
                    **_producer_metadata(),
                    "generation_scope": "inverse_observations_only"}
        if triple_source is not None:
            protocol["inverse_triple_source"] = triple_source
        protocol_hash = canonical_hash(protocol)
        if protocol_path.exists():
            old = read_json(protocol_path)
            if old.get("protocol_hash") != protocol_hash or old.get("protocol") != protocol:
                raise ValueError("Configuration, implementation, or solver protocol mismatch")
            config_path = root / "config.input.json"
            if config_path.exists() and read_json(config_path) != config:
                raise ValueError("Saved input configuration disagrees with protocol")
        else:
            atomic_write_json(protocol_path, {"protocol_hash": protocol_hash, "protocol": protocol})
        if not (root / "config.input.json").exists():
            atomic_write_json(root / "config.input.json", config)

        def manifest(record):
            records = [] if record is None else [{key: record[key] for key in
                ("stage", "start", "stop", "file", "sha256", "forward_solves")}]
            completed = {key: int(key == "inverse" and record is not None) for key in _INVERSE_SAMPLE_COUNTS}
            result = {"protocol_hash": protocol_hash, "status": "complete" if record is not None else "incomplete",
                      "samples_completed": completed, "samples_expected": _INVERSE_SAMPLE_COUNTS,
                      "forward_solves_committed": sum(row["forward_solves"] for row in records), "shards": records}
            atomic_write_json(root / "manifest.json", result)
            return result

        record = _verified_inverse_record(root, protocol_hash)
        if record is not None:
            return {**manifest(record), "new_shards": 0, "new_forward_solves": 0}
        manifest(None)
        field = inclusion_truth(solver.nodes, config)
        attempt = {"protocol_hash": protocol_hash, "stage": "inverse", "sample_id": 0, "member": 0}

        def log_attempt(record):
            with (root / "solver_attempts.jsonl").open("a", encoding="utf-8") as ledger:
                ledger.write(json.dumps(record, allow_nan=False) + "\n")
                ledger.flush()

        log_attempt({**attempt, "event": "started"})
        try:
            state, quality = solver.solve(field)
            if not np.isfinite(state).all() or quality.get("converged") is False:
                raise RuntimeError("Solver returned a nonfinite or unconverged label")
            log_attempt({**attempt, "event": "succeeded", "quality": quality})
        except Exception as error:
            failure = {**attempt, "event": "failed", "error": type(error).__name__, "message": str(error)}
            log_attempt(failure)
            with (root / "errors.jsonl").open("a", encoding="utf-8") as ledger:
                ledger.write(json.dumps(failure) + "\n")
            raise
        coordinates = sensor_coordinates(config)
        clean = observation_matrix(solver.nodes, coordinates) @ state.reshape(-1)
        noise_std = float(config["observation"]["noise_fraction"] * np.max(np.abs(clean)))
        if noise_std <= 0 or not np.isfinite(noise_std):
            raise ValueError("Inverse noise standard deviation must be positive")
        noise = noise_std * standard_normal(config["seed"], _INVERSE_PROTOCOL_STREAMS["noise"], 0, len(clean))
        arrays = {"log_diffusivity": field, "state": state, "observation_coordinates": coordinates,
                  "observations": clean + noise, "clean_observations": clean, "noise": noise, "noise_std": noise_std}
        atomic_write_npz(root / "inverse.npz", **arrays)
        record = {"protocol_hash": protocol_hash, "stage": "inverse", "start": 0, "stop": 1,
                  "file": "inverse.npz", "sha256": file_sha256(root / "inverse.npz"),
                  "arrays": {key: {"shape": list(np.shape(value)), "dtype": str(np.asarray(value).dtype)}
                             for key, value in arrays.items()}, "forward_solves": 1, "quality": [quality]}
        atomic_write_json(root / "inverse.json", record)
        return {**manifest(record), "new_shards": 1, "new_forward_solves": 1}


def _existing_generation_config(root, requested):
    """Keep historical training metadata when the completed PDE experiment matches."""
    manifest = root / "triples_manifest.json"
    if not manifest.is_file() or read_json(manifest).get("status") != "complete":
        return requested
    frozen = read_json(root / "triples_config.input.json")
    metadata = {"status", "training_plan", "output_dir", "training_reuse"}
    if ({k: v for k, v in requested.items() if k not in metadata}
            == {k: v for k, v in frozen.items() if k not in metadata}):
        return frozen
    return requested


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Physical protocol (default: nrd_triples.json)")
    parser.add_argument("--output-dir", type=Path, help="Override the dataset or subset directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--triples", action="store_true", help="Generate training, validation and test data")
    mode.add_argument("--subsets", action="store_true", help="Build nested training subsets from saved data")
    mode.add_argument("--verify", action="store_true", help="Verify saved data without solving the PDE")
    parser.add_argument("--data-dir", type=Path, help="Source dataset for --subsets or --verify")
    parser.add_argument("--output", type=Path, help="Report path for --verify")
    parser.add_argument("--scales", nargs="+", type=float, help="Scales for --subsets (default: 0.25 0.5 1 2)")
    parser.add_argument("--workers", type=int, help="Parallel shard workers for --triples (default: 4)")
    parser.add_argument("--M", type=int, help="OU group size for --triples or --subsets")
    parser.add_argument("--t", type=float, help="OU time for --triples or --subsets")
    parser.add_argument("--diol-only", action="store_true", help="Skip FNO data (requires --training-labels)")
    parser.add_argument("--training-labels", type=int, help="Training label budget NM for --diol-only")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--generate", action="store_true", help="Write labels or subsets to disk")
    action.add_argument("--dry-run", action="store_true", help="Print the plan without writing files")
    parser.add_argument("--max-new-shards", type=int)
    parser.add_argument("--reuse-training-from", type=Path, help="Copy complete training shards from this dataset")
    args = parser.parse_args(argv)
    if (args.M is not None or args.t is not None) and not (args.triples or args.subsets):
        parser.error("--M/--t require --triples or --subsets")
    if (args.diol_only or args.training_labels is not None) and not args.triples:
        parser.error("--diol-only/--training-labels require --triples")
    if args.diol_only != (args.training_labels is not None):
        parser.error("--diol-only and --training-labels must be supplied together")
    if args.reuse_training_from is not None and (args.verify or args.subsets):
        parser.error("--reuse-training-from applies only to triple generation/planning")
    if args.verify:
        if (args.generate or args.config is not None or args.scales is not None or args.workers is not None
                or args.max_new_shards is not None or args.output_dir is not None):
            parser.error("--verify does not use --generate/--config/--scales/--workers/--max-new-shards/--output-dir")
    elif args.output is not None:
        parser.error("--output requires --verify")
    elif args.subsets:
        if args.config is not None or args.workers is not None or args.max_new_shards is not None:
            parser.error("--subsets uses saved source configuration; --config/--workers/--max-new-shards do not apply")
    elif args.data_dir is not None or args.scales is not None:
        parser.error("--data-dir and --scales require --subsets; --data-dir also accepts --verify")
    elif args.workers is not None and not args.triples:
        parser.error("--workers requires --triples")
    return args


def _generate_or_plan(args):
    config = configure_sampling(load_config(args.config or DEFAULT_CONFIG), M=args.M, t=args.t,
                                diol_only=args.diol_only, training_labels=args.training_labels)
    if args.reuse_training_from is not None:
        config = prepare_training_reuse(config, args.reuse_training_from)
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (Path(config["output_dir"]) if args.config is not None else
                      resolve_data_dir(M=training_group_size(config), t=config["data"]["ou_time"]))
    if args.generate:
        if args.config is None and args.reuse_training_from is None:
            config = _existing_generation_config(output_dir, config)
        return run_triples(config, output_dir, workers=args.workers if args.workers is not None else 4,
                           max_new_shards=args.max_new_shards)
    if args.workers is not None:
        _triple_integer(args.workers, "workers", 1)
    if args.max_new_shards is not None:
        _triple_integer(args.max_new_shards, "max_new_shards")
    return {**plan_triples(config), "output_dir": str(output_dir)}


def main(argv=None):
    args = _parse_args(argv)
    if args.verify:
        from .data_utility import (
            DEFAULT_VERIFY_DATA,
            DEFAULT_VERIFY_OUTPUT,
            verify_triples,
        )
        data_dir, output = args.data_dir or DEFAULT_VERIFY_DATA, args.output or DEFAULT_VERIFY_OUTPUT
        if args.dry_run:
            result = {"mode": "dry_run", "operation": "verify_triples", "data_dir": str(data_dir.resolve()),
                      "output": str(output.resolve()), "inputs_authenticated": False, "solver_initialized": False,
                      "verification_forward_solves": 0,
                      "scope": "all shard bytes, arrays, constructions and ledgers; prior RNG and nonlinear residuals for the first triple per shard"}
        else:
            result = verify_triples(data_dir, output)
    elif args.subsets:
        from .data_utility import build_subsets, plan_subsets
        data_dir = resolve_data_dir(args.data_dir, M=args.M, t=args.t)
        scales = args.scales if args.scales is not None else (0.25, 0.5, 1, 2)
        operation = build_subsets if args.generate else plan_subsets
        result = operation(data_dir, args.output_dir, scales=scales)
    else:
        result = _generate_or_plan(args)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.verify and not args.dry_run and result["status"] != "passed":
        raise SystemExit(2)
    return result


if __name__ == "__main__":
    main()
