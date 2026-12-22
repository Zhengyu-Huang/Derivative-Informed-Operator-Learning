"""Deterministic, resumable NRD labels and independent dataset verification.

An NPZ followed by its JSON checksum record is a committed shard. Interrupted
uncommitted shards reuse identical RNG keys. Training contains M OU neighbors.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import shutil
import time
import uuid
import numpy as np
import scipy

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "script.NRD"

from .data_utility import (
    DEFAULT_CONFIG, _exclusive_lock, atomic_write_json, atomic_write_npz, canonical_hash,
    case_name, dataset_arms, file_sha256, GaussianFEMPrior, inclusion_truth, is_main, load_config,
    make_solver, normalized_test, observation_matrix, ou_neighbors, raw_path, resolve_data_dir,
    saved_path, sensor_coordinates, split_group_size, split_names, standard_normal,
    test_references, training_construction, training_group_size, validate_config,
)


# Keep the frozen inverse-observation protocol fields stable for existing results.
_INVERSE_PROTOCOL_STREAMS = {"centers": 10, "train": [10, 11, 12],
                             "validation": [20, 21, 22], "test": 30, "noise": 41}
_INVERSE_SAMPLE_COUNTS = {"centers": 0, "train": 0, "validation": 0, "test": 0, "inverse": 1}


def _verified_inverse_record(root, protocol_hash):
    data_path, record_path = root / "inverse.npz", root / "inverse.json"
    if not record_path.exists():
        return None
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if (record.get("protocol_hash") != protocol_hash or record.get("stage") != "inverse"
            or record.get("start") != 0 or record.get("stop") != 1
            or record.get("file") != "inverse.npz"):
        raise ValueError(f"Invalid inverse commit record: {record_path}")
    if not data_path.is_file() or file_sha256(data_path) != record["sha256"]:
        raise ValueError(f"Inverse checksum mismatch: {data_path}")
    return record


def generate_inverse_observations(config, output_dir, *, solver_factory=make_solver):
    """Generate the fixed noisy inverse observations, independently of training labels.

    The inverse files remain at the dataset root. A completed triple cohort must
    authenticate before inverse observations can be added to that directory.
    """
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
        source_dir = Path(__file__).parent
        protocol = {"schema_version": 1, "config": config, "streams": _INVERSE_PROTOCOL_STREAMS,
                    "solver": solver.metadata(),
                    "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                 "scipy": scipy.__version__},
                    "code_sha256": {name: file_sha256(source_dir / name) for name in
                                    ("generate_data.py", "data_utility.py", "fem_solver.py")},
                    "generation_scope": "inverse_observations_only"}
        if triple_source is not None:
            protocol["inverse_triple_source"] = triple_source
        protocol_hash = canonical_hash(protocol)
        if protocol_path.exists():
            old = json.loads(protocol_path.read_text(encoding="utf-8"))
            if old.get("protocol_hash") != protocol_hash or old.get("protocol") != protocol:
                raise ValueError("Configuration, implementation, or solver protocol mismatch")
            config_path = root / "config.input.json"
            if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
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
                  "observations": clean+noise, "clean_observations": clean, "noise": noise, "noise_std": noise_std}
        atomic_write_npz(root / "inverse.npz", **arrays)
        record = {"protocol_hash": protocol_hash, "stage": "inverse", "start": 0, "stop": 1,
                  "file": "inverse.npz", "sha256": file_sha256(root / "inverse.npz"),
                  "arrays": {key: {"shape": list(np.shape(value)), "dtype": str(np.asarray(value).dtype)}
                             for key, value in arrays.items()}, "forward_solves": 1, "quality": [quality]}
        atomic_write_json(root / "inverse.json", record)
        return {**manifest(record), "new_shards": 1, "new_forward_solves": 1}


_TRIPLE_STREAMS = {"train": [10, 11, 12, 13], "validation": [20, 21, 22, 23], "validation_output": [50,51,52,53], "test": [30, 31]}
_TRIPLE_QUALITY_POLICY = "require_all_three_converged_residual_and_finite"
_TRIPLE_WORKER = None


def triple_streams(config):
    streams = copy.deepcopy(_TRIPLE_STREAMS)
    members = training_group_size(config)
    # Preserve all historical draws and couple the first neighbors across M.
    # Extra innovations use disjoint even/odd streams above the reserved IDs.
    for offset, split in enumerate(("train", "validation")):
        streams[split] = streams[split][:members + 1]
        streams[split].extend(1000 + offset + 2 * index for index in range(max(0, members - 3)))
    return {split: streams[split] for split in split_names(config)}


def _triple_quality_policy(config):
    return (_TRIPLE_QUALITY_POLICY if training_group_size(config) == 3
            else "require_all_members_converged_residual_and_finite")


def _committed_label_count(config, counts):
    return sum(split_group_size(config, split) * count for split, count in counts.items())


def triple_member_order(config, split):
    if split == "validation_output":
        return ["independent_point_1", "independent_point_2", "independent_point_3"]
    if split == "test":
        return ["center", "minus", "plus"]
    if split in ("train", "validation"):
        return [f"OU_neighbor_{index + 1}" for index in range(training_group_size(config))]
    raise ValueError(f"Unknown split: {split}")


def triple_sampling_kind(config, split):
    if split == "validation_output":
        return "independent_first_neighbors_grouped_for_storage"
    if split == "test":
        return "normalized_FE_L2_centered_symmetric"
    if split in ("train", "validation"):
        return ("stationary_OU_three_neighbors_without_base" if training_group_size(config) == 3
                else "stationary_OU_neighbors_without_base")
    raise ValueError(f"Unknown split: {split}")


def _triple_integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def configure_sampling(config, *, M=None, t=None, diol_only=False, training_labels=None):
    """Apply explicit sampling overrides while preserving comparison label budgets.

    Names and paths never determine sampling parameters. No overrides, or the
    explicit default M/t on the default config, leave its scientific fields intact.
    """
    result = copy.deepcopy(config)
    if not isinstance(diol_only, bool):
        raise ValueError("diol_only must be boolean")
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
            or (training_labels is not None and training_labels != members*settings["train_triples"])):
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
    split_names(config)  # Reject superseded held-out protocols.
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
    for split in split_names(config):
        count = _triple_integer(data[f"{split}_triples"], f"{split}_triples")
        t = data.get(f"{split}_time")
        if split == "test":
            t = data["test_distance"]
        if isinstance(t, bool) or not np.isfinite(t) or t <= 0:
            raise ValueError(f"{split}_time must be finite and positive")
        splits[split] = {"triples": count, "time": float(t),
                         "shards": (count + shard_size - 1) // shard_size,
                         "minimum_forward_solves": split_group_size(config, split) * count}
        splits[split].update(member_order=triple_member_order(config, split),
                             sampling_kind=triple_sampling_kind(config, split),
                             base_has_label=(split == "test"))
        if split == "test":
            splits[split].pop("time")
            splits[split].update(distance=float(t), parameter_norm="consistent_P1_FE_L2", evaluated_outputs=count, jvp_count=count)
    if config["data"]["ou_time"] != data["train_time"]:
        raise ValueError("data.ou_time must equal training time")
    if data["validation_time"] != data["train_time"]:
        raise ValueError("DIOL validation time must equal training time")
    if "validation_output" in splits and data["validation_output_time"] != data["train_time"]:
        raise ValueError("FNO validation time must equal training time")
    if config.get("training_reuse"):
        splits["train"].update(minimum_forward_solves=0,
                               reused_labels=training_group_size(config)*data["train_triples"])
    return {"mode": "plan", "splits": splits, "shard_size": shard_size,
            "total_triples": sum(s["triples"] for s in splits.values()),
            "minimum_forward_solves": sum(s["minimum_forward_solves"] for s in splits.values()),
            "nodes_per_axis": config["pde"]["cells_per_axis"] + 1,
            "streams": triple_streams(config), "output_dir": config["output_dir"],
            "quality_policy": quality_policy,
            "max_attempts_per_slot": data["max_attempts_per_slot"]}


def _triple_read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _triple_paths(root, split, start, stop):
    # Shards can live in the shared FNO directory. Commits keep their logical
    # split names so existing authenticated manifests remain byte-identical.
    stem = raw_path(root, split) / f"{start:08d}-{stop:08d}"
    return stem.with_suffix(".npz"), stem.with_suffix(".json"), stem.with_suffix(".attempts.jsonl")


def _triple_tasks(plan):
    for split in plan["splits"]:
        count = plan["splits"][split]["triples"]
        for start in range(0, count, plan["shard_size"]):
            yield split, start, min(start + plan["shard_size"], count)


def _triple_safe_json(value):
    if isinstance(value, dict):
        return {key: _triple_safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_triple_safe_json(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def _triple_ledger_summary(path, protocol_hash, split, start, stop):
    result = {"forward_attempts": 0, "finished_forward_attempts": 0,
              "passed_point_checks": 0, "failed_point_checks": 0,
              "accepted_candidate_attempts": 0, "rejected_candidate_attempts": 0,
              "solver_counters": {}, "rejected_candidates": [],
              "interrupted_evaluations": 0, "incomplete_log_lines": 0}
    if not path.exists():
        return result
    pending = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                # Preserve a partial crash write as forensic evidence; never
                # silently describe its unknown solver work as zero cost.
                result["incomplete_log_lines"] += 1
                continue
            if (event.get("protocol_hash") != protocol_hash or event.get("split") != split
                    or event.get("start") != start or event.get("stop") != stop):
                raise ValueError(f"Foreign attempt ledger: {path}")
            kind = event["event"]
            if kind == "point_started":
                result["forward_attempts"] += 1
                pending.add(event["evaluation_id"])
            elif kind == "point_finished":
                result["finished_forward_attempts"] += 1
                pending.discard(event["evaluation_id"])
                result["passed_point_checks" if event["qualified"] else "failed_point_checks"] += 1
                for key, value in event["solver_counters"].items():
                    result["solver_counters"][key] = result["solver_counters"].get(key, 0) + value
            elif kind == "candidate_rejected":
                result["rejected_candidate_attempts"] += 1
                result["rejected_candidates"].append({key: event[key] for key in ("id", "retry", "candidate_id")})
            elif kind == "candidate_accepted":
                result["accepted_candidate_attempts"] += 1
    result["interrupted_evaluations"] = len(pending)
    return result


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


def _triple_sample_candidate(prior, config, split, candidate_id, *, with_base=False):
    data = config["data"]["triple_dataset"]
    t = float(data.get(f"{split}_time", data["train_time"]))
    if split == "validation_output":
        sampled = [ou_neighbors(prior, config["seed"], triple_streams(config)[split], 3*candidate_id+j, t) for j in range(3)]
        fields = np.stack([item[0][0] for item in sampled])
        noise = np.stack([item[1][0] for item in sampled])
        return (fields, noise, fields[0]) if with_base else (fields, noise)
    if split in ("train", "validation"):
        fields, innovations, base = ou_neighbors(prior, config["seed"], triple_streams(config)[split], candidate_id, t)
        return (fields, innovations, base) if with_base else (fields, innovations)
    center = prior.sample(config["seed"], _TRIPLE_STREAMS[split][0], candidate_id)
    direction = prior.sample(config["seed"], _TRIPLE_STREAMS[split][1], candidate_id)
    fields = normalized_test(center, direction, prior.mass, data["test_distance"])
    return (fields, direction[None], center) if with_base else (fields, direction[None])


def _triple_generate_shard(task):
    split, start, stop = task
    context = _TRIPLE_WORKER
    config, root, protocol_hash = context["config"], context["root"], context["protocol_hash"]
    if split == "train" and config.get("training_reuse"):
        return _import_training_shard(config, root, protocol_hash, task)
    solver, prior = context["solver"], context["prior"]
    data_path, commit_path, ledger_path = _triple_paths(root, *task)
    if commit_path.exists():
        raise FileExistsError(f"Shard already committed: {commit_path}")
    data_path.parent.mkdir(parents=True, exist_ok=True)
    old = _triple_ledger_summary(ledger_path, protocol_hash, *task)
    rejected = {(entry["id"], entry["retry"]) for entry in old["rejected_candidates"]}
    count = config["data"]["triple_dataset"][f"{split}_triples"]
    max_attempts = config["data"]["triple_dataset"]["max_attempts_per_slot"]
    fields, states, innovations, candidate_ids, qualities = [], [], [], [], []
    bases = []
    run_id = uuid.uuid4().hex
    started = time.perf_counter()
    # A leading newline protects subsequent entries after an incomplete crash
    # write. The old bytes remain available for the audit.
    with ledger_path.open("a", encoding="utf-8") as ledger:
        if ledger_path.stat().st_size:
            ledger.write("\n")
        def log(event, **values):
            payload = {"event": event, "protocol_hash": protocol_hash, "split": split,
                       "start": start, "stop": stop, "run_id": run_id, **values}
            ledger.write(json.dumps(_triple_safe_json(payload), sort_keys=True, allow_nan=False) + "\n")
            ledger.flush()
        for slot in range(start, stop):
            for retry in range(max_attempts):
                if (slot, retry) in rejected:
                    continue
                candidate_id = slot + retry * count
                key = {"id": slot, "retry": retry, "candidate_id": candidate_id}
                candidate, noise, base = _triple_sample_candidate(prior, config, split, candidate_id, with_base=True)
                candidate_states, candidate_quality = [], []
                for point in range(split_group_size(config, split)):
                    evaluation_id = f"{run_id}:{slot}:{retry}:{point}"
                    log("point_started", **key, point=point, evaluation_id=evaluation_id)
                    before = solver.counters.copy()
                    try:
                        state, quality = _triple_solve_and_check(solver, candidate[point], context["load_norm"])
                    except (RuntimeError, FloatingPointError) as error:
                        delta = {name: solver.counters[name] - before[name] for name in before}
                        log("point_finished", **key, point=point, evaluation_id=evaluation_id,
                            qualified=False, solver_counters=delta, error_type=type(error).__name__, error=str(error))
                        log("candidate_rejected", **key, failed_point=point, error=str(error))
                        break
                    except BaseException as error:
                        # Disk/programming/configuration failures abort instead
                        # of masquerading as a bad draw and consuming retries.
                        delta = {name: solver.counters[name] - before[name] for name in before}
                        log("point_finished", **key, point=point, evaluation_id=evaluation_id,
                            qualified=False, solver_counters=delta, error_type=type(error).__name__, error=str(error))
                        log("shard_aborted", **key, error_type=type(error).__name__, error=str(error))
                        raise
                    delta = {name: solver.counters[name] - before[name] for name in before}
                    log("point_finished", **key, point=point, evaluation_id=evaluation_id,
                        qualified=True, solver_counters=delta, quality=quality)
                    candidate_states.append(state)
                    candidate_quality.append(quality)
                else:
                    fields.append(candidate)
                    bases.append(base)
                    states.append(np.stack(candidate_states))
                    innovations.append(noise)
                    candidate_ids.append(candidate_id)
                    qualities.append(candidate_quality)
                    log("candidate_accepted", **key)
                    break
            else:
                log("shard_aborted", id=slot, error="max_attempts_per_slot exhausted")
                raise RuntimeError(f"{split} slot {slot} exhausted {max_attempts} fixed candidates")
        ledger.flush()
        os.fsync(ledger.fileno())
    arrays = {"log_diffusivity": np.asarray(fields, dtype=np.float64), "state": np.asarray(states, dtype=np.float64),
              "innovations": np.asarray(innovations, dtype=np.float64),
              "ids": np.arange(start, stop, dtype=np.int64),
              "candidate_ids": np.asarray(candidate_ids, dtype=np.int64)}
    if split == "train":
        arrays["base_log_diffusivity"] = np.asarray(bases, dtype=np.float64)
    if split == "test":
        arrays.update(test_references(arrays["log_diffusivity"], arrays["state"], context["prior"].mass))
    atomic_write_npz(data_path, **arrays)
    t = float(config["data"]["triple_dataset"].get(f"{split}_time", 0.))
    record = {"protocol_hash": protocol_hash, "split": split, "start": start, "stop": stop,
              "file": f"{split}/{data_path.name}", "sha256": file_sha256(data_path),
              "sampling_kind": triple_sampling_kind(config, split),
              "time": t, "beta": float(np.sqrt(-np.expm1(-2*t))), "rho": float(np.exp(-t)),
              "rho_applied": split != "test",
              "member_order": triple_member_order(config, split),
              "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in arrays.items()},
              "attempts_file": f"{split}/{ledger_path.name}",
              "attempts_sha256": file_sha256(ledger_path),
              "attempts": _triple_ledger_summary(ledger_path, protocol_hash, *task),
              "quality": qualities, "wall_seconds_this_shard_attempt": time.perf_counter() - started}
    if split == "test":
        for key in ("time", "beta", "rho"):
            record.pop(key)
        record.update(distance=config["data"]["triple_dataset"]["test_distance"], parameter_norm="consistent_P1_FE_L2", reference_method="centered_finite_difference")
    atomic_write_json(commit_path, record)
    # The manifest authenticates the entire commit (including per-point quality)
    # without embedding that large quality table in every manifest rewrite.
    record.update(commit_file=f"{split}/{commit_path.name}",
                  commit_sha256=file_sha256(commit_path))
    return record


def _reuse_root(origin):
    """Find a relocated producer by its original protocol digest, not just its name."""
    source = Path(origin["source_root"])
    archived = source.parent / "_sources" / source.name
    protocol = archived / "triples_protocol.json"
    if protocol.is_file() and file_sha256(protocol) == origin["source_files"]["triples_protocol.json"]:
        return archived
    return saved_path(source)


def _triple_verified_record(root, task, protocol_hash):
    data_path, commit_path, ledger_path = _triple_paths(root, *task)
    if not commit_path.exists():
        if data_path.exists() and not ledger_path.exists():
            raise ValueError(f"Unowned uncommitted data: {data_path}")
        return None
    record = _triple_read_json(commit_path)
    split, start, stop = task
    expected = {"protocol_hash": protocol_hash, "split": split, "start": start, "stop": stop,
                "file": f"{split}/{data_path.name}",
                "attempts_file": f"{split}/{ledger_path.name}"}
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Foreign triple shard commit: {commit_path}")
    for path, key in ((data_path, "sha256"), (ledger_path, "attempts_sha256")):
        if not path.is_file() or file_sha256(path) != record.get(key):
            raise ValueError(f"Triple shard checksum mismatch: {path}")
    if "imported_from" in record:
        origin = record["imported_from"]
        source_root = _reuse_root(origin)
        for relative, digest in origin["source_files"].items():
            source_path = raw_path(source_root, relative)
            if not source_path.is_file() or file_sha256(source_path) != digest:
                raise ValueError(f"Reused training source changed: {source_path}")
        if record["sha256"] != origin["source_files"][record["file"]]:
            raise ValueError("Imported training bytes differ from their recorded source")
    record.update(commit_file=f"{split}/{commit_path.name}",
                  commit_sha256=file_sha256(commit_path))
    return record


def _authenticate_reused_training_arrays(root, record, config, residual_threshold):
    """Check a committed source group without solving or accepting orphan files."""
    start, stop = record["start"], record["stop"]
    count, members = stop - start, training_group_size(config)
    n = config["pde"]["cells_per_axis"] + 1
    expected_layout = {
        "log_diffusivity": ((count, members, n, n), "float64"),
        "state": ((count, members, n, n), "float64"),
        "innovations": ((count, members, n, n), "float64"),
        "base_log_diffusivity": ((count, n, n), "float64"),
        "ids": ((count,), "int64"), "candidate_ids": ((count,), "int64"),
    }
    with np.load(root / record["file"], allow_pickle=False) as archive:
        if set(archive.files) != set(expected_layout) or set(record["arrays"]) != set(expected_layout):
            raise ValueError("Training reuse source has an incompatible array inventory")
        arrays = {}
        for key, (shape, dtype) in expected_layout.items():
            value = archive[key]
            if (record["arrays"][key] != {"shape": list(shape), "dtype": dtype}
                    or value.shape != shape or str(value.dtype) != dtype or not np.isfinite(value).all()):
                raise ValueError(f"Training reuse source has invalid {key} arrays")
            arrays[key] = value
    if not np.array_equal(arrays["ids"], np.arange(start, stop)):
        raise ValueError("Training reuse source has incorrect accepted slot IDs")
    if np.any(arrays["candidate_ids"] < 0):
        raise ValueError("Training reuse source has invalid candidate IDs")
    states = arrays["state"]
    if np.any(states[:, :, (0, -1), :]) or np.any(states[:, :, :, (0, -1)]):
        raise ValueError("Training reuse source has nonzero state boundary values")
    settings = config["data"]["triple_dataset"]
    time = settings["train_time"]
    rho, beta = float(np.exp(-time)), float(np.sqrt(-np.expm1(-2*time)))
    expected_metadata = {"time": time, "rho": rho, "beta": beta, "rho_applied": True,
                         "sampling_kind": triple_sampling_kind(config, "train"),
                         "member_order": triple_member_order(config, "train")}
    if any(record.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError("Training reuse source has inconsistent OU metadata")
    reconstructed = rho*arrays["base_log_diffusivity"][:, None] + beta*arrays["innovations"]
    tolerance = 64*np.finfo(np.float64).eps*max(1., float(np.max(np.abs(reconstructed))))
    if not np.allclose(arrays["log_diffusivity"], reconstructed, rtol=0., atol=tolerance):
        raise ValueError("Training reuse source fails OU reconstruction")
    quality = record.get("quality", [])
    if len(quality) != count or any(len(group) != members for group in quality):
        raise ValueError("Training reuse source has incomplete quality records")
    for group in quality:
        for item in group:
            residual = item.get("absolute_residual", np.inf)
            if (item.get("converged") is not True or not np.isfinite(residual)
                    or not 0 <= residual <= residual_threshold):
                raise ValueError("Training reuse source contains an unqualified state")
    if "imported_from" not in record:
        accepted = {}
        with (root / record["attempts_file"]).open(encoding="utf-8") as ledger:
            for line in ledger:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue  # The authenticated summary records interrupted writes.
                if event.get("event") == "candidate_accepted":
                    slot, retry, candidate = event["id"], event["retry"], event["candidate_id"]
                    if (not start <= slot < stop or not 0 <= retry < settings["max_attempts_per_slot"]
                            or candidate != slot + retry*settings["train_triples"]):
                        raise ValueError("Training reuse source has inconsistent accepted-candidate provenance")
                    accepted[slot] = candidate
        if (set(accepted) != set(range(start, stop)) or not np.array_equal(
                arrays["candidate_ids"], [accepted[slot] for slot in range(start, stop)])):
            raise ValueError("Training reuse source candidate IDs disagree with its ledger")


def prepare_training_reuse(config, source):
    """Reuse a byte-identical committed prefix from a frozen complete/partial source.

    The prefix must end at a source shard boundary. Uncommitted files, including
    complete-looking archives absent from the source manifest, are never accepted.
    """
    config = copy.deepcopy(config)
    root = Path(source).resolve()
    files = {name: file_sha256(root / name) for name in ("triples_config.input.json", "triples_protocol.json", "triples_manifest.json")}
    old, protocol_hash, protocol = _authenticated_triple_protocol(root)
    manifest = _triple_read_json(root / "triples_manifest.json")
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
    source_tasks = set(_triple_tasks(protocol["plan"]))
    entries = manifest.get("shards", [])
    records_by_task, counts = {}, {split: 0 for split in split_names(old)}
    for entry in entries:
        task = (entry["split"], entry["start"], entry["stop"])
        if (task not in source_tasks or task in records_by_task
                or any(isinstance(value, bool) or not isinstance(value, int) for value in task[1:])):
            raise ValueError("Training reuse source has an invalid or duplicate committed shard")
        records_by_task[task] = entry
        counts[task[0]] += task[2] - task[1]
    if (manifest.get("status") not in ("complete", "partial")
            or manifest.get("protocol_hash") != protocol_hash or manifest.get("plan") != protocol["plan"]
            or manifest.get("accepted_triples") != counts
            or manifest.get("committed_forward_labels") != _committed_label_count(old, counts)
            or manifest.get("committed_shards") != len(entries) or manifest.get("total_shards") != len(source_tasks)
            or (manifest["status"] == "complete") != (len(entries) == len(source_tasks))):
        raise ValueError("Training reuse source has an inconsistent complete/partial manifest")
    # Matching bounds avoid slicing or rewriting any frozen source label bytes.
    size, total = new_data["shard_size"], new_data["train_triples"]
    target_tasks = [("train", start, min(start+size, total)) for start in range(0, total, size)]
    if any(task not in records_by_task for task in target_tasks):
        raise ValueError("Training reuse needs a complete committed prefix ending at a source shard boundary")
    solver = make_solver(old)
    load_norm = np.linalg.norm(solver._load(solver.forcing)[solver.interior])
    threshold = max(solver.absolute_tolerance, solver.relative_tolerance*load_norm)
    records = []
    for task in target_tasks:
        record = _triple_verified_record(root, task, protocol_hash)
        if record is None or records_by_task[task] != {key: value for key, value in record.items() if key != "quality"}:
            raise ValueError("Training reuse source manifest differs from its committed prefix")
        if _triple_ledger_summary(_triple_paths(root, *task)[2], protocol_hash, *task) != record.get("attempts"):
            raise ValueError("Training reuse source attempt ledger differs from its commit")
        _authenticate_reused_training_arrays(root, record, old, threshold)
        records.append(records_by_task[task])
    if any(file_sha256(root / name) != digest for name, digest in files.items()):
        raise ValueError("Training reuse source metadata changed during authentication")
    # Original producer/config/manifest fingerprints are preserved, not rewritten.
    config["training_reuse"] = {"source_root": str(root), "source_fingerprint": fingerprint,
        "source_files": files, "train_shards": records,
        "reused_labels": training_group_size(config)*new_data["train_triples"],
        "local_forward_solves": 0, "mode": "byte_identical_copy_with_original_producer_provenance"}
    if manifest["status"] == "partial" or new_data["train_triples"] != old_data["train_triples"]:
        config["training_reuse"]["source_sampling"] = {
            "source_status": manifest["status"], "train_triples": old_data["train_triples"],
            "streams": protocol["plan"]["streams"]["train"],
            "selection": "committed_training_prefix_at_original_shard_boundaries",
        }
    return config


def _import_training_shard(config, root, protocol_hash, task):
    reuse = config["training_reuse"]
    source_root = _reuse_root(reuse)
    for relative, digest in reuse["source_files"].items():
        if file_sha256(source_root / relative) != digest:
            raise ValueError("Training source fingerprint changed after planning")
    source = next(row for row in reuse["train_shards"] if (row["split"], row["start"], row["stop"]) == task)
    original = _triple_verified_record(source_root, task, reuse["source_fingerprint"]["protocol_hash"])
    if source != {key: value for key, value in original.items() if key != "quality"}:
        raise ValueError("Training source commit differs from the frozen reuse plan")
    data_path, commit_path, ledger_path = _triple_paths(root, *task)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    source_files = dict(reuse["source_files"])
    source_files.update({source[k]: source[v] for k,v in (("file","sha256"),("commit_file","commit_sha256"),("attempts_file","attempts_sha256"))})
    provenance = {"source_root": str(source_root), "source_fingerprint": reuse["source_fingerprint"],
                  "source_files": source_files, "original_attempt_costs": source["attempts"]}
    if "source_sampling" in reuse:
        provenance["source_sampling"] = reuse["source_sampling"]
    temporary = data_path.with_suffix(".import.tmp")
    shutil.copyfile(source_root / source["file"], temporary)
    os.replace(temporary, data_path)
    event = {"event": "training_labels_imported", "protocol_hash": protocol_hash,
             "split": task[0], "start": task[1], "stop": task[2], "imported_from": provenance}
    ledger_path.write_text(json.dumps(event, sort_keys=True) + "\n", encoding="utf-8")
    record = {key: value for key, value in original.items() if key not in ("commit_file", "commit_sha256", "imported_from")}
    record.update(protocol_hash=protocol_hash, imported_from=provenance,
                  attempts_sha256=file_sha256(ledger_path),
                  attempts=_triple_ledger_summary(ledger_path, protocol_hash, *task),
                  wall_seconds_this_shard_attempt=0.)
    atomic_write_json(commit_path, record)
    record.update(commit_file=commit_path.relative_to(root).as_posix(), commit_sha256=file_sha256(commit_path))
    return record


def _triple_protocol(config):
    plan = plan_triples(config)
    solver = make_solver(config)
    source_dir = Path(__file__).parent
    protocol = {"schema_version": 3, "kind": "quality_filtered_NRD_triples",
                "config": config, "plan": plan, "solver": solver.metadata(),
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
                "code_sha256": {name: file_sha256(source_dir / name) for name in
                                ("generate_data.py", "data_utility.py", "fem_solver.py")},
                "candidate_key": "candidate_id = slot_id + retry * split_total; retry=0..max_attempts_per_slot-1",
                "test_order": ["center", "minus", "plus"],
                "test_formula": "center +/- distance/2 * mass_normalized_prior_direction",
                "array_order": "C, axes [sample,point,x,y]",
                "quality_gate": "all three finite states with exact zero boundary, converged=True, 0<=absolute_residual<=max(atol,rtol*norm(load[interior]))"}
    protocol.update(training_construction=config["data"]["triple_dataset"]["training_construction"],
        split_member_order={split: triple_member_order(config, split) for split in split_names(config)},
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
    saved = _triple_read_json(root / "triples_protocol.json")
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
    # Older manifests also fingerprinted the separate sampling module.
    inventories = ({"triple_dataset.py", "data_utility.py", "fem_solver.py"},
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
    if _triple_read_json(root / "triples_config.input.json") != config:
        raise ValueError("Saved triple input configuration disagrees with protocol")
    return config, protocol_hash, expected


def authenticate_completed_triples(data_dir, *, config=None):
    """Read-only authentication of complete labels after code reorganization.

    Historical producer versions and source hashes remain immutable provenance;
    scientific metadata, every shard/commit/ledger and cost accounting must agree.
    This path never resumes incomplete generation.
    """
    root = Path(data_dir).resolve()
    config, protocol_hash, expected = _authenticated_triple_protocol(root, config=config)
    manifest = _triple_read_json(root / "triples_manifest.json")
    plan = expected["plan"]
    tasks = list(_triple_tasks(plan))
    counts = {split: plan["splits"][split]["triples"] for split in split_names(config)}
    if (manifest.get("status") != "complete" or manifest.get("protocol_hash") != protocol_hash
            or manifest.get("plan") != plan or manifest.get("accepted_triples") != counts
            or manifest.get("committed_forward_labels") != _committed_label_count(config, counts)
            or manifest.get("committed_shards") != len(tasks)
            or manifest.get("total_shards") != len(tasks)):
        raise ValueError("Read-only reuse requires a complete, authenticated triple manifest")
    entries = manifest.get("shards", [])
    if len(entries) != len(tasks):
        raise ValueError("Complete triple manifest has missing or duplicate shards")
    for split in split_names(config):
        expected_names = {path.name for task in tasks if task[0] == split
                          for path in _triple_paths(root, *task)}
        actual_names = {path.name for path in raw_path(root, split).glob("*") if path.is_file()}
        if actual_names != expected_names:
            raise ValueError(f"Unexpected or missing files in triple split {split}")
    sums = {key: 0 for key in (
        "forward_attempts", "finished_forward_attempts", "passed_point_checks", "failed_point_checks",
        "accepted_candidate_attempts", "rejected_candidate_attempts", "interrupted_evaluations", "incomplete_log_lines")}
    counters = {}
    for task, entry in zip(tasks, entries):
        record = _triple_verified_record(root, task, protocol_hash)
        if record is None or entry != {key: value for key, value in record.items() if key != "quality"}:
            raise ValueError("Complete triple manifest differs from its shard commit")
        ledger = _triple_ledger_summary(_triple_paths(root, *task)[2], protocol_hash, *task)
        if ledger != record.get("attempts"):
            raise ValueError("Triple attempt accounting differs from its committed ledger")
        for key in sums:
            sums[key] += ledger[key]
        for key, value in ledger["solver_counters"].items():
            counters[key] = counters.get(key, 0) + value
    if manifest.get("attempt_costs") != {**sums, "solver_counters": counters}:
        raise ValueError("Complete triple manifest attempt accounting mismatch")
    return manifest


def run_triples(config, output_dir, *, workers=1, max_new_shards=None):
    """Generate qualified groups, reusing authenticated committed shards.

    Only explicit callers invoke generation; :func:`plan_triples` is read-only.
    A numerical candidate failure rejects the entire group. Unexpected errors
    stop this run while preserving committed shards and all flushed attempts.
    """
    plan = plan_triples(config)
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
    tasks = list(_triple_tasks(plan))
    with _exclusive_lock(root):
        protocol_path = root / "triples_protocol.json"
        config_path = root / "triples_config.input.json"
        manifest_path = root / "triples_manifest.json"
        if protocol_path.exists():
            saved = _triple_read_json(protocol_path)
            if manifest_path.exists() and _triple_read_json(manifest_path).get("status") == "complete":
                manifest = authenticate_completed_triples(root, config=config)
                return {**manifest, "new_shards": 0, "new_forward_solves": 0,
                        "workers": workers, "output_dir": str(root)}
            if saved.get("protocol_hash") != protocol_hash or saved.get("protocol") != protocol:
                raise ValueError("Triple configuration, code, versions, or solver protocol mismatch")
        else:
            if config_path.exists() or manifest_path.exists() or any(
                    folder.exists() and any(folder.iterdir())
                    for folder in (raw_path(root, split) for split in split_names(config))):
                raise ValueError("Existing triple files have no matching triples_protocol.json; refusing to overwrite")
            inverse_path = root / "protocol.json"
            if inverse_path.exists():
                inverse = _triple_read_json(inverse_path)
                inverse_protocol = inverse.get("protocol", {})
                if (canonical_hash(inverse_protocol) != inverse.get("protocol_hash")
                        or inverse_protocol.get("config") != config
                        or inverse_protocol.get("generation_scope") != "inverse_observations_only"):
                    raise ValueError("Existing NRD root does not contain matching inverse observations")
            elif any(path.name != ".generation.lock" for path in root.iterdir()):
                raise ValueError("Nonempty output root has no recognizable NRD protocol")
            atomic_write_json(protocol_path, {"protocol": protocol, "protocol_hash": protocol_hash})
        if config_path.exists() and _triple_read_json(config_path) != config:
            raise ValueError("Saved triple input configuration disagrees with protocol")
        if manifest_path.exists():
            old_manifest = _triple_read_json(manifest_path)
            if old_manifest.get("protocol_hash") != protocol_hash:
                raise ValueError("Foreign triple manifest")
            expected_commit_names = {f"{task[0]}/{_triple_paths(root, *task)[1].name}" for task in tasks}
            for entry in old_manifest["shards"]:
                name = entry.get("commit_file")
                if name not in expected_commit_names:
                    raise ValueError("Manifest names an unexpected shard commit")
                commit_path = raw_path(root, name)
                if not commit_path.is_file() or file_sha256(commit_path) != entry.get("commit_sha256"):
                    raise ValueError(f"Triple commit checksum mismatch: {commit_path}")
        if not config_path.exists():
            atomic_write_json(config_path, config)
        expected_commits = {_triple_paths(root, *task)[1] for task in tasks}
        for split in split_names(config):
            # Pre-create shared split parents before any Windows worker races.
            folder = raw_path(root, split)
            folder.mkdir(parents=True, exist_ok=True)
            for path in folder.glob("*.json"):
                if path not in expected_commits:
                    raise ValueError(f"Unexpected shard commit: {path}")
        records, ledgers = {}, {}
        for task in tasks:
            record = _triple_verified_record(root, task, protocol_hash)
            if record is not None:
                records[task] = record
            ledgers[task] = _triple_ledger_summary(_triple_paths(root, *task)[2], protocol_hash, *task)

        def publish(error=None):
            accepted = {split: sum(stop - start for stage, start, stop in records if stage == split) for split in split_names(config)}
            counters = {}
            for value in ledgers.values():
                for key, count in value["solver_counters"].items():
                    counters[key] = counters.get(key, 0) + count
            audit_keys = ("forward_attempts", "finished_forward_attempts", "passed_point_checks", "failed_point_checks",
                          "accepted_candidate_attempts", "rejected_candidate_attempts", "interrupted_evaluations", "incomplete_log_lines")
            manifest = {"protocol_hash": protocol_hash, "status": "aborted" if error else ("complete" if len(records) == len(tasks) else "partial"),
                        "plan": plan, "accepted_triples": accepted,
                        "committed_forward_labels": _committed_label_count(config, accepted),
                        "committed_shards": len(records), "total_shards": len(tasks),
                        "attempt_costs": {**{key: sum(value[key] for value in ledgers.values()) for key in audit_keys},
                                          "solver_counters": counters},
                        "cost_note": "Counters sum finished solver attempts, including rejected and recomputed uncommitted work. Interrupted evaluations or incomplete log lines signal additional unknown work; it is never silently counted as zero.",
                        "shards": [{key: value for key, value in records[task].items() if key != "quality"}
                                   for task in tasks if task in records]}
            if error is not None:
                manifest["error"] = {"type": type(error).__name__, "message": str(error)}
            atomic_write_json(manifest_path, manifest)
            return manifest

        pending = [task for task in tasks if task not in records]
        if max_new_shards is not None:
            pending = pending[:max_new_shards]
        new_shards = 0
        def accept(task, record):
            nonlocal new_shards
            records[task], ledgers[task] = record, record["attempts"]
            new_shards += 1
            publish()
            print(f"NRD triples: {len(records)}/{len(tasks)} shards committed; {task[0]} [{task[1]}, {task[2]})", flush=True)
        publish()
        try:
            if workers == 1:
                if pending:
                    _triple_initialize_worker(config, str(root), protocol_hash)
                for task in pending:
                    accept(task, _triple_generate_shard(task))
            elif pending:
                # Bounded submission prevents an error from leaving an entire
                # dataset queued. At most workers shards may finish on abort.
                with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                         initializer=_triple_initialize_worker, initargs=(config, str(root), protocol_hash)) as pool:
                    todo = iter(pending)
                    futures = {pool.submit(_triple_generate_shard, task): task for task in [next(todo) for _ in range(min(workers, len(pending)))]}
                    try:
                        while futures:
                            finished, _ = wait(futures, return_when=FIRST_COMPLETED)
                            for future in finished:
                                task = futures.pop(future)
                                accept(task, future.result())
                                following = next(todo, None)
                                if following is not None:
                                    futures[pool.submit(_triple_generate_shard, following)] = following
                    except BaseException:
                        for future in futures:
                            future.cancel()
                        raise
        except BaseException as error:
            # Running workers have exited before rebuilding the manifest.
            for task in pending:
                record = _triple_verified_record(root, task, protocol_hash)
                if record is not None:
                    records[task] = record
                ledgers[task] = _triple_ledger_summary(_triple_paths(root, *task)[2], protocol_hash, *task)
            publish(error)
            raise
        result = publish()
        return {**result, "new_shards": new_shards, "workers": workers, "output_dir": str(root)}


def _existing_generation_config(root, requested):
    """Reuse the original training metadata only for matching complete datasets.

    The training loss evolved independently of PDE labels. A historical
    producer may also have copied authenticated training shards. The normal
    complete-data path still checks all manifests, ledgers and source hashes.
    """
    manifest = root / "triples_manifest.json"
    if not manifest.is_file() or _triple_read_json(manifest).get("status") != "complete":
        return requested
    frozen = _triple_read_json(root / "triples_config.input.json")
    metadata = {"status", "training_plan", "output_dir", "training_reuse"}
    if ({k: v for k, v in requested.items() if k not in metadata}
            == {k: v for k, v in frozen.items() if k not in metadata}):
        return frozen
    return requested


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Physical protocol (default: nrd_triples.json)")
    parser.add_argument("--output-dir", type=Path, help="Override the M/t dataset directory or, with --subsets, the subset root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--triples", action="store_true", help="Generate quality-controlled training/validation groups and centered-test triples")
    mode.add_argument("--subsets", action="store_true", help="Materialize nested equal-label training subsets from saved triples; zero PDE solves")
    mode.add_argument("--verify", action="store_true", help="Independently verify saved triples and write an audit report; zero PDE solves")
    parser.add_argument("--data-dir", type=Path, help="Source triple dataset for --subsets or --verify (default: data/NRD/data/m3_t2p5e-3_val512_test512_d1e-3)")
    parser.add_argument("--output", type=Path, help="Report path for --verify (default: data/NRD/checks/m3_t2p5e-3_val512_test512_d1e-3/triples_verification.json)")
    parser.add_argument("--scales", nargs="+", type=float, help="Scales for --subsets (default: 0.25 0.5 1 2)")
    parser.add_argument("--workers", type=int, help="Parallel shard workers for --triples (default: 4)")
    parser.add_argument("--M", type=int, help="OU group size for --triples, or select and check an existing --subsets dataset")
    parser.add_argument("--t", type=float, help="OU time for --triples, or select and check an existing --subsets dataset")
    parser.add_argument("--diol-only", action="store_true", help="Generate only DIOL groups and centered tests; requires --training-labels")
    parser.add_argument("--training-labels", type=int, help="Total accepted training labels for --diol-only; train groups equal labels/M")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--generate", action="store_true", help="Explicitly write labels or materialize saved-data subsets")
    action.add_argument("--dry-run", action="store_true", help="Print the plan without creating files (default for generation and subsets; opt-in for verification)")
    parser.add_argument("--max-new-shards", type=int)
    parser.add_argument("--reuse-training-from", type=Path, help="Copy a committed training prefix from a complete or paused dataset; generate only new held-out labels")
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
        from .data_utility import DEFAULT_VERIFY_DATA, DEFAULT_VERIFY_OUTPUT, verify_triples
        data_dir, output = args.data_dir or DEFAULT_VERIFY_DATA, args.output or DEFAULT_VERIFY_OUTPUT
        if args.dry_run:
            result = {"mode": "dry_run", "operation": "verify_triples", "data_dir": str(data_dir.resolve()),
                      "output": str(output.resolve()), "inputs_authenticated": False, "solver_initialized": False,
                      "verification_forward_solves": 0,
                      "scope": "all shard bytes, arrays, constructions and ledgers; prior RNG and nonlinear residuals for the first triple per shard"}
        else:
            result = verify_triples(data_dir, output)
        print(json.dumps(result, indent=2, allow_nan=False))
        if not args.dry_run and result["status"] != "passed":
            raise SystemExit(2)
        return result
    if args.output is not None:
        parser.error("--output requires --verify")
    if args.subsets:
        if args.config is not None or args.workers is not None or args.max_new_shards is not None:
            parser.error("--subsets uses saved source configuration; --config/--workers/--max-new-shards do not apply")
        from .data_utility import build_subsets, plan_subsets
        data_dir = resolve_data_dir(args.data_dir, M=args.M, t=args.t)
        scales = args.scales if args.scales is not None else (0.25, 0.5, 1, 2)
        operation = build_subsets if args.generate else plan_subsets
        result = operation(data_dir, args.output_dir, scales=scales)
        print(json.dumps(result, indent=2, allow_nan=False))
        return result
    if args.data_dir is not None or args.scales is not None:
        parser.error("--data-dir and --scales require --subsets; --data-dir also accepts --verify")
    if args.workers is not None and not args.triples:
        parser.error("--workers requires --triples")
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
        result = run_triples(config, output_dir,
                             workers=args.workers if args.workers is not None else 4,
                             max_new_shards=args.max_new_shards)
    else:
        if args.workers is not None:
            _triple_integer(args.workers, "workers", 1)
        if args.max_new_shards is not None:
            _triple_integer(args.max_new_shards, "max_new_shards")
        result = plan_triples(config)
        result["output_dir"] = str(output_dir)
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
