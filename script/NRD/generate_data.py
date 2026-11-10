"""Deterministic, resumable NRD labels and independent dataset verification.

An NPZ followed by its JSON checksum record is a committed shard. Interrupted
uncommitted shards reuse identical RNG keys. Training reuses saved center labels.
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
import time
import uuid
import numpy as np
import scipy

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "script.NRD"

from .data_utility import (
    DEFAULT_CONFIG, GaussianFEMPrior, _exclusive_lock, atomic_write_json, atomic_write_npz,
    canonical_hash, file_sha256, inclusion_truth, load_config, load_npz,
    make_solver, observation_matrix, ou_triple, ou_neighbors, uses_neighbor_only_training,
    sensor_coordinates, standard_normal, validate_config,
)

STAGES = ("centers", "train", "validation", "test", "inverse")
STREAMS = {"centers": 10, "train": [10, 11, 12],
           "validation": [20, 21, 22], "test": 30, "noise": 41}


def smoke_config(config):
    config = copy.deepcopy(config)
    config["pde"]["cells_per_axis"] = 8
    config["inverse"]["parameter_dimension"] = 81
    config["data"].update(center_pool_size=6, centers_with_neighbors=2,
                          validation_triples=2, test_centers=2, shard_size=2,
                          training_forward_labels=10)
    config["output_dir"] = "data/NRD/smoke"
    config["smoke_test"] = True
    return config


def counts(config):
    data = config["data"]
    result = dict(zip(STAGES, (data["center_pool_size"], data["centers_with_neighbors"],
                               data["validation_triples"], data["test_centers"], 1)))
    for key, value in {**result, "shard_size": data["shard_size"]}.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < (1 if key == "shard_size" else 0):
            raise ValueError(f"Invalid count: {key}")
    if result["train"] > result["centers"]:
        raise ValueError("Training triples require a corresponding independent center")
    return result


def generation_plan(config, stages=STAGES):
    if uses_neighbor_only_training(config) and tuple(stages) != ("inverse",):
        raise ValueError("Neighbor-only training requires --triples; non-triple generation is the legacy base-plus-two protocol")
    number = counts(config)
    if not stages or any(stage not in STAGES for stage in stages) or len(set(stages)) != len(stages):
        raise ValueError("Choose unique generation stages from " + ", ".join(STAGES))
    cost = dict(zip(STAGES, (number["centers"], 2*number["train"],
                             3*number["validation"], number["test"], 1)))
    return {"mode": "dry_run", "stages": list(stages), "samples": number,
            "parameter_dimension": (config["pde"]["cells_per_axis"] + 1)**2,
            "forward_solves": {stage: cost[stage] for stage in stages},
            "total_forward_solves": sum(cost[stage] for stage in stages),
            "streams": STREAMS, "shard_size": config["data"]["shard_size"],
            "output_dir": config["output_dir"]}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _paths(root, stage, start, stop):
    base = root / ("inverse" if stage == "inverse" else f"{stage}/{start:08d}-{stop:08d}")
    return base.with_suffix(".npz"), base.with_suffix(".json")


def _verified_record(root, stage, start, stop, protocol_hash):
    data_path, record_path = _paths(root, stage, start, stop)
    if not record_path.exists():
        return None
    record = _read_json(record_path)
    if (record.get("protocol_hash") != protocol_hash or record.get("stage") != stage
            or record.get("start") != start or record.get("stop") != stop
            or record.get("file") != data_path.relative_to(root).as_posix()):
        raise ValueError(f"Invalid shard commit record: {record_path}")
    if not data_path.is_file() or file_sha256(data_path) != record["sha256"]:
        raise ValueError(f"Shard checksum mismatch: {data_path}")
    return record


def run_generation(config, output_dir, *, stages=STAGES, max_new_shards=None,
                   solver_factory=make_solver):
    """Explicit generation API. CLI callers must opt in with ``--generate``."""
    validate_config(config)
    generation_plan(config, stages)
    if max_new_shards is not None and (isinstance(max_new_shards, bool)
            or not isinstance(max_new_shards, int) or max_new_shards < 0):
        raise ValueError("max_new_shards must be a nonnegative integer")
    root = Path(output_dir)
    if (root.exists() and not (root / "protocol.json").exists()
            and not (tuple(stages) == ("inverse",) and (root / "triples_protocol.json").exists())
            and any(path.name != ".generation.lock" for path in root.iterdir())):
        raise ValueError("Nonempty output directory has no NRD protocol; refusing legacy or foreign data")
    with _exclusive_lock(root):
        # Adding inverse observations is the sole permitted legacy operation
        # inside a complete triple cohort. Authenticate its exact scientific
        # config and every committed shard before constructing a solver.
        inverse_cohort = tuple(stages) == ("inverse",) and (root / "triples_protocol.json").exists()
        triple_source = None
        if inverse_cohort:
            cohort = authenticate_completed_triples(root, config=config)
            triple_source = {"protocol_hash": cohort["protocol_hash"],
                             "manifest_sha256": file_sha256(root / "triples_manifest.json")}
        if not (root / "protocol.json").exists():
            if inverse_cohort:
                reserved = ("config.input.json", "manifest.json", "inverse.npz", "inverse.json",
                            "solver_attempts.jsonl", "errors.jsonl")
                if any((root / name).exists() for name in reserved):
                    raise ValueError("Unowned inverse artifacts exist without an inverse generation protocol")
            elif any(path.name != ".generation.lock" for path in root.iterdir()):
                raise ValueError("Nonempty output directory has no NRD protocol; refusing legacy or foreign data")
        solver = solver_factory(config)
        source_dir = Path(__file__).parent
        protocol = {"schema_version": 1, "config": config, "streams": STREAMS,
                    "solver": solver.metadata(),
                    "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                 "scipy": scipy.__version__},
                    "code_sha256": {name: file_sha256(source_dir / name) for name in
                                    ("generate_data.py", "data_utility.py", "fem_solver.py")}}
        if triple_source is not None:
            protocol["inverse_triple_source"] = triple_source
        inverse_only = tuple(stages) == ("inverse",) and (inverse_cohort or uses_neighbor_only_training(config))
        if inverse_only:
            protocol["generation_scope"] = "inverse_observations_only"
        protocol_hash = canonical_hash(protocol)
        protocol_path = root / "protocol.json"
        if protocol_path.exists():
            old = _read_json(protocol_path)
            if old.get("protocol_hash") != protocol_hash or old.get("protocol") != protocol:
                raise ValueError("Configuration, implementation, or solver protocol mismatch")
            config_path = root / "config.input.json"
            if config_path.exists() and _read_json(config_path) != config:
                raise ValueError("Saved input configuration disagrees with protocol")
        else:
            if not inverse_cohort and any(path.name != ".generation.lock" for path in root.iterdir()):
                raise ValueError("Nonempty output directory has no NRD protocol")
            atomic_write_json(protocol_path, {"protocol_hash": protocol_hash, "protocol": protocol})
        # A crash after protocol creation but before this write is recoverable.
        if not (root / "config.input.json").exists():
            atomic_write_json(root / "config.input.json", config)
        prior = GaussianFEMPrior(solver, config)
        n_samples, shard_size = counts(config), config["data"]["shard_size"]
        if inverse_only:
            # Triple train/validation paths overlap legacy shard names; their
            # commits belong exclusively to triples_manifest.json.
            n_samples = {stage: int(stage == "inverse") for stage in STAGES}
        seed, ou_time = config["seed"], config["data"]["ou_time"]
        new_shards = new_solves = 0
        center_cache = {}
        committed = {}

        def solve(field, stage, sample_id, member=0):
            nonlocal new_solves
            attempt = {"protocol_hash": protocol_hash, "stage": stage,
                       "sample_id": sample_id, "member": member}
            def log_attempt(record):
                with (root / "solver_attempts.jsonl").open("a", encoding="utf-8") as ledger:
                    ledger.write(json.dumps(record, allow_nan=False) + "\n")
                    ledger.flush()
            log_attempt({**attempt, "event": "started"})
            try:
                state, quality = solver.solve(field)
                if not np.isfinite(state).all() or quality.get("converged") is False:
                    raise RuntimeError("Solver returned a nonfinite or unconverged label")
                new_solves += 1
                log_attempt({**attempt, "event": "succeeded", "quality": quality})
                return state, quality
            except Exception as error:
                failure = {**attempt, "event": "failed", "error": type(error).__name__, "message": str(error)}
                log_attempt(failure)
                with (root / "errors.jsonl").open("a", encoding="utf-8") as ledger:
                    ledger.write(json.dumps(failure) + "\n")
                raise

        def center(sample_id):
            start = sample_id // shard_size * shard_size
            stop = min(start + shard_size, n_samples["centers"])
            if start not in center_cache:
                if _verified_record(root, "centers", start, stop, protocol_hash) is None:
                    raise ValueError(f"Generate center shard [{start}, {stop}) before its training neighbors")
                center_cache.clear()
                center_cache[start] = load_npz(_paths(root, "centers", start, stop)[0])
            arrays = center_cache[start]
            offset = sample_id-start
            if arrays["ids"][offset] != sample_id:
                raise ValueError("Center shard sample ordering mismatch")
            return arrays["log_diffusivity"][offset], arrays["state"][offset]

        def make_shard(stage, start, stop):
            quality, fields, states, innovations = [], [], [], []
            if stage == "inverse":
                field = inclusion_truth(solver.nodes, config)
                state, diagnostics = solve(field, stage, 0)
                coordinates = sensor_coordinates(config)
                clean = observation_matrix(solver.nodes, coordinates) @ state.reshape(-1)
                noise_std = float(config["observation"]["noise_fraction"] * np.max(np.abs(clean)))
                if noise_std <= 0 or not np.isfinite(noise_std):
                    raise ValueError("Inverse noise standard deviation must be positive")
                noise = noise_std * standard_normal(seed, STREAMS["noise"], 0, len(clean))
                return {"log_diffusivity": field, "state": state, "observation_coordinates": coordinates,
                        "observations": clean+noise, "clean_observations": clean,
                        "noise": noise, "noise_std": noise_std}, [diagnostics]
            for sample_id in range(start, stop):
                if stage in ("train", "validation"):
                    triple, innovation = ou_triple(prior, seed, STREAMS[stage], sample_id, ou_time)
                    innovations.append(innovation)
                    labels, first = [], 0
                    if stage == "train":
                        saved_field, saved_state = center(sample_id)
                        if not np.array_equal(triple[0], saved_field):
                            raise ValueError("Deterministic training center disagrees with stored center")
                        labels.append(saved_state)
                        first = 1
                    for member in range(first, 3):
                        state, diagnostics = solve(triple[member], stage, sample_id, member)
                        labels.append(state)
                        quality.append(diagnostics)
                    fields.append(triple)
                    states.append(labels)
                else:
                    field = prior.sample(seed, STREAMS[stage], sample_id)
                    state, diagnostics = solve(field, stage, sample_id)
                    fields.append(field)
                    states.append(state)
                    quality.append(diagnostics)
            arrays = {"ids": np.arange(start, stop), "log_diffusivity": np.asarray(fields),
                      "state": np.asarray(states)}
            if innovations:
                arrays["innovations"] = np.asarray(innovations)
            return arrays, quality

        def manifest():
            records = [{key: record[key] for key in
                        ("stage", "start", "stop", "file", "sha256", "forward_solves")}
                       for record in committed.values()]
            completed = {stage: sum(r["stop"]-r["start"] for r in records if r["stage"] == stage)
                         for stage in STAGES}
            result = {"protocol_hash": protocol_hash, "status": "complete" if completed == n_samples else "incomplete",
                      "samples_completed": completed, "samples_expected": n_samples,
                      "forward_solves_committed": sum(r["forward_solves"] for r in records),
                      "shards": records}
            atomic_write_json(root / "manifest.json", result)
            return result

        # Check every committed byte once per invocation, not after every new shard.
        for stage in STAGES:
            for start in range(0, n_samples[stage], shard_size):
                stop = min(start+shard_size, n_samples[stage])
                record = _verified_record(root, stage, start, stop, protocol_hash)
                if record is not None:
                    committed[stage, start] = record
        result = manifest()
        for stage in STAGES:
            if stage not in stages:
                continue
            for start in range(0, n_samples[stage], shard_size):
                stop = min(start+shard_size, n_samples[stage])
                if (stage, start) in committed:
                    continue
                if max_new_shards is not None and new_shards >= max_new_shards:
                    return {**result, "new_shards": new_shards, "new_forward_solves": new_solves,
                            "next_stage": stage, "next_start": start}
                arrays, quality = make_shard(stage, start, stop)
                data_path, record_path = _paths(root, stage, start, stop)
                atomic_write_npz(data_path, **arrays)
                record = {"protocol_hash": protocol_hash, "stage": stage, "start": start, "stop": stop,
                          "file": data_path.relative_to(root).as_posix(), "sha256": file_sha256(data_path),
                          "arrays": {key: {"shape": list(np.shape(value)), "dtype": str(np.asarray(value).dtype)}
                                     for key, value in arrays.items()},
                          "forward_solves": len(quality), "quality": quality}
                atomic_write_json(record_path, record)
                committed[stage, start] = record
                new_shards += 1
                result = manifest()
        return {**result, "new_shards": new_shards, "new_forward_solves": new_solves}


_TRIPLE_SPLITS = ("train", "validation", "test")
_TRIPLE_STREAMS = {"train": [10, 11, 12], "validation": [20, 21, 22], "test": [30, 31]}
_TRIPLE_QUALITY_POLICY = "require_all_three_converged_residual_and_finite"
_TRIPLE_WORKER = None


def triple_streams(config):
    streams = copy.deepcopy(_TRIPLE_STREAMS)
    if uses_neighbor_only_training(config):
        streams["train"].append(13)
    return streams


def triple_member_order(config, split):
    if split == "test":
        return ["center", "minus", "plus"]
    if split == "train" and uses_neighbor_only_training(config):
        return ["OU_neighbor_1", "OU_neighbor_2", "OU_neighbor_3"]
    return ["center", "OU_neighbor_1", "OU_neighbor_2"]


def triple_sampling_kind(config, split):
    if split == "test":
        return "centered_symmetric"
    if split == "train" and uses_neighbor_only_training(config):
        return "stationary_OU_three_neighbors_without_base"
    return "stationary_OU_two_neighbors"


def _triple_integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def plan_triples(config):
    """Validate and describe the dataset without creating files or a solver."""
    validate_config(config)
    data = config["data"]["triple_dataset"]
    shard_size = _triple_integer(data["shard_size"], "shard_size", 1)
    _triple_integer(data["max_attempts_per_slot"], "max_attempts_per_slot", 1)
    if data["quality_policy"] != _TRIPLE_QUALITY_POLICY:
        raise ValueError(f"quality_policy must be {_TRIPLE_QUALITY_POLICY}")
    optional_conventions = {
        "test_construction": "center_minus_plus_with_half_beta_prior_innovation",
        "failure_policy": "record_rejected_whole_triple_and_fill_slot_with_deterministic_candidate",
    }
    for name, required in optional_conventions.items():
        if name in data and data[name] != required:
            raise ValueError(f"{name} must be {required}")
    splits = {}
    for split in _TRIPLE_SPLITS:
        count = _triple_integer(data[f"{split}_triples"], f"{split}_triples")
        t = data[f"{split}_time"]
        if isinstance(t, bool) or not np.isfinite(t) or t <= 0:
            raise ValueError(f"{split}_time must be finite and positive")
        splits[split] = {"triples": count, "time": float(t),
                         "shards": (count + shard_size - 1) // shard_size,
                         "minimum_forward_solves": 3 * count}
        if uses_neighbor_only_training(config):
            splits[split].update(member_order=triple_member_order(config, split),
                                 sampling_kind=triple_sampling_kind(config, split),
                                 base_has_label=split != "train")
    return {"mode": "plan", "splits": splits, "shard_size": shard_size,
            "total_triples": sum(s["triples"] for s in splits.values()),
            "minimum_forward_solves": sum(s["minimum_forward_solves"] for s in splits.values()),
            "nodes_per_axis": config["pde"]["cells_per_axis"] + 1,
            "streams": triple_streams(config), "output_dir": config["output_dir"],
            "quality_policy": _TRIPLE_QUALITY_POLICY,
            "max_attempts_per_slot": data["max_attempts_per_slot"]}


def _triple_read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _triple_paths(root, split, start, stop):
    stem = Path(root) / split / f"{start:08d}-{stop:08d}"
    return stem.with_suffix(".npz"), stem.with_suffix(".json"), stem.with_suffix(".attempts.jsonl")


def _triple_tasks(plan):
    for split in _TRIPLE_SPLITS:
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
    t = float(data[f"{split}_time"])
    if split == "train" and uses_neighbor_only_training(config):
        fields, innovations, base = ou_neighbors(prior, config["seed"], triple_streams(config)[split], candidate_id, t)
        return (fields, innovations, base) if with_base else (fields, innovations)
    if split != "test":
        fields, innovations = ou_triple(prior, config["seed"], _TRIPLE_STREAMS[split], candidate_id, t)
        return (fields, innovations, fields[0]) if with_base else (fields, innovations)
    center = prior.sample(config["seed"], _TRIPLE_STREAMS[split][0], candidate_id)
    direction = prior.sample(config["seed"], _TRIPLE_STREAMS[split][1], candidate_id)
    beta = np.sqrt(-np.expm1(-2 * t))
    fields = np.stack((center, center - beta * direction / 2, center + beta * direction / 2))
    return (fields, direction[None], center) if with_base else (fields, direction[None])


def _triple_generate_shard(task):
    split, start, stop = task
    context = _TRIPLE_WORKER
    config, root, protocol_hash = context["config"], context["root"], context["protocol_hash"]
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
                for point in range(3):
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
    if split == "train" and uses_neighbor_only_training(config):
        arrays["base_log_diffusivity"] = np.asarray(bases, dtype=np.float64)
    atomic_write_npz(data_path, **arrays)
    t = float(config["data"]["triple_dataset"][f"{split}_time"])
    record = {"protocol_hash": protocol_hash, "split": split, "start": start, "stop": stop,
              "file": data_path.relative_to(root).as_posix(), "sha256": file_sha256(data_path),
              "sampling_kind": triple_sampling_kind(config, split),
              "time": t, "beta": float(np.sqrt(-np.expm1(-2*t))), "rho": float(np.exp(-t)),
              "rho_applied": split != "test",
              "member_order": triple_member_order(config, split),
              "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in arrays.items()},
              "attempts_file": ledger_path.relative_to(root).as_posix(),
              "attempts_sha256": file_sha256(ledger_path),
              "attempts": _triple_ledger_summary(ledger_path, protocol_hash, *task),
              "quality": qualities, "wall_seconds_this_shard_attempt": time.perf_counter() - started}
    atomic_write_json(commit_path, record)
    # The manifest authenticates the entire commit (including per-point quality)
    # without embedding that large quality table in every manifest rewrite.
    record.update(commit_file=commit_path.relative_to(root).as_posix(),
                  commit_sha256=file_sha256(commit_path))
    return record


def _triple_verified_record(root, task, protocol_hash):
    data_path, commit_path, ledger_path = _triple_paths(root, *task)
    if not commit_path.exists():
        if data_path.exists() and not ledger_path.exists():
            raise ValueError(f"Unowned uncommitted data: {data_path}")
        return None
    record = _triple_read_json(commit_path)
    split, start, stop = task
    expected = {"protocol_hash": protocol_hash, "split": split, "start": start, "stop": stop,
                "file": data_path.relative_to(root).as_posix(),
                "attempts_file": ledger_path.relative_to(root).as_posix()}
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Foreign triple shard commit: {commit_path}")
    for path, key in ((data_path, "sha256"), (ledger_path, "attempts_sha256")):
        if not path.is_file() or file_sha256(path) != record.get(key):
            raise ValueError(f"Triple shard checksum mismatch: {path}")
    record.update(commit_file=commit_path.relative_to(root).as_posix(),
                  commit_sha256=file_sha256(commit_path))
    return record


def _triple_protocol(config):
    plan = plan_triples(config)
    solver = make_solver(config)
    source_dir = Path(__file__).parent
    protocol = {"schema_version": 1, "kind": "quality_filtered_NRD_triples",
                "config": config, "plan": plan, "solver": solver.metadata(),
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
                "code_sha256": {name: file_sha256(source_dir / name) for name in
                                ("generate_data.py", "data_utility.py", "fem_solver.py")},
                "candidate_key": "candidate_id = slot_id + retry * split_total; retry=0..max_attempts_per_slot-1",
                "train_validation_order": ["center", "OU_neighbor_1", "OU_neighbor_2"],
                "train_validation_formula": "[a, exp(-t)*a+beta*z1, exp(-t)*a+beta*z2]",
                "test_order": ["center", "minus", "plus"],
                "test_formula": "[a, a-beta*z/2, a+beta*z/2]; no OU drift of the center",
                "beta": "sqrt(-expm1(-2*t))", "array_order": "C, axes [sample,point,x,y]",
                "quality_gate": "all three finite states with exact zero boundary, converged=True, 0<=absolute_residual<=max(atol,rtol*norm(load[interior]))"}
    if uses_neighbor_only_training(config):
        protocol.pop("train_validation_order")
        protocol.pop("train_validation_formula")
        protocol.update(schema_version=2, training_construction=config["data"]["triple_dataset"]["training_construction"],
            split_member_order={split: triple_member_order(config, split) for split in _TRIPLE_SPLITS},
            train_formula="[exp(-t)*base+beta*z1, exp(-t)*base+beta*z2, exp(-t)*base+beta*z3]",
            validation_formula="[a, exp(-t)*a+beta*z1, exp(-t)*a+beta*z2]",
            training_base="base_log_diffusivity metadata only; no state label or PDE solve",
            fno_selection="first endpoint of first 3N accepted independent groups; shared with DIOL first N groups")
    return protocol


def authenticate_completed_triples(data_dir, *, config=None):
    """Read-only authentication of a complete dataset after code reorganization.

    Historical producer versions and source hashes remain immutable provenance;
    they do not need to describe the current reader. Scientific conventions,
    configuration, solver metadata, every shard/commit/ledger and cost accounting
    must still authenticate. This is never used to resume incomplete generation.
    """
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
    inventories = ({"triple_dataset.py", "data_utility.py", "fem_solver.py"},
                   {"generate_data.py", "data_utility.py", "fem_solver.py"})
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
    manifest = _triple_read_json(root / "triples_manifest.json")
    plan = expected["plan"]
    tasks = list(_triple_tasks(plan))
    counts = {split: plan["splits"][split]["triples"] for split in _TRIPLE_SPLITS}
    if (manifest.get("status") != "complete" or manifest.get("protocol_hash") != protocol_hash
            or manifest.get("plan") != plan or manifest.get("accepted_triples") != counts
            or manifest.get("committed_forward_labels") != 3 * sum(counts.values())
            or manifest.get("committed_shards") != len(tasks)
            or manifest.get("total_shards") != len(tasks)):
        raise ValueError("Read-only reuse requires a complete, authenticated triple manifest")
    entries = manifest.get("shards", [])
    if len(entries) != len(tasks):
        raise ValueError("Complete triple manifest has missing or duplicate shards")
    for split in _TRIPLE_SPLITS:
        expected_names = {path.name for task in tasks if task[0] == split
                          for path in _triple_paths(root, *task)}
        actual_names = {path.name for path in (root / split).glob("*") if path.is_file()}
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
    """Generate qualified triples, reusing authenticated committed shards.

    Only explicit callers invoke generation; :func:`plan_triples` is read-only.
    A numerical candidate failure rejects the entire triple. Unexpected errors
    stop this run while preserving committed shards and all flushed attempts.
    """
    plan = plan_triples(config)
    workers = _triple_integer(workers, "workers", 1)
    if max_new_shards is not None:
        _triple_integer(max_new_shards, "max_new_shards")
    config = copy.deepcopy(config)
    root = Path(output_dir).resolve()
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
                    (root / split).exists() and any((root / split).iterdir()) for split in _TRIPLE_SPLITS):
                raise ValueError("Existing triple files have no matching triples_protocol.json; refusing to overwrite")
            legacy_path = root / "protocol.json"
            if legacy_path.exists():
                legacy = _triple_read_json(legacy_path)
                old_protocol = legacy.get("protocol", {})
                old_config = old_protocol.get("config", {})
                if (canonical_hash(old_protocol) != legacy.get("protocol_hash")
                        or old_config.get("problem") != config["problem"]
                        or any(old_config.get(key) != config[key] for key in ("pde", "prior"))):
                    raise ValueError("Existing NRD root has a different PDE/prior or invalid protocol")
            elif any(path.name != ".generation.lock" for path in root.iterdir()):
                raise ValueError("Nonempty output root has no recognizable NRD protocol")
            atomic_write_json(protocol_path, {"protocol": protocol, "protocol_hash": protocol_hash})
        if config_path.exists() and _triple_read_json(config_path) != config:
            raise ValueError("Saved triple input configuration disagrees with protocol")
        if manifest_path.exists():
            old_manifest = _triple_read_json(manifest_path)
            if old_manifest.get("protocol_hash") != protocol_hash:
                raise ValueError("Foreign triple manifest")
            expected_commit_names = {_triple_paths(root, *task)[1].relative_to(root).as_posix() for task in tasks}
            for entry in old_manifest["shards"]:
                name = entry.get("commit_file")
                if name not in expected_commit_names:
                    raise ValueError("Manifest names an unexpected shard commit")
                commit_path = root / name
                if not commit_path.is_file() or file_sha256(commit_path) != entry.get("commit_sha256"):
                    raise ValueError(f"Triple commit checksum mismatch: {commit_path}")
        if not config_path.exists():
            atomic_write_json(config_path, config)
        expected_commits = {_triple_paths(root, *task)[1] for task in tasks}
        for split in _TRIPLE_SPLITS:
            # Pre-create shared split parents before any Windows worker races.
            (root / split).mkdir(parents=True, exist_ok=True)
            for path in (root / split).glob("*.json"):
                if path not in expected_commits:
                    raise ValueError(f"Unexpected shard commit: {path}")
        records, ledgers = {}, {}
        for task in tasks:
            record = _triple_verified_record(root, task, protocol_hash)
            if record is not None:
                records[task] = record
            ledgers[task] = _triple_ledger_summary(_triple_paths(root, *task)[2], protocol_hash, *task)

        def publish(error=None):
            accepted = {split: sum(stop - start for stage, start, stop in records if stage == split) for split in _TRIPLE_SPLITS}
            counters = {}
            for value in ledgers.values():
                for key, count in value["solver_counters"].items():
                    counters[key] = counters.get(key, 0) + count
            audit_keys = ("forward_attempts", "finished_forward_attempts", "passed_point_checks", "failed_point_checks",
                          "accepted_candidate_attempts", "rejected_candidate_attempts", "interrupted_evaluations", "incomplete_log_lines")
            manifest = {"protocol_hash": protocol_hash, "status": "aborted" if error else ("complete" if len(records) == len(tasks) else "partial"),
                        "plan": plan, "accepted_triples": accepted, "committed_forward_labels": 3 * sum(accepted.values()),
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Defaults to nrd_triples.json with --triples, otherwise paper_nrd.json")
    parser.add_argument("--output-dir", type=Path, help="Destination dataset or, with --subsets, subset root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--triples", action="store_true", help="Generate quality-controlled training/validation/centered-test triples")
    mode.add_argument("--subsets", action="store_true", help="Materialize nested equal-label training subsets from saved triples; zero PDE solves")
    mode.add_argument("--verify", action="store_true", help="Independently verify saved triples and write an audit report; zero PDE solves")
    parser.add_argument("--data-dir", type=Path, help="Source triple dataset for --subsets or --verify (default: data/NRD/data/m3_t2p5e-3)")
    parser.add_argument("--output", type=Path, help="Report path for --verify (default: data/NRD/checks/m3_t2p5e-3/triples_verification.json)")
    parser.add_argument("--scales", nargs="+", type=float, help="Scales for --subsets (default: 0.25 0.5 1 2)")
    parser.add_argument("--workers", type=int, help="Parallel shard workers for --triples (default: 4)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--generate", action="store_true", help="Explicitly write labels or materialize saved-data subsets")
    action.add_argument("--dry-run", action="store_true", help="Print the plan without creating files (default for generation and subsets; opt-in for verification)")
    parser.add_argument("--smoke", action="store_true", help="Use a separate tiny 8-cell legacy dataset")
    parser.add_argument("--stages", nargs="+", choices=STAGES)
    parser.add_argument("--max-new-shards", type=int)
    args = parser.parse_args(argv)
    if args.verify:
        if (args.generate or args.config is not None or args.scales is not None or args.workers is not None
                or args.stages is not None or args.smoke or args.max_new_shards is not None or args.output_dir is not None):
            parser.error("--verify does not use --generate/--config/--scales/--workers/--stages/--smoke/--max-new-shards/--output-dir")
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
        if (args.config is not None or args.smoke or args.stages is not None
                or args.workers is not None or args.max_new_shards is not None):
            parser.error("--subsets uses saved source configuration; --config/--smoke/--stages/--workers/--max-new-shards do not apply")
        from .data_utility import build_subsets, plan_subsets
        data_dir = args.data_dir or Path(__file__).resolve().parents[2] / "data/NRD/data/m3_t2p5e-3"
        scales = args.scales if args.scales is not None else (0.25, 0.5, 1, 2)
        operation = build_subsets if args.generate else plan_subsets
        result = operation(data_dir, args.output_dir, scales=scales)
        print(json.dumps(result, indent=2, allow_nan=False))
        return result
    if args.data_dir is not None or args.scales is not None:
        parser.error("--data-dir and --scales require --subsets; --data-dir also accepts --verify")
    if args.workers is not None and not args.triples:
        parser.error("--workers requires --triples")
    config_path = args.config or (DEFAULT_CONFIG.with_name("nrd_triples.json") if args.triples else DEFAULT_CONFIG)
    config = load_config(config_path)
    if args.triples:
        if args.smoke or args.stages is not None:
            parser.error("--triples uses its own split counts; use a small --config instead of --smoke/--stages")
        output_dir = args.output_dir or Path(config["output_dir"])
        if args.generate:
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
    if args.smoke:
        config = smoke_config(config)
    output_dir = args.output_dir or Path(config["output_dir"])
    stages = args.stages if args.stages is not None else STAGES
    if args.generate:
        result = run_generation(config, output_dir, stages=stages, max_new_shards=args.max_new_shards)
    else:
        result = generation_plan(config, stages)
        result["output_dir"] = str(output_dir)
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
