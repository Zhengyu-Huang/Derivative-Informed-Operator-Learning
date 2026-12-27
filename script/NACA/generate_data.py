"""Generate NACA neighbor-only training, independent FNO and held-out data.

One global Sobol sequence is sliced into shards; engines are never reseeded
per shard. Completed shards are immutable and hashed. Only the incomplete
shard replays its existing endpoint cache on restart. Quality rejection is
recorded explicitly and is not claimed to preserve exact Sobol net balance.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Callable
import zipfile

import numpy as np

from .archives import (
    RUN_ROOT, SUFFIXES, TRAINING_ENDPOINT_ROLES, TRAINING_LAYOUT, _read_json as read_json,
    _sha256, authenticate_training_source, parameter_rows, raw_path, reuse_training, write_json,
)
from .data_utility import SU2EndpointRunner, _shape_basis, load_config
from .sampling import (
    SINGLE_FIELDS, _generate_split, _three_neighbor_samples, generate_independent_fno,
    independent_fno_samples, plan_digest, prepare_heldout, summarize_shard,
)

ROOT = Path(__file__).resolve().parents[2]


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
        return len(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def require_free_disk(directory: Path, minimum_gib: float) -> None:
    available = shutil.disk_usage(directory).free / 2**30
    if available < minimum_gib:
        raise RuntimeError(f"Only {available:.1f} GiB free; safety floor is {minimum_gib:.1f} GiB")


def assemble_shards(output: Path, shards: list[dict[str, Any]],
                    update: Callable[..., None]) -> Path:
    """Assemble one array at a time via memmap, then stream NPY entries to ZIP."""
    arrays_dir = output / "assembled_arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)
    total = sum(item["triples"] for item in shards)
    with np.load(output / shards[0]["file"], allow_pickle=False) as first:
        keys = list(first.files)
        for field_index, key in enumerate(keys):
            update("assemble", "running", field=key, field_index=field_index,
                   field_count=len(keys), completed_training_triples=total)
            target = arrays_dir / f"{key}.npy"
            values = first[key]
            old_shape, dtype = values.shape, values.dtype
            shape = old_shape if key in SINGLE_FIELDS else (total, *old_shape[1:])
            if target.exists():
                existing = np.load(target, mmap_mode="r", allow_pickle=False)
                if existing.shape != shape or existing.dtype != dtype:
                    raise ValueError(f"Existing assembled array differs: {target}")
                del existing
                continue
            partial = target.with_suffix(".npy.partial")
            if key in SINGLE_FIELDS:
                if key == "rejection_count":
                    values = np.asarray(sum(item["rejected_candidates"] for item in shards), dtype=np.int64)
                with partial.open("wb") as stream:
                    np.save(stream, values, allow_pickle=False)
            else:
                merged = np.lib.format.open_memmap(partial, mode="w+", dtype=dtype, shape=shape)
                offset = 0
                for i, item in enumerate(shards):
                    if i:
                        with np.load(output / item["file"], allow_pickle=False) as data:
                            values = data[key]
                    if values.shape != (item["triples"], *old_shape[1:]):
                        raise ValueError(f"Inconsistent shard field {key}")
                    merged[offset:offset + len(values)] = values
                    offset += len(values)
                if offset != total:
                    raise ValueError("Assembly did not cover all rows")
                merged.flush()
                del merged
            partial.replace(target)
    archive = output / "train.npz"
    partial_archive = output / "train.npz.partial"
    with zipfile.ZipFile(partial_archive, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as bundle:
        for key in keys:
            update("pack", "running", field=key, completed_training_triples=total)
            bundle.write(arrays_dir / f"{key}.npy", arcname=f"{key}.npy")
    # Recheck every ZIP entry's CRC with bounded memory before publishing.
    with zipfile.ZipFile(partial_archive) as bundle:
        if bundle.testzip() is not None:
            raise RuntimeError("Final NPZ failed its CRC check")
    partial_archive.replace(archive)
    return archive


def check_heldout_overlap(samples: dict[str, np.ndarray], output: Path,
                          fno_samples: np.ndarray | None = None) -> None:
    """Check the entire fixed training plan before the first training solve."""
    training = [samples[f"amplitude_{suffix}"] for suffix in SUFFIXES]
    forbidden = {row.tobytes() for candidates in training for row in candidates}
    for split in ("validation", "test"):
        references = parameter_rows(output / f"{split}.npz")
        # Keep the numerical equality check (including opposite signs of zero).
        for suffix, candidates in zip(SUFFIXES, training):
            for index in np.flatnonzero(np.isin(candidates[:, 0], references[:, 0])):
                if np.any(np.all(candidates[index] == references, axis=1)):
                    raise ValueError(f"Training candidate {index}/{suffix} overlaps {split}")
        forbidden.update(row.tobytes() for row in references)
    if fno_samples is None:
        return
    validation = raw_path(output, "fno_validation.npz")
    if validation.exists():
        keys = {row.tobytes() for row in parameter_rows(validation)}
        if not keys.isdisjoint(forbidden):
            raise ValueError("Training or held-out data overlaps FNO validation")
        forbidden.update(keys)
    if any(row.tobytes() in forbidden for row in fno_samples):
        raise ValueError("Independent FNO candidate overlaps DIOL or held-out data")


def _generate_shards(*, output, config, samples, protocol, protocol_hash, runner,
                     basis, baseline_holder, max_new_shards, update):
    """Resume verified shards and consume the remaining Sobol sequence in order."""
    settings = config["large_generation"]
    transport = config["local_pair_triple_transport"]
    workers = int(transport["parallel_endpoint_workers"])
    target = protocol["planned_training_triples"]
    chunk_size = protocol["shard_triples"]
    pool_size = protocol["candidate_pool"]
    bound = protocol["bounds"][1]
    rho, beta = protocol["rho"], protocol["beta"]
    shards: list[dict[str, Any]] = []
    completed = candidate_offset = rejected = new_shards = 0
    shard_count = math.ceil(target / chunk_size)
    for shard_index in range(shard_count):
        count = min(chunk_size, target - completed)
        if pool_size - candidate_offset < target - completed:
            raise RuntimeError(
                f"Fixed candidate pool exhausted: {pool_size - candidate_offset} "
                f"candidates remain for {target - completed} required accepted triples"
            )
        shard_dir = output / "shards" / f"train_{shard_index:04d}"
        shard_path = shard_dir / "train.npz"
        metadata_path = shard_dir / "metadata.json"
        if metadata_path.exists():
            metadata = read_json(metadata_path)
            if (metadata["protocol_sha256"] != protocol_hash or
                    metadata["candidate_offset"] != candidate_offset or
                    metadata["triples"] != count or _sha256(shard_path) != metadata["sha256"]):
                raise ValueError(f"Completed shard failed resume validation: {shard_dir}")
            if "value" not in baseline_holder:
                with np.load(shard_path, allow_pickle=False) as data:
                    baseline_holder["value"] = data["baseline_geometry"]
            print(f"[resume] verified shard {shard_index+1}/{shard_count}", flush=True)
        else:
            require_free_disk(output, float(settings["minimum_free_disk_gib"]))
            shard_started = time.perf_counter()
            update("generate", "running", shard_index=shard_index, shard_count=shard_count,
                   completed_training_triples=completed, committed_training_triples=completed,
                   rejected_candidates=rejected, next_candidate_index=candidate_offset)
            print(f"[shard {shard_index+1}/{shard_count}] {completed}/{target} committed; "
                  f"start candidate {candidate_offset}", flush=True)

            def progress(accepted: int, candidate: int, local_rejected: int) -> None:
                if accepted % 32 == 0 or accepted == count:
                    update("generate", "running", completed_training_triples=completed + accepted,
                           committed_training_triples=completed,
                           rejected_candidates=rejected + local_rejected,
                           last_candidate_index=candidate)

            # Rejections can consume any remaining candidates in this fixed plan.
            arrays = _generate_split(
                split="train", target_count=count,
                samples={key: value[candidate_offset:] for key, value in samples.items()},
                runner=runner, basis=basis, bound=bound, rho=rho, beta=beta,
                output_dir=shard_dir, baseline_holder=baseline_holder,
                baseline_consistency_rtol=float(transport["baseline_consistency_relative_tolerance"]),
                endpoint_workers=workers, candidate_offset=candidate_offset,
                progress_callback=progress,
            )
            metadata = {
                **summarize_shard(arrays, count=count, bound=bound, residual_limit=runner.residual_limit),
                "protocol_sha256": protocol_hash, "candidate_offset": candidate_offset,
                "file": shard_path.relative_to(output).as_posix(), "sha256": _sha256(shard_path),
                "maximum_baseline_relative_difference": float(
                    baseline_holder.get("maximum_relative_difference", 0.0)),
                "generation_wall_seconds_this_shard": time.perf_counter() - shard_started,
            }
            write_json(metadata_path, metadata)
            del arrays
            new_shards += 1
        shards.append(metadata)
        completed += count
        rejected += metadata["rejected_candidates"]
        candidate_offset = metadata["last_accepted_candidate"] + 1
        baseline_holder["maximum_relative_difference"] = np.asarray(max(
            float(baseline_holder.get("maximum_relative_difference", 0.0)),
            metadata["maximum_baseline_relative_difference"]))
        update("generate", "running", completed_training_triples=completed,
               committed_training_triples=completed, rejected_candidates=rejected,
               next_candidate_index=candidate_offset)
        if max_new_shards is not None and new_shards >= max_new_shards and completed < target:
            update("generate", "partial_complete")
            return None
    return shards, completed, rejected, candidate_offset


def generate(args: argparse.Namespace) -> dict[str, Any] | None:
    output = args.output_dir.resolve()
    config = load_config(args.config.resolve())
    config.pop("extends", None)  # config.input.json is fully resolved.
    # Resolve external SU2 assets into this run's immutable configuration.
    for option, key in ((args.su2_template, "template"),
                        (args.su2_mesh, "mesh"),
                        (args.su2_bin_dir, "binary_dir")):
        if option is not None:
            config["su2"][key] = str(option.resolve())
    if args.minimum_free_disk_gib is not None:
        config["large_generation"]["minimum_free_disk_gib"] = args.minimum_free_disk_gib
    if args.training_triples is not None:
        config["data"]["local_pair_triples"]["train"] = args.training_triples
    settings = config["large_generation"]
    if args.shard_triples is not None:
        settings["shard_triples"] = args.shard_triples
    target = int(config["data"]["local_pair_triples"]["train"])
    chunk_size = int(settings["shard_triples"])
    neighbor_config = config.get("training_neighbors_without_base", {})
    if (neighbor_config.get("enabled") is not True or neighbor_config.get("count") != 3
                          or not math.isclose(float(neighbor_config["time"]), .0025,
                                              rel_tol=0, abs_tol=1e-15)):
        raise ValueError("Neighbor-only training requires M=3 and t=0.0025")
    if target <= 0:
        raise ValueError("Training triple count must be positive")
    if chunk_size <= 0 or chunk_size > target:
        raise ValueError("shard_triples must be in [1, training_triples]")
    if settings["training_enabled"] or settings["optimization_enabled"]:
        raise ValueError("This program is generation-only")
    config_path = output / "config.input.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("Existing resolved config differs; use a new directory")
    write_json(config_path, config)
    status_path = output / "pipeline_status.json"
    previous = read_json(status_path) if status_path.exists() else {}
    started = float(previous.get("started_unix_seconds", time.time()))
    status = {"process_id": os.getpid(), "started_unix_seconds": started,
              "resumed_unix_seconds": time.time(), "target_training_triples": target,
              "training_enabled": False, "optimization_enabled": False,
              "log": str(output / "generation.log")}

    def update(stage: str, state: str, **details: Any) -> None:
        for key in ("error", "field", "field_index", "field_count"):
            status.pop(key, None)
        status.update(stage=stage, state=state, updated_unix_seconds=time.time(), **details)
        write_json(status_path, status)

    update("preflight", "running", completed_training_triples=0, committed_training_triples=0)
    try:
        require_free_disk(output, float(settings["minimum_free_disk_gib"]))
        runner = SU2EndpointRunner(config, ROOT)
        basis = _shape_basis(config)
        source_hashes = {label: _sha256(path) for label, path in (
            ("mesh", runner.mesh_path), ("template", runner.template_path),
            ("SU2_CFD", runner.su2_cfd), ("SU2_DEF", runner.su2_def)
        )}
        lower, bound = map(float, config["shape"]["primary_training_and_optimization_bounds_chords"])
        if lower != -bound or bound <= 0:
            raise ValueError("Expected symmetric physical bounds")
        transport = config["local_pair_triple_transport"]
        t = float(neighbor_config["time"])
        rho, beta = math.exp(-t), math.sqrt(-math.expm1(-2*t))
        if not 1 <= int(transport["parallel_endpoint_workers"]) <= 3:
            raise ValueError("Endpoint workers must be in [1, 3]")
        seed = int(transport["scramble_seed"]) + int(transport["split_seed_offsets"]["train"])
        pool_size = int(settings["candidate_pool_size"])
        if pool_size < target:
            raise ValueError("Candidate pool is smaller than the target")
        baseline_holder: dict[str, np.ndarray] = {}
        reuse_source = getattr(args, "reuse_training_from", None)
        if reuse_source is not None:
            authenticate_training_source(reuse_source, output, config, source_hashes)
        update("heldout", "running")
        heldout = prepare_heldout(
            config, output, runner=runner, basis=basis, bound=bound,
            config_path=config_path, source_hashes=source_hashes,
            baseline_holder=baseline_holder,
        )
        if reuse_source is not None:
            manifest = reuse_training(reuse_source, output, config, heldout, source_hashes)
            update("generation", "complete", reused_training=True)
            return manifest
        # Freeze the complete candidate sequence independently of the number
        # of accepted rows. Quality rejection must never silently extend it.
        update("sample_plan", "running")
        samples = _three_neighbor_samples(
            count=pool_size, dimension=runner.dimension, bound=bound, rho=rho, beta=beta,
            seed=seed, secondary_seed=seed + int(transport["secondary_direction_seed_offset"]),
            third_seed=int(neighbor_config["third_direction_seed"]),
        )
        fno_count = int(neighbor_config["fno_points"])
        fno_cap = int(neighbor_config["fno_candidate_pool"])
        if fno_count < 1 or fno_cap < fno_count:
            raise ValueError("Independent FNO candidate pool must cover its positive target count")
        fno_samples = independent_fno_samples(count=fno_cap, dimension=runner.dimension,
                                             bound=bound, seed=int(neighbor_config["fno_seed"]))
        check_heldout_overlap(samples, output, fno_samples)
        protocol = {
            "config_sha256": _sha256(config_path), "candidate_plan_sha256": plan_digest(samples),
            "planned_training_triples": target, "planned_endpoint_labels": 3*target,
            "candidate_pool": pool_size, "shard_triples": chunk_size,
            "dimension": runner.dimension, "bounds": [lower, bound], "time": t,
            "rho": rho, "beta": beta, "seed": seed,
            "secondary_seed": seed + int(transport["secondary_direction_seed_offset"]),
            "fresh_training_solves": True, "heldout": heldout,
            "training_enabled": False, "optimization_enabled": False,
            "source_hashes": source_hashes,
            "sobol_balance_note": settings["sobol_balance_note"],
        }
        protocol.update(schema_version=2, training_layout=TRAINING_LAYOUT,
                        endpoint_roles=list(TRAINING_ENDPOINT_ROLES),
                        base_forward_solves=0,
                        third_seed=int(neighbor_config["third_direction_seed"]),
                        fno_seed=int(neighbor_config["fno_seed"]),
                        planned_fno_points=fno_count, planned_fno_candidate_pool=fno_cap,
                        planned_total_training_endpoint_labels=3*target + fno_count,
                        fno_candidate_plan_sha256=plan_digest({"amplitude": fno_samples}))
        protocol_path = output / "protocol.json"
        if protocol_path.exists() and read_json(protocol_path) != protocol:
            raise ValueError("Frozen plan, solver, mesh, or held-out data changed")
        write_json(protocol_path, protocol)
        protocol_hash = _sha256(protocol_path)
        result = _generate_shards(
            output=output, config=config, samples=samples, protocol=protocol,
            protocol_hash=protocol_hash, runner=runner, basis=basis,
            baseline_holder=baseline_holder, max_new_shards=args.max_new_shards, update=update,
        )
        if result is None:
            return None
        shards, completed, rejected, candidate_offset = result
        del samples
        require_free_disk(output, float(settings["minimum_free_disk_gib"]))
        path = assemble_shards(output, shards, update)
        fno_summary = generate_independent_fno(
            samples=fno_samples, target=fno_count, runner=runner, output=output,
            protocol_hash=protocol_hash, seed=int(neighbor_config["fno_seed"]),
            bound=bound, update=update)
        train_summary = {
            "triples": completed, "successful_endpoint_labels": 3*completed,
            "secants": 3*completed,
            "file": path.name, "sha256": _sha256(path),
            "attempted_candidates": candidate_offset, "rejected_candidates": rejected,
            "minimum_amplitude": min(item["minimum_amplitude"] for item in shards),
            "maximum_amplitude": max(item["maximum_amplitude"] for item in shards),
            "maximum_residual_log10": max(item["maximum_residual_log10"] for item in shards),
            "minimum_canonical_thickness": min(item["minimum_canonical_thickness"] for item in shards),
            "per_parameter_edge_rms_chords": {
                key: math.sqrt(sum(item["triples"] * item["edge_mean_squared_amplitude_difference"][key]
                                   for item in shards) / completed)
                for key in shards[0]["edge_mean_squared_amplitude_difference"]},
            "mean_endpoint_wall_seconds": sum(item["triples"] * item["mean_endpoint_wall_seconds"]
                                               for item in shards) / completed,
            "independent_secant_directions": 2*completed,
            "independent_ou_innovations": 3*completed,
        }
        manifest = {
            "name": config["name"], "schema_version": 2,
            "definition": "three OU neighbors; latent base metadata only; independent FNO points",
            "shape_dimension": runner.dimension, "uniform_bounds_chords": [lower, bound],
            "time": t, "rho": rho, "beta": beta,
            "edge_count_per_triple": 3, "independent_direction_count_per_triple": 2,
            "splits": {"train": train_summary, **heldout, "fno_train": fno_summary}, "shards": shards,
            "training_triples": completed, "training_successful_endpoint_labels": 3*completed + fno_count,
            "candidate_pool": pool_size,
            "unattempted_training_candidates": pool_size - candidate_offset,
            "all_training_shapes_within_requested_box": True,
            "training_validation_exact_overlap": False,
            "training_test_exact_overlap": False,
            "quality_filtered": rejected > 0,
            "accepted_centers_preserve_complete_sobol_prefix": False,
            "sobol_balance_note": settings["sobol_balance_note"],
            "protocol_sha256": protocol_hash,
            "maximum_baseline_relative_difference_across_shards": float(
                baseline_holder.get("maximum_relative_difference", 0.0)),
            "generation_wall_seconds_including_downtime": time.time() - started,
            "training_enabled": False, "optimization_enabled": False,
        }
        manifest.update(training_layout=TRAINING_LAYOUT, base_forward_solves=0,
                        endpoint_roles=list(TRAINING_ENDPOINT_ROLES),
                        fno_points=fno_count, fno_candidate_pool=fno_cap,
                        independent_ou_innovations_per_group=3,
                        pair_effective_ou_time=2*t,
                        accepted_base_candidates_preserve_complete_sobol_prefix=rejected == 0)
        write_json(output / "manifest.json", manifest)
        update("generation", "complete", completed_training_triples=completed,
               committed_training_triples=completed, manifest=str(output / "manifest.json"),
               completed_unix_seconds=time.time())
        print(json.dumps({"state": "complete", "train": train_summary,
                          "heldout": heldout}, indent=2), flush=True)
        return manifest
    except Exception as error:
        update(status["stage"], "failed", error=f"{type(error).__name__}: {error}")
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("configs") / "naca_normalized_test.json")
    parser.add_argument("--output-dir", type=Path, default=RUN_ROOT)
    parser.add_argument("--reuse-training-from", type=Path, help="Authenticate and copy existing training labels into this new cohort")
    parser.add_argument("--su2-template", type=Path, help="Path to the official SU2 NACA configuration")
    parser.add_argument("--su2-mesh", type=Path, help="Path to the official NACA mesh")
    parser.add_argument("--su2-bin-dir", type=Path, help="Directory containing SU2_CFD and SU2_DEF")
    parser.add_argument("--minimum-free-disk-gib", type=float,
                        help="Override the configured free-disk safety floor")
    parser.add_argument("--training-triples", type=int,
                        help="Override the accepted neighbor-group count; use a separate output directory")
    parser.add_argument("--shard-triples", type=int)
    parser.add_argument("--max-new-shards", type=int, help="Stop cleanly after this many newly committed shards (restart test)")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    import msvcrt
    with (args.output_dir / "generation.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            # Append across restarts so monitoring never loses old progress.
            with (args.output_dir / "generation.log").open("a", encoding="utf-8", buffering=1) as log:
                with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                    print(f"\nStarted {time.strftime('%Y-%m-%d %H:%M:%S')}; PID={os.getpid()}", flush=True)
                    generate(args)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == "__main__":
    main()
