"""Generate NACA neighbor-only training, independent FNO and held-out data.

One global Sobol sequence is sliced into shards; engines are never reseeded
per shard. Completed shards are immutable and hashed. Only the incomplete
shard replays its existing endpoint cache on restart. Quality rejection is
recorded explicitly and is not claimed to preserve exact Sobol net balance.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import hashlib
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
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from .data_utility import (
    EDGES, SUFFIXES, SU2EndpointRunner, _empty_records, _generate_split,
    _local_pair_samples, _three_neighbor_samples,
    _sha256, _shape_basis, load_config,
)

ROOT = Path(__file__).resolve().parents[2]
SINGLE_FIELDS = {
    "baseline_geometry", "rho", "beta", "half_step", "uniform_bound_chords",
    "sampling_kind", "rejection_count",
    "training_layout", "endpoint_roles", "training_time",
}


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


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def replace_with_retry(source: Path, destination: Path) -> None:
    """Allow brief Windows reader/antivirus locks without losing atomic writes."""
    for attempt in range(10):
        try:
            source.replace(destination)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.05 * (attempt + 1))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    replace_with_retry(partial, path)


def require_free_disk(directory: Path, minimum_gib: float) -> None:
    available = shutil.disk_usage(directory).free / 2**30
    if available < minimum_gib:
        raise RuntimeError(f"Only {available:.1f} GiB free; safety floor is {minimum_gib:.1f} GiB")


def plan_digest(samples: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(samples.items()):
        digest.update(f"{key}:{value.shape}:{value.dtype}".encode())
        digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return digest.hexdigest()


def summarize_shard(arrays: dict[str, np.ndarray], *, count: int, bound: float,
                    residual_limit: float) -> dict[str, Any]:
    """Refuse to commit NaNs, partial arrays, or invalid solver results."""
    for key, value in arrays.items():
        if key not in SINGLE_FIELDS and value.shape[0] != count:
            raise ValueError(f"Wrong row count in {key}: {value.shape}")
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError(f"Nonfinite data in {key}")
    indices = arrays["candidate_indices"]
    if not np.all(np.diff(indices) > 0):
        raise ValueError("Candidate indices must be strictly increasing")
    amplitude_min = min(float(arrays[f"amplitude_{suffix}"].min()) for suffix in SUFFIXES)
    amplitude_max = max(float(arrays[f"amplitude_{suffix}"].max()) for suffix in SUFFIXES)
    if amplitude_min < -bound or amplitude_max > bound:
        raise ValueError("A triple left the requested physical box")
    maximum_residual = max(float(arrays[f"residual_{suffix}"].max()) for suffix in SUFFIXES)
    if maximum_residual > residual_limit:
        raise ValueError("A committed endpoint did not meet the fixed residual limit")
    minimum_thickness = min(float((arrays[f"geometry_{suffix}"][:, 0]
                                   - arrays[f"geometry_{suffix}"][:, 1]).min())
                            for suffix in SUFFIXES)
    if minimum_thickness <= 0:
        raise ValueError("A committed airfoil self-intersects")
    return {
        "triples": count,
        "successful_endpoint_labels": 3 * count,
        "first_accepted_candidate": int(indices[0]),
        "last_accepted_candidate": int(indices[-1]),
        "rejected_candidates": int(arrays["rejection_count"]),
        "minimum_amplitude": amplitude_min, "maximum_amplitude": amplitude_max,
        "maximum_residual_log10": maximum_residual,
        "minimum_canonical_thickness": minimum_thickness,
        "mean_endpoint_wall_seconds": float(np.mean([
            arrays[f"wall_seconds_{suffix}"].mean() for suffix in SUFFIXES])),
        "edge_mean_squared_amplitude_difference": {
            f"{left}_{right}": float(np.mean(
                (arrays[f"amplitude_{right}"] - arrays[f"amplitude_{left}"]) ** 2
            )) for left, right in EDGES
        },
    }


def centered_samples(*, count: int, dimension: int, bound: float,
                     beta: float, seed: int) -> dict[str, np.ndarray]:
    """Plan symmetric physical endpoints for a centered JVP test."""
    exponent = math.ceil(math.log2(max(count, 1)))
    unit = qmc.Sobol(d=2 * dimension, scramble=True, seed=seed).random_base2(exponent)[:count]
    epsilon = np.finfo(np.float64).eps
    unit = np.clip(unit, epsilon, 1.0 - epsilon)
    latent_center = ndtri(unit[:, :dimension])
    innovation = ndtri(unit[:, dimension:])
    amplitude_center = bound * (2.0 * ndtr(latent_center) - 1.0)
    pdf_center = np.exp(-0.5 * latent_center**2) / math.sqrt(2.0 * math.pi)
    amplitude_direction = 2.0 * bound * pdf_center * innovation
    amplitude_minus = amplitude_center - 0.5 * beta * amplitude_direction
    amplitude_plus = amplitude_center + 0.5 * beta * amplitude_direction
    inside_bounds = np.all(
        (amplitude_minus >= -bound) & (amplitude_minus <= bound)
        & (amplitude_plus >= -bound) & (amplitude_plus <= bound), axis=1,
    )
    return {
        "latent_center": latent_center, "innovation": innovation,
        "amplitude_center": amplitude_center, "amplitude_direction": amplitude_direction,
        "amplitude_minus": amplitude_minus, "amplitude_plus": amplitude_plus,
        "inside_bounds": inside_bounds,
    }


def generate_centered_test(*, samples: dict[str, np.ndarray], target_count: int,
                           runner: SU2EndpointRunner, basis: np.ndarray, bound: float,
                           rho: float, beta: float, output: Path,
                           baseline_holder: dict[str, np.ndarray],
                           baseline_consistency_rtol: float,
                           endpoint_workers: int) -> dict[str, np.ndarray]:
    """Solve the centered test in candidate order, retaining all quality evidence."""
    records = _empty_records()
    accepted_indices: list[int] = []
    baseline_estimates: list[np.ndarray] = []
    rejection_count = 0
    rejectable_messages = (
        "Self-intersecting canonical airfoil", "Invalid mesh cell area",
        "Mesh deformation did not converge", "Flow residual",
    )
    for candidate_index in range(samples["latent_center"].shape[0]):
        if len(accepted_indices) == target_count:
            break
        triple_dir = output / "raw" / "test" / f"triple_{candidate_index:05d}"
        amplitudes = {
            suffix: samples[f"amplitude_{suffix}"][candidate_index]
            for suffix in SUFFIXES
        }
        rejection_path = triple_dir / "rejection.json"
        if not bool(samples["inside_bounds"][candidate_index]):
            rejection_count += 1
            write_json(rejection_path, {
                "candidate_index": candidate_index,
                "reason": "Centered endpoint outside physical parameter bounds",
                **{f"amplitude_{suffix}": amplitudes[suffix].tolist()
                   for suffix in SUFFIXES},
            })
            print(f"[test] rejected candidate {candidate_index}: outside parameter bounds",
                  flush=True)
            continue
        try:
            if rejection_path.exists():
                previous = read_json(rejection_path)
                if all(np.array_equal(np.asarray(previous.get(f"amplitude_{suffix}", [])),
                                      amplitudes[suffix]) for suffix in SUFFIXES):
                    raise RuntimeError(str(previous["reason"]))
            with ThreadPoolExecutor(max_workers=endpoint_workers) as executor:
                futures = {
                    suffix: executor.submit(runner.run, amplitudes[suffix], triple_dir / suffix)
                    for suffix in SUFFIXES
                }
                results = {suffix: futures[suffix].result() for suffix in SUFFIXES}
        except RuntimeError as error:
            if not any(message in str(error) for message in rejectable_messages):
                raise
            rejection_count += 1
            write_json(rejection_path, {
                "candidate_index": candidate_index, "reason": str(error),
                **{f"amplitude_{suffix}": amplitudes[suffix].tolist()
                   for suffix in SUFFIXES},
            })
            print(f"[test] rejected candidate {candidate_index}: {error}", flush=True)
            continue
        accepted_indices.append(candidate_index)
        for suffix in SUFFIXES:
            result = results[suffix]
            baseline_estimates.append(
                result.geometry - np.einsum("d,dcn->cn", amplitudes[suffix], basis)
            )
            for field, value in (
                ("geometry", result.geometry), ("pressure", result.pressure),
                ("lift", result.lift), ("drag", result.drag),
                ("moment", result.moment_z), ("maximum_thickness", result.maximum_thickness),
                ("residual", result.residual_log10), ("iterations", result.iterations),
                ("wall_seconds", result.wall_seconds),
            ):
                records[f"{field}_{suffix}"].append(value)
        print(f"[test] triple {len(accepted_indices)}/{target_count} "
              f"(candidate {candidate_index})", flush=True)
    if len(accepted_indices) != target_count:
        raise RuntimeError(f"Only accepted {len(accepted_indices)}/{target_count} "
                           "centered test triples; increase candidate pool")
    arrays = {key: np.asarray(value) for key, value in records.items()}
    selected = np.asarray(accepted_indices, dtype=np.int64)
    arrays.update({key: value[selected] for key, value in samples.items()
                   if key != "inside_bounds"})
    estimated_baseline = np.mean(np.stack(baseline_estimates), axis=0)
    if "value" in baseline_holder:
        relative = np.linalg.norm(estimated_baseline - baseline_holder["value"]) / max(
            np.linalg.norm(baseline_holder["value"]), np.finfo(float).tiny
        )
        if relative > baseline_consistency_rtol:
            raise RuntimeError("Inconsistent fitted baseline geometry for centered test")
        baseline_holder["maximum_relative_difference"] = np.asarray(max(
            float(baseline_holder.get("maximum_relative_difference", 0.0)), relative
        ))
    else:
        baseline_holder["value"] = estimated_baseline
    arrays.update({
        "analytic_direction_center": np.einsum(
            "id,dcp->icp", arrays["amplitude_direction"], basis
        ),
        "direction_center": (arrays["geometry_plus"] - arrays["geometry_minus"]) / beta,
        "pressure_derivative_center": (arrays["pressure_plus"] - arrays["pressure_minus"]) / beta,
        "lift_derivative_center": (arrays["lift_plus"] - arrays["lift_minus"]) / beta,
        "drag_derivative_center": (arrays["drag_plus"] - arrays["drag_minus"]) / beta,
        "baseline_geometry": baseline_holder["value"],
        "rho": np.asarray(rho), "beta": np.asarray(beta),
        "half_step": np.asarray(0.5 * beta),
        "uniform_bound_chords": np.asarray(bound),
        "sampling_kind": np.asarray("uniform_center_symmetric_probit_tangent"),
        "candidate_indices": selected, "rejection_count": np.asarray(rejection_count),
    })
    np.savez_compressed(output / "test.npz", **arrays)
    return arrays


def prepare_heldout(config: dict[str, Any], output: Path, *, runner: SU2EndpointRunner,
                    basis: np.ndarray, bound: float, config_path: Path,
                    source_hashes: dict[str, str],
                    baseline_holder: dict[str, np.ndarray]) -> dict[str, Any]:
    """Generate both held-out splits from independent, pinned candidate plans."""
    local = config["local_pair_triple_transport"]
    centered = config["centered_triple_transport"]
    validation_count = int(config["data"]["local_pair_triples"]["validation"])
    test_count = int(config["data"]["centered_triples"]["test"])
    if validation_count <= 0 or test_count <= 0:
        raise ValueError("Held-out triple counts must be positive")
    validation_seed = int(local["validation_scramble_seed"]) + int(
        local["split_seed_offsets"]["validation"]
    )
    test_seed = int(centered["scramble_seed"]) + int(
        centered["split_seed_offsets"]["test"]
    )
    center_time = float(centered["time"])
    center_rho = float(centered["rho"])
    center_beta = float(centered["beta"])
    if not math.isclose(center_rho, math.exp(-center_time), rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Centered rho != exp(-t)")
    if not math.isclose(center_beta, math.sqrt(-math.expm1(-2 * center_time)),
                        rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Centered beta != sqrt(1-exp(-2t))")
    validation_samples = _local_pair_samples(
        count=2 * validation_count, dimension=runner.dimension, bound=bound,
        rho=float(local["rho"]), beta=float(local["beta"]),
        seed=validation_seed,
        secondary_seed=validation_seed + int(local["secondary_direction_seed_offset"]),
    )
    test_samples = centered_samples(
        count=2 * test_count, dimension=runner.dimension, bound=bound,
        beta=center_beta, seed=test_seed,
    )
    plan = {
        "config_sha256": _sha256(config_path), "source_hashes": source_hashes,
        "validation": {"triples": validation_count, "candidate_pool": 2 * validation_count,
                       "seed": validation_seed, "candidate_plan_sha256": plan_digest(validation_samples),
                       "time": float(local["time"]), "kind": "independent_local_ou"},
        "test": {"triples": test_count, "candidate_pool": 2 * test_count,
                 "seed": test_seed, "candidate_plan_sha256": plan_digest(test_samples),
                 "time": center_time, "kind": "symmetric_centered_probit_tangent"},
    }
    plan_path = output / "heldout_plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError("Held-out plan, solver, mesh, or configuration changed")
    write_json(plan_path, plan)
    plan_hash = _sha256(plan_path)
    records: dict[str, Any] = {}
    for split, count in (("validation", validation_count), ("test", test_count)):
        path = output / f"{split}.npz"
        metadata_path = output / f"{split}.metadata.json"
        if metadata_path.exists():
            metadata = read_json(metadata_path)
            if (metadata["heldout_plan_sha256"] != plan_hash
                    or metadata["triples"] != count
                    or not path.is_file() or _sha256(path) != metadata["sha256"]):
                raise ValueError(f"Completed held-out split changed: {split}")
            with np.load(path, allow_pickle=False) as data:
                baseline_holder.setdefault("value", data["baseline_geometry"])
            records[split] = metadata
            continue
        # A prior interrupted write may have left an incomplete NPZ. Endpoint
        # caches and rejection records are replayed against the frozen plan.
        if split == "validation":
            arrays = _generate_split(
                split=split, target_count=count, samples=validation_samples,
                runner=runner, basis=basis, bound=bound,
                rho=float(local["rho"]), beta=float(local["beta"]),
                output_dir=output, baseline_holder=baseline_holder,
                baseline_consistency_rtol=float(local["baseline_consistency_relative_tolerance"]),
                endpoint_workers=int(local["parallel_endpoint_workers"]),
            )
        else:
            arrays = generate_centered_test(
                samples=test_samples, target_count=count, runner=runner,
                basis=basis, bound=bound, rho=center_rho, beta=center_beta,
                output=output, baseline_holder=baseline_holder,
                baseline_consistency_rtol=float(local["baseline_consistency_relative_tolerance"]),
                endpoint_workers=int(centered["parallel_endpoint_workers"]),
            )
        metadata = {
            **summarize_shard(arrays, count=count, bound=bound,
                              residual_limit=runner.residual_limit),
            "file": path.name, "sha256": _sha256(path),
            "heldout_plan_sha256": plan_hash,
            "role": "held_out_not_training",
            "sampling_kind": plan[split]["kind"], "seed": plan[split]["seed"],
        }
        write_json(metadata_path, metadata)
        records[split] = metadata
    with np.load(output / "validation.npz", allow_pickle=False) as validation, \
            np.load(output / "test.npz", allow_pickle=False) as test:
        validation_points = np.concatenate([
            validation[f"amplitude_{suffix}"] for suffix in SUFFIXES
        ])
        test_points = np.concatenate([test[f"amplitude_{suffix}"] for suffix in SUFFIXES])
    validation_keys = {row.tobytes() for row in validation_points}
    if any(point.tobytes() in validation_keys for point in test_points):
        raise ValueError("Validation and centered test contain an identical design")
    return records


def assemble_shards(output: Path, shards: list[dict[str, Any]],
                    update: Callable[..., None]) -> Path:
    """Assemble one array at a time via memmap, then stream NPY entries to ZIP."""
    arrays_dir = output / "assembled_arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)
    total = sum(item["triples"] for item in shards)
    with np.load(output / shards[0]["file"], allow_pickle=False) as first:
        keys = list(first.files)
        descriptions = {key: (first[key].shape, first[key].dtype) for key in keys}
        singles = {key: first[key] for key in SINGLE_FIELDS if key in first}
    singles["rejection_count"] = np.asarray(sum(item["rejected_candidates"] for item in shards), dtype=np.int64)
    for field_index, key in enumerate(keys):
        update("assemble", "running", field=key, field_index=field_index,
               field_count=len(keys), completed_training_triples=total)
        target = arrays_dir / f"{key}.npy"
        old_shape, dtype = descriptions[key]
        shape = old_shape if key in SINGLE_FIELDS else (total, *old_shape[1:])
        if target.exists():
            existing = np.load(target, mmap_mode="r", allow_pickle=False)
            if existing.shape != shape or existing.dtype != dtype:
                raise ValueError(f"Existing assembled array differs: {target}")
            del existing
            continue
        partial = target.with_suffix(".npy.partial")
        if key in SINGLE_FIELDS:
            with partial.open("wb") as stream:
                np.save(stream, singles[key], allow_pickle=False)
        else:
            merged = np.lib.format.open_memmap(partial, mode="w+", dtype=dtype, shape=shape)
            offset = 0
            for item in shards:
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


def check_heldout_overlap(samples: dict[str, np.ndarray], output: Path) -> None:
    """Exact geometry-parameter checks only at generation, never during search."""
    for split in ("validation", "test"):
        with np.load(output / f"{split}.npz", allow_pickle=False) as held:
            references = np.concatenate([held[f"amplitude_{suffix}"] for suffix in SUFFIXES])
        for suffix in SUFFIXES:
            candidates = samples[f"amplitude_{suffix}"]
            possible = np.flatnonzero(np.isin(candidates[:, 0], references[:, 0]))
            for index in possible:
                if np.any(np.all(candidates[index] == references, axis=1)):
                    raise ValueError(f"Training candidate {index}/{suffix} overlaps {split}")


def independent_fno_samples(*, count: int, dimension: int, bound: float,
                            seed: int) -> np.ndarray:
    """Freeze one independent, scrambled Sobol point pool in the physical box."""
    exponent = math.ceil(math.log2(max(count, 1)))
    uniform = qmc.Sobol(d=dimension, scramble=True, seed=seed).random_base2(exponent)[:count]
    epsilon = np.finfo(np.float64).eps
    return bound * (2.0 * np.clip(uniform, epsilon, 1.0 - epsilon) - 1.0)


def generate_independent_fno(*, samples: np.ndarray, target: int, runner: SU2EndpointRunner,
                             output: Path, protocol_hash: str, seed: int, bound: float,
                             update: Callable[..., None]) -> dict[str, Any]:
    """Quality-filter fixed point candidates, reusing immutable endpoint caches."""
    path = output / "fno_train.npz"
    metadata_path = output / "fno_train.metadata.json"
    if metadata_path.exists():
        metadata = read_json(metadata_path)
        if (metadata["protocol_sha256"] != protocol_hash or metadata["points"] != target
                or not path.is_file() or metadata["sha256"] != _sha256(path)):
            raise ValueError("Completed independent FNO archive failed resume validation")
        return metadata
    records = {name: [] for name in ("geometry", "pressure", "amplitude", "lift", "drag",
                                     "residual_log10", "candidate_indices")}
    rejectable = ("Self-intersecting canonical airfoil", "Invalid mesh cell area",
                  "Mesh deformation did not converge", "Flow residual")
    rejected = 0
    for index, amplitude in enumerate(samples):
        if len(records["candidate_indices"]) == target:
            break
        directory = output / "raw" / "fno_train" / f"point_{index:05d}"
        rejection_path = directory / "rejection.json"
        try:
            if rejection_path.exists():
                previous = read_json(rejection_path)
                if np.array_equal(np.asarray(previous.get("amplitude", [])), amplitude):
                    raise RuntimeError(previous["reason"])
            result = runner.run(amplitude, directory)
        except RuntimeError as error:
            if not any(reason in str(error) for reason in rejectable):
                raise
            rejected += 1
            write_json(rejection_path, {"candidate_index": index,
                                       "amplitude": amplitude.tolist(), "reason": str(error)})
            continue
        if (result.geometry.shape != (3, 256) or result.pressure.shape != (2, 256)
                or not np.isfinite(result.geometry).all() or not np.isfinite(result.pressure).all()
                or not np.isfinite([result.lift, result.drag, result.residual_log10]).all()
                or result.residual_log10 > runner.residual_limit
                or np.min(result.geometry[0] - result.geometry[1]) <= 0):
            raise ValueError("Independent FNO endpoint failed finite/shape/flow quality checks")
        for key, value in (("geometry", result.geometry), ("pressure", result.pressure),
                           ("amplitude", amplitude), ("lift", result.lift), ("drag", result.drag),
                           ("residual_log10", result.residual_log10), ("candidate_indices", index)):
            records[key].append(value)
        accepted = len(records["candidate_indices"])
        if accepted % 32 == 0 or accepted == target:
            update("fno_generate", "running", completed_fno_points=accepted,
                   rejected_fno_candidates=rejected, last_fno_candidate=index)
    accepted = len(records["candidate_indices"])
    if accepted != target:
        raise RuntimeError(f"Independent FNO fixed candidate pool exhausted: accepted {accepted}/{target}")
    arrays = {key: np.asarray(value) for key, value in records.items()}
    arrays.update(sampling_kind=np.asarray("independent_scrambled_sobol"),
                  endpoint_role=np.asarray("independent_fno"), uniform_bound_chords=np.asarray(bound),
                  seed=np.asarray(seed, dtype=np.int64), rejection_count=np.asarray(rejected, dtype=np.int64))
    temporary = path.with_suffix(".npz.partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    replace_with_retry(temporary, path)
    metadata = {"file": path.name, "sha256": _sha256(path), "protocol_sha256": protocol_hash,
                "points": target, "successful_endpoint_labels": target,
                "attempted_candidates": int(arrays["candidate_indices"][-1]) + 1,
                "rejected_candidates": rejected, "candidate_pool": len(samples), "seed": seed,
                "sampling_kind": "independent_scrambled_sobol",
                "maximum_residual_log10": float(arrays["residual_log10"].max())}
    write_json(metadata_path, metadata)
    return metadata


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
        t, rho, beta = map(float, (transport["time"], transport["rho"], transport["beta"]))
        if not math.isclose(rho, math.exp(-t), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("rho != exp(-t)")
        if not math.isclose(beta, math.sqrt(-math.expm1(-2*t)), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("beta != sqrt(1-exp(-2*t))")
        t = float(neighbor_config["time"])
        rho, beta = math.exp(-t), math.sqrt(-math.expm1(-2*t))
        workers = int(transport["parallel_endpoint_workers"])
        if not 1 <= workers <= 3:
            raise ValueError("Endpoint workers must be in [1, 3]")
        seed = int(transport["scramble_seed"]) + int(transport["split_seed_offsets"]["train"])
        pool_size = int(settings["candidate_pool_size"])
        if pool_size < target:
            raise ValueError("Candidate pool is smaller than the target")
        baseline_holder: dict[str, np.ndarray] = {}
        update("heldout", "running")
        heldout = prepare_heldout(
            config, output, runner=runner, basis=basis, bound=bound,
            config_path=config_path, source_hashes=source_hashes,
            baseline_holder=baseline_holder,
        )
        # Freeze the complete candidate sequence independently of the number
        # of accepted rows. Quality rejection must never silently extend it.
        update("sample_plan", "running")
        samples = _three_neighbor_samples(
            count=pool_size, dimension=runner.dimension, bound=bound, rho=rho, beta=beta,
            seed=seed, secondary_seed=seed + int(transport["secondary_direction_seed_offset"]),
            third_seed=int(neighbor_config["third_direction_seed"]),
        )
        check_heldout_overlap(samples, output)
        fno_samples = None
        fno_count = int(neighbor_config["fno_points"])
        fno_cap = int(neighbor_config["fno_candidate_pool"])
        if fno_count < 1 or fno_cap < fno_count:
            raise ValueError("Independent FNO candidate pool must cover its positive target count")
        fno_samples = independent_fno_samples(count=fno_cap, dimension=runner.dimension,
                                             bound=bound, seed=int(neighbor_config["fno_seed"]))
        # Check every planned FNO point against held-outs and DIOL training
        # candidates before any training solve; no accidental label sharing.
        forbidden = {row.tobytes() for suffix in SUFFIXES
                     for row in samples[f"amplitude_{suffix}"]}
        for split in ("validation", "test"):
            with np.load(output / f"{split}.npz", allow_pickle=False) as held:
                forbidden.update(row.tobytes() for suffix in SUFFIXES
                                 for row in held[f"amplitude_{suffix}"])
        if any(row.tobytes() in forbidden for row in fno_samples):
            raise ValueError("Independent FNO candidate overlaps DIOL or held-out data")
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
        protocol.update(schema_version=2, training_layout="three_neighbors_without_base",
                        endpoint_roles=["neighbor_1", "neighbor_2", "neighbor_3"],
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

                # Each shard may consume however many of the *remaining fixed*
                # candidates it needs. An arbitrary per-shard 2x cap would
                # incorrectly fail even when later planned candidates exist.
                stop = pool_size
                arrays = _generate_split(
                    split="train", target_count=count,
                    samples={key: value[candidate_offset:stop] for key, value in samples.items()},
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
            if args.max_new_shards is not None and new_shards >= args.max_new_shards and completed < target:
                update("generate", "partial_complete")
                return None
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
        manifest.update(training_layout="three_neighbors_without_base", base_forward_solves=0,
                        endpoint_roles=["neighbor_1", "neighbor_2", "neighbor_3"],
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
    parser.add_argument("--config", type=Path, default=ROOT / "data" / "NACA" / "config.input.json")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "data" / "NACA" / "data" / "m3_t2p5e-3")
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
