"""Select and serially train NRD FNO ensembles, following the NACA entry point.

Use --scale 1 --arm diol --seed 20260920 for one model, or --all for all
four scales, both arms, and five seeds. Numerical training and checkpoints
live in train_utility.py; this entry point reads only materialized subsets.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import json
import math
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "script.NRD"

from .data_utility import (
    DEFAULT_DATA, atomic_write_json, authenticate_subsets, baseline_training_root, dataset_arms,
    normalize_scale, normalize_scales, read_json, resolve_data_dir, scale_label, subset_path,
    training_construction,
)
from .train_utility import (
    all_edges, default_training_root, run_job,
    validate_training_config, validate_training_dataset,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("configs") / "training_nrd_subsets.json"


def training_roots(data_dir, output_root=None):
    if output_root is not None:
        return {arm: Path(output_root) for arm in ("diol", "output")}
    return {"diol": default_training_root(data_dir), "output": baseline_training_root(data_dir)}


DEFAULT_OUTPUT = default_training_root(DEFAULT_DATA)


def _check_existing_algorithms(output_root, jobs, config):
    """Reject mixed algorithms before overwriting even the aggregate status."""
    def identity(training):
        loss = training["loss"]
        return (loss.get("linearization_point"), loss.get("algorithm_version"), loss.get("derivative"))

    expected = identity(config)
    for scale, arm, seed in jobs:
        if arm == "output":  # The baseline never uses a linearization point.
            continue
        path = Path(output_root) / f"x{scale_label(scale)}" / arm / f"seed{seed}" / "protocol.json"
        if path.exists() and identity(read_json(path)["protocol"]["training_config"]) != expected:
            raise ValueError(f"Existing training algorithm differs: {path}; use another output directory")


def configure_sampling(config, *, M=None, t=None):
    """Override OU sampling while preserving configured label and batch budgets.

    With no overrides (or unchanged M/t), the validated configuration is left
    exactly as before so existing completed M=3 models remain reusable.
    """
    config = validate_training_config(config)
    if M is None and t is None:
        return config
    contract = config["training_dataset_contract"]
    previous_M = contract.get("neighbors_per_center", 3)
    members = previous_M if M is None else M
    time = contract["train_time"] if t is None else t
    if isinstance(members, bool) or not isinstance(members, int) or members < 2:
        raise ValueError("--M must be an integer >= 2")
    if isinstance(time, bool) or not isinstance(time, (int, float)) or not math.isfinite(time) or time <= 0:
        raise ValueError("--t must be finite and positive")
    budgets = {"base_diol_triples": previous_M * config["base_diol_triples"],
               "validation_triples": previous_M * config["validation_triples"],
               "batch_triples": config["batch_points"]}
    if any(labels % members for labels in budgets.values()):
        raise ValueError("--M must divide the configured training, validation and minibatch label budgets")
    output_validation = config.get("validation_output_triples", config["validation_triples"])
    for key, labels in budgets.items():
        config[key] = labels // members
    if "validation_output_triples" in config or output_validation != config["validation_triples"]:
        config["validation_output_triples"] = output_validation
    config["loss"]["edges"] = [list(edge) for edge in all_edges(members)]
    updated = deepcopy(contract)
    updated.update(training_construction=training_construction(members))
    if t is not None:
        updated.update(train_time=time, validation_time=time)
    updated.pop("neighbors_per_center", None)
    if members != 3:
        updated["neighbors_per_center"] = members
    config["training_dataset_contract"] = updated
    if members != previous_M or time != contract["train_time"]:
        config["experiment"] = f"NRD_M{members}_OU_t{time:g}_relative_FE_L2"
    return validate_training_config(config)


def plan_jobs(config, *, scales=None, arms=None, seeds=None):
    """Expand selectors in scale/arm/seed order without reading training data."""
    scales = normalize_scales(config["scales"] if scales is None else scales)
    arms = tuple(config["arms"] if arms is None else arms)
    seeds = tuple(config["seeds"] if seeds is None else seeds)
    if (any(scale not in config["scales"] for scale in scales) or not arms or not seeds
            or any(arm not in config["arms"] for arm in arms) or any(seed not in config["seeds"] for seed in seeds)):
        raise ValueError("Selection is not part of this training protocol")
    return [(scale, arm, seed) for scale in scales for arm in arms for seed in seeds]


def _validate_selected_arms(jobs, physical, subset_plan=None):
    """Never silently reduce --all to the methods available in a dataset."""
    physical_arms = dataset_arms(physical)
    subset_arms = (subset_plan.get("specification", {}).get("arms", physical_arms)
                   if subset_plan is not None else physical_arms)
    available = tuple(arm for arm in physical_arms if arm in subset_arms)
    missing = sorted({arm for _, arm, _ in jobs} - set(available))
    if missing:
        choices = ", ".join(available) or "none"
        hint = f"Use --arm {available[0]}." if len(available) == 1 else "Select an available method with --arm."
        raise ValueError(f"Requested training arms {', '.join(missing)} are unavailable in this dataset/subset "
                         f"(available: {choices}). {hint}")


def run_training(config, data_dir=DEFAULT_DATA, output_root=None, *, device="cuda",
                 scales=None, arms=None, seeds=None, max_new_epochs=None, subsets_dir=None):
    config = validate_training_config(config)
    source = Path(data_dir).resolve()
    pending = source.with_name(source.name + "_diol")
    if not source.exists() and (pending / "triples_config.input.json").is_file():
        raise ValueError(f"Wait for the existing experiment to finish migrating: {pending}")
    if (source / "gaussian_reference_v2" / "training_gaussian_reference_v2").is_dir():
        raise ValueError(f"Existing training directory must be migrated before resuming: {source}")
    roots = training_roots(data_dir, output_root)
    jobs = plan_jobs(config, scales=scales, arms=arms, seeds=seeds)
    if max_new_epochs is not None and (isinstance(max_new_epochs, bool)
            or not isinstance(max_new_epochs, int) or max_new_epochs < 0):
        raise ValueError("max_new_epochs must be a nonnegative integer")
    selected_device = torch.device(device)
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    _check_existing_algorithms(roots["diol"], jobs, config)
    physical_path = Path(data_dir) / "triples_config.input.json"
    if physical_path.is_file():
        _validate_selected_arms(jobs, read_json(physical_path))
    scales = tuple(dict.fromkeys(scale for scale, _, _ in jobs))
    subsets_root = Path(subsets_dir).resolve() if subsets_dir is not None else Path(data_dir).resolve() / "subsets"
    heldout_counts = ({"validation_output_triples": config["validation_output_triples"]}
                      if "validation_output_triples" in config and any(arm == "output" for _, arm, _ in jobs) else {})
    plan, physical, fingerprint = authenticate_subsets(
        subsets_root, data_dir=data_dir, scales=scales, base_diol_triples=config["base_diol_triples"],
        validation_triples=config["validation_triples"], test_triples=config["test_triples"], **heldout_counts)
    validate_training_dataset(config, physical)
    _validate_selected_arms(jobs, physical, plan)
    subset_source = {"directory": str(subsets_root), "plan_hash": plan["plan_hash"]}
    status_name = (f"training_status_x{scale_label(scales[0])}.json"
                   if scales in ((0.25,), (0.5,)) else "training_status.json")
    status_path = roots["diol" if any(arm == "diol" for _, arm, _ in jobs) else "output"] / status_name
    results = []
    for index, (scale, arm, seed) in enumerate(jobs):
        status = {"status": "running", "jobs_total": len(jobs), "jobs_finished_this_invocation": len(results),
                  "current": {"scale": scale, "arm": arm, "seed": seed}, "dataset_fingerprint": fingerprint,
                  "subsets": subset_source}
        atomic_write_json(status_path, status)
        print(f"Model {index+1}/{len(jobs)}: x{scale} {arm} seed {seed}", flush=True)
        try:
            result = run_job(config, subsets_root, fingerprint, physical, roots[arm], scale=scale, arm=arm,
                             seed=seed, device=device, max_new_epochs=max_new_epochs)
        except BaseException as error:
            atomic_write_json(status_path, {**status, "status": "failed", "error": str(error), "error_type": type(error).__name__})
            raise
        results.append({"scale": scale, "arm": arm, "seed": seed, "status": result["status"]})
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result = {"status": "complete" if all(r["status"] == "complete" for r in results) else "partial",
              "jobs": results, "dataset_fingerprint": fingerprint, "subsets": subset_source}
    atomic_write_json(status_path, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, help="Override the dataset selected by --M and --t")
    parser.add_argument("--M", type=int,
                        help="OU endpoints per training group; preserve configured label/batch budgets")
    parser.add_argument("--t", type=float, help="Positive OU time; must match the generated dataset")
    parser.add_argument("--subsets-dir", type=Path,
                        help="Materialized subset root (default: DATA_DIR/subsets); generation is explicit")
    parser.add_argument("--output-root", type=Path,
                        help="Override both training roots (defaults: case/training and fno/training)")
    parser.add_argument("--all", action="store_true",
                        help="Run all omitted selectors serially: four scales, two arms, five seeds (40 models)")
    parser.add_argument("--scale", type=float, help="Select a configured data scale; default scope: 0.25, 0.5, 1, 2")
    parser.add_argument("--arm", choices=("diol", "output"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-new-epochs", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.scale is not None:
        try:
            args.scale = normalize_scale(args.scale)
        except ValueError as error:
            parser.error(str(error))
    try:
        config = configure_sampling(read_json(args.config), M=args.M, t=args.t)
        args.data_dir = resolve_data_dir(args.data_dir, args.M, args.t)
        # A dry-run may precede generation, but an existing dataset must agree
        # with the requested sampling. Full authentication remains in run_training.
        physical_path = args.data_dir / "triples_config.input.json"
        physical = None
        if physical_path.is_file():
            physical = read_json(physical_path)
            validate_training_dataset(config, physical)
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    if not args.all and any(value is None for value in (args.scale, args.arm, args.seed)):
        parser.error("Choose --all or specify --scale, --arm and --seed")
    choices = {"scales": [args.scale] if args.scale is not None else None,
               "arms": [args.arm] if args.arm else None, "seeds": [args.seed] if args.seed is not None else None}
    try:
        jobs = plan_jobs(config, **choices)
        if physical is not None:
            _validate_selected_arms(jobs, physical)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        subsets = (args.subsets_dir or args.data_dir / "subsets").resolve()
        roots = training_roots(args.data_dir, args.output_root)
        output = roots[args.arm or "diol"]
        print(json.dumps({"training_config": config, "selection": choices, "output_root": str(output),
                          "output_roots": {arm: str(root) for arm, root in roots.items()},
                          "subsets_dir": str(subsets), "jobs_count": len(jobs), "execution": "serial",
                          "dataset_sampling_checked": physical_path.is_file(),
                          "jobs": [{"scale": scale, "arm": arm, "seed": seed, "epochs": config["epochs"],
                                    "dataset_dir": str(subset_path(subsets, f"x{scale_label(scale)}/{arm}")),
                                    "checkpoint": str(roots[arm].resolve() / f"x{scale_label(scale)}" / arm / f"seed{seed}" / "best.pt")}
                                   for scale, arm, seed in jobs]}, indent=2))
        return
    return run_training(config, args.data_dir, args.output_root, device=args.device,
                        max_new_epochs=args.max_new_epochs, subsets_dir=args.subsets_dir, **choices)


if __name__ == "__main__":
    main()
