"""Select and serially train NRD FNO ensembles, following the NACA entry point.

Use --scale 1 --arm diol --seed 20260920 for one model, or --all for all
four scales, both arms, and five seeds. Numerical training and checkpoints
live in train_utility.py; this entry point reads only materialized subsets.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "script.NRD"

from .data_utility import (
    atomic_write_json, authenticate_subsets, normalize_scale, normalize_scales,
    read_json, scale_label,
)
from .train_utility import run_job, validate_training_config, validate_training_dataset

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("configs") / "training_nrd_subsets.json"
DEFAULT_DATA = ROOT / "data/NRD/data/m3_t2p5e-3"
DEFAULT_OUTPUT = DEFAULT_DATA / "training"


def plan_jobs(config, *, scales=None, arms=None, seeds=None):
    """Expand selectors in scale/arm/seed order without reading training data."""
    scales = normalize_scales(config["scales"] if scales is None else scales)
    arms = tuple(config["arms"] if arms is None else arms)
    seeds = tuple(config["seeds"] if seeds is None else seeds)
    if (any(scale not in config["scales"] for scale in scales) or not arms or not seeds
            or any(arm not in config["arms"] for arm in arms) or any(seed not in config["seeds"] for seed in seeds)):
        raise ValueError("Selection is not part of this training protocol")
    return [(scale, arm, seed) for scale in scales for arm in arms for seed in seeds]


def run_training(config, data_dir=DEFAULT_DATA, output_root=None, *, device="cuda",
                 scales=None, arms=None, seeds=None, max_new_epochs=None, subsets_dir=None):
    config = validate_training_config(config)
    output_root = Path(output_root) if output_root is not None else Path(data_dir) / "training"
    jobs = plan_jobs(config, scales=scales, arms=arms, seeds=seeds)
    if max_new_epochs is not None and (isinstance(max_new_epochs, bool)
            or not isinstance(max_new_epochs, int) or max_new_epochs < 0):
        raise ValueError("max_new_epochs must be a nonnegative integer")
    selected_device = torch.device(device)
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    scales = tuple(dict.fromkeys(scale for scale, _, _ in jobs))
    subsets_root = Path(subsets_dir).resolve() if subsets_dir is not None else Path(data_dir).resolve() / "subsets"
    plan, physical, fingerprint = authenticate_subsets(
        subsets_root, data_dir=data_dir, scales=scales, base_diol_triples=config["base_diol_triples"],
        validation_triples=config["validation_triples"], test_triples=config["test_triples"])
    validate_training_dataset(config, physical)
    subset_source = {"directory": str(subsets_root), "plan_hash": plan["plan_hash"]}
    status_name = (f"training_status_x{scale_label(scales[0])}.json"
                   if scales in ((0.25,), (0.5,)) else "training_status.json")
    status_path = Path(output_root) / status_name
    results = []
    for index, (scale, arm, seed) in enumerate(jobs):
        status = {"status": "running", "jobs_total": len(jobs), "jobs_finished_this_invocation": len(results),
                  "current": {"scale": scale, "arm": arm, "seed": seed}, "dataset_fingerprint": fingerprint,
                  "subsets": subset_source}
        atomic_write_json(status_path, status)
        print(f"Model {index+1}/{len(jobs)}: x{scale} {arm} seed {seed}", flush=True)
        try:
            result = run_job(config, subsets_root, fingerprint, physical, output_root, scale=scale, arm=arm,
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
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--subsets-dir", type=Path,
                        help="Materialized subset root (default: DATA_DIR/subsets); generation is explicit")
    parser.add_argument("--output-root", type=Path, help="Default: DATA_DIR/training")
    parser.add_argument("--all", action="store_true",
                        help="Run all omitted selectors serially: four scales, two arms, five seeds (40 models)")
    parser.add_argument("--scale", type=float, help="Select a configured data scale; default scope: 0.25, 0.5, 1, 2")
    parser.add_argument("--arm", choices=("diol", "output"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-new-epochs", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.output_root = args.output_root or args.data_dir / "training"
    if args.scale is not None:
        try:
            args.scale = normalize_scale(args.scale)
        except ValueError as error:
            parser.error(str(error))
    config = validate_training_config(read_json(args.config))
    if not args.all and any(value is None for value in (args.scale, args.arm, args.seed)):
        parser.error("Choose --all or specify --scale, --arm and --seed")
    choices = {"scales": [args.scale] if args.scale is not None else None,
               "arms": [args.arm] if args.arm else None, "seeds": [args.seed] if args.seed is not None else None}
    try:
        jobs = plan_jobs(config, **choices)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        subsets = (args.subsets_dir or args.data_dir / "subsets").resolve()
        output = args.output_root.resolve()
        print(json.dumps({"training_config": config, "selection": choices, "output_root": str(args.output_root),
                          "subsets_dir": str(subsets), "jobs_count": len(jobs), "execution": "serial",
                          "jobs": [{"scale": scale, "arm": arm, "seed": seed, "epochs": config["epochs"],
                                    "dataset_dir": str(subsets / f"x{scale_label(scale)}" / arm),
                                    "checkpoint": str(output / f"x{scale_label(scale)}" / arm / f"seed{seed}" / "best.pt")}
                                   for scale, arm, seed in jobs]}, indent=2))
        return
    return run_training(config, args.data_dir, args.output_root, device=args.device,
                        max_new_epochs=args.max_new_epochs, subsets_dir=args.subsets_dir, **choices)


if __name__ == "__main__":
    main()
