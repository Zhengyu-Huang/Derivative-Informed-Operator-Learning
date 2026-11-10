"""Run NRD training, ensemble, MAP, and plots for a selected scale cohort.

Each stage is a separate process with a persistent log. Training checkpoints and
MAP start records support resuming this same command after interruption.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "script.NRD"

from .data_utility import (SUPPORTED_SCALES, _exclusive_lock, atomic_write_json, authenticate_dataset,
                           canonical_hash, file_sha256, normalize_scales, read_json)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data/NRD/data/m3_t2p5e-3"
DEFAULT_CONFIG = Path(__file__).with_name("configs") / "training_nrd_subsets.json"
SCALES = (.25, .5, 1, 2)
LEGACY_FULL_SCALES = (1, 2, 4, 8)


def selected_scales(scales):
    try:
        return tuple(sorted(normalize_scales(scales)))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Choose unique scales from {SUPPORTED_SCALES}") from error


def cohort_paths(data_dir, scales):
    root = Path(data_dir).resolve()
    scales = selected_scales(scales)
    cohort = "_".join(f"x{s}" for s in scales)
    suffix = "" if scales == LEGACY_FULL_SCALES else f"_{cohort}"
    return {"experiment": root / f"experiment{suffix}",
            "evaluation": root / f"ensemble_metrics{suffix}.json",
            "optimization": root / f"optimization_map{suffix}_8starts",
            "member_predictions": root / f"member_predictions_at_ensemble_map{suffix}",
            "figures": _figure_root(root) if not suffix else _figure_root(root) / cohort}


def _figure_root(data_dir):
    root = Path(data_dir).resolve()
    # Retain explicit historical paths while isolating the new cohort's plots.
    return root / "figures" if root.name == "m3_t2p5e-3" else root.parent / "figures"


def comparison_paths(data_dir, scales, compare_with_scales):
    combined = selected_scales((*scales, *compare_with_scales))
    paths = cohort_paths(data_dir, combined)
    return {"comparison_evaluation": paths["evaluation"],
            "comparison_figures": _figure_root(data_dir) /
                                   "_vs_".join(f"x{s}" for s in combined)}


def stage_commands(data_dir, config, device, map_device, scales=SCALES, compare_with_scales=(),
                   *, subsets_dir=None):
    root = Path(data_dir).resolve()
    scales = selected_scales(scales)
    paths = cohort_paths(root, scales)
    map_settings = read_json(config)["map"]
    training, optimization = root / "training", paths["optimization"]
    reference = root / "optimize_risk_newton_cg_8starts"
    predictions = paths["member_predictions"]
    figures = paths["figures"]
    python = [sys.executable, "-u", "-m"]
    subsets = Path(subsets_dir).resolve() if subsets_dir is not None else root / "subsets"
    train_command = python + ["script.NRD.train_fno", "--all", "--config", str(config),
                             "--data-dir", str(root), "--subsets-dir", str(subsets),
                             "--output-root", str(training), "--device", device]
    if len(scales) > 1 and selected_scales(read_json(config)["scales"]) == scales:
        training_stages = [("training", train_command)]
    else:
        training_stages = [("training" if len(scales) == 1 else f"training_x{s}",
                            train_command + ["--scale", str(s)]) for s in scales]
    scale_arguments = ["--scales", *map(str, scales)]
    commands = training_stages + [
        ("ensemble_evaluation", python + ["script.NRD.evaluate_ensembles", "--data-dir", str(root),
            "--subsets-dir", str(subsets), "--training-root", str(training), "--device", device,
            "--output-path", str(paths["evaluation"])] + scale_arguments),
        ("surrogate_MAP_search", python + ["script.NRD.optimize_risk", "search", "--data-dir", str(root),
            "--training-dir", str(training), "--output-root", str(optimization), "--device", map_device,
            "--maxiter", str(map_settings["maxiter"]), "--gtol", str(map_settings["gtol"])] + scale_arguments),
        ("true_PDE_verification", python + ["script.NRD.optimize_risk", "verify", "--output-root", str(optimization)]),
        ("member_predictions", python + ["script.NRD.optimize_risk", "predict-members",
            "--results-dirs", str(optimization), "--output-root", str(predictions), "--device", device]),
        ("comparison_figures", python + ["script.NRD.plot_results", "--comparison", "--data-dir", str(root),
            "--output-dir", str(figures), "--surrogate-results-dir", str(optimization),
            "--results-dir", str(reference),
            "--ensemble-metrics", str(paths["evaluation"])] + scale_arguments),
        ("inversion_figure", python + ["script.NRD.plot_results", "--inversion", "--scale", str(max(scales)),
            "--results-dir", str(reference), "--output-dir", str(figures),
            "--member-predictions-dir", str(predictions),
            "--surrogate-results-dir", str(optimization)] + scale_arguments),
    ]
    if compare_with_scales:
        compared = selected_scales(compare_with_scales)
        combined = selected_scales((*scales, *compared))
        paths = comparison_paths(root, scales, compared)
        combined_arguments = ["--scales", *map(str, combined)]
        commands += [
            ("comparison_ensemble_evaluation", python + ["script.NRD.evaluate_ensembles",
                "--data-dir", str(root), "--subsets-dir", str(subsets),
                "--training-root", str(training), "--device", device,
                "--output-path", str(paths["comparison_evaluation"])] + combined_arguments),
            ("comparison_with_completed_scales", python + ["script.NRD.plot_results", "--comparison",
                "--data-dir", str(root), "--output-dir", str(paths["comparison_figures"]),
                "--ensemble-metrics", str(paths["comparison_evaluation"]),
                "--results-dir", str(reference),
                "--surrogate-results-dir", str(optimization)] +
                [argument for scale in compared for argument in
                 ("--additional-surrogate-results-dir", str(cohort_paths(root, [scale])["optimization"]))]
                + combined_arguments),
        ]
    return commands


def comparison_sources(data_dir, scales, fingerprint):
    """Authenticate completed baselines without training or optimizing them."""
    if not scales:
        return {}
    from .optimize_risk import read_frozen_candidates, read_true_validation
    sources = {}
    for scale in scales:
        paths = cohort_paths(data_dir, [scale])
        evaluation = read_json(paths["evaluation"])
        if (evaluation.get("status") != "complete" or evaluation.get("mode") != "formal"
                or evaluation.get("scales") != [scale]
                or evaluation.get("dataset_fingerprint") != fingerprint
                or evaluation.get("checkpoint_count") != 10):
            raise ValueError(f"Comparison baseline x{scale} has no matching complete formal evaluation")
        protocol, frozen, _ = read_frozen_candidates(paths["optimization"])
        report = read_true_validation(paths["optimization"])
        expected = {f"x{scale}/{arm}" for arm in ("output", "diol")}
        if (not protocol.get("formal_experiment") or protocol.get("dataset_fingerprint") != fingerprint
                or set(frozen["groups"]) != expected or set(report["groups"]) != expected):
            raise ValueError(f"Comparison baseline x{scale} has no matching frozen MAP verification")
        for path in (paths["evaluation"], paths["optimization"] / "protocol.json",
                     paths["optimization"] / "all_candidates_frozen.json",
                     paths["optimization"] / "true_validation/report.json"):
            sources[str(path)] = file_sha256(path)
    return sources


def run_experiment(data_dir=DEFAULT_DATA, config=DEFAULT_CONFIG, *, device="cuda", map_device="cuda",
                   scales=SCALES, compare_with_scales=(), dry_run=False, subsets_dir=None):
    root, config = Path(data_dir).resolve(), Path(config).resolve()
    scales = selected_scales(scales)
    compared = selected_scales(compare_with_scales) if compare_with_scales else ()
    if set(scales) & set(compared):
        raise ValueError("New training scales and completed comparison scales must be disjoint")
    settings = read_json(config)
    if (not set(scales) <= set(selected_scales(settings["scales"]))
            or settings["seeds"] != list(range(20260920, 20260925))
            or settings["epochs"] != 500 or set(settings["arms"]) != {"diol", "output"}):
        raise ValueError("The pipeline requires configured scales, both arms, five seeds and 500 epochs")
    subsets = Path(subsets_dir).resolve() if subsets_dir is not None else root / "subsets"
    commands = stage_commands(root, config, device, map_device, scales, compared, subsets_dir=subsets)
    paths = cohort_paths(root, scales)
    paths["subsets"] = subsets
    if compared:
        paths.update(comparison_paths(root, scales, compared))
    if dry_run:
        return {"mode": "dry_run", "scales": list(scales), "models": 10 * len(scales), "epochs_per_model": 500,
                "compare_with_scales": list(compared),
                "paths": {key: str(value) for key, value in paths.items()},
                "stages": [{"name": name, "command": command} for name, command in commands]}
    _, _, fingerprint = authenticate_dataset(root)
    baseline_sources = comparison_sources(root, compared, fingerprint)
    sources = ["run_experiment.py", "train_fno.py", "train_utility.py", "evaluate_ensembles.py",
               "optimize_risk.py", "plot_results.py", "fem_solver.py", "data_utility.py"]
    source_hashes = {name: file_sha256(Path(__file__).with_name(name)) for name in sources}
    source_hashes["fno2d.py"] = file_sha256(ROOT / "src/fno2d.py")
    plan = {"schema_version": 2, "kind": "NRD_selected_cohort_training_and_MAP",
            "selected_scales": list(scales), "models": 10 * len(scales),
            "compare_with_scales": list(compared), "comparison_sources": baseline_sources,
            "config": settings, "config_sha256": file_sha256(config), "dataset_fingerprint": fingerprint,
            "source_sha256": source_hashes, "device": device, "map_device": map_device,
            "subsets_dir": str(subsets),
            "commands": [{"name": name, "command": command} for name, command in commands]}
    digest = canonical_hash(plan)
    output = paths["experiment"]
    with _exclusive_lock(output):
        plan_path = output / "protocol.json"
        envelope = {"protocol": plan, "protocol_hash": digest}
        if plan_path.exists():
            if read_json(plan_path) != envelope:
                raise ValueError("Experiment configuration or code changed; inspect the frozen protocol before resuming")
        else:
            atomic_write_json(plan_path, envelope)
        status_path = output / "status.json"
        status = {"protocol_hash": digest, "status": "running", "pid": os.getpid(),
                  "selected_scales": list(scales), "models": 10 * len(scales),
                  "compare_with_scales": list(compared),
                  "started_at_utc": datetime.now(timezone.utc).isoformat(), "stages": []}
        atomic_write_json(status_path, status)
        try:
            for name, command in commands:
                # Never silently cross a source-code change between stages.
                for source, expected in source_hashes.items():
                    path = ROOT / "src/fno2d.py" if source == "fno2d.py" else Path(__file__).with_name(source)
                    if file_sha256(path) != expected:
                        raise ValueError(f"Source changed during the experiment: {path}")
                for path, expected in baseline_sources.items():
                    if file_sha256(path) != expected:
                        raise ValueError(f"Completed comparison baseline changed during the experiment: {path}")
                log_path = output / f"{name}.log"
                print(f"Starting {name}; log: {log_path}", flush=True)
                stage = {"name": name, "status": "running", "log": str(log_path),
                         "started_at_utc": datetime.now(timezone.utc).isoformat()}
                status["current_stage"] = name
                status["stages"].append(stage)
                with log_path.open("ab", buffering=0) as log:
                    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    stage["pid"] = process.pid
                    atomic_write_json(status_path, status)
                    code = process.wait()
                stage.update(returncode=code, finished_at_utc=datetime.now(timezone.utc).isoformat(),
                             status="complete" if code == 0 else "failed")
                atomic_write_json(status_path, status)
                if code:
                    raise RuntimeError(f"Stage {name} exited with code {code}; inspect {log_path}")
                print(f"Completed {name}", flush=True)
        except BaseException as error:
            status.update(status="failed", error_type=type(error).__name__, error=str(error),
                          finished_at_utc=datetime.now(timezone.utc).isoformat())
            atomic_write_json(status_path, status)
            raise
        status.update(status="complete", current_stage=None, finished_at_utc=datetime.now(timezone.utc).isoformat())
        atomic_write_json(status_path, status)
        return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--subsets-dir", type=Path, help="Prepared subset root (default: data-dir/subsets)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--map-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--scales", type=float, nargs="+", choices=SUPPORTED_SCALES, default=list(SCALES),
                        help="Formal scale cohort; use --scales 1 to finish/test/optimize x1 before larger scales")
    parser.add_argument("--compare-with-scales", type=float, nargs="+", choices=SUPPORTED_SCALES, default=[],
                        help="Read completed scale baselines and append comparison plots; never retrain or reoptimize them")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    result = run_experiment(args.data_dir, args.config, device=args.device, map_device=args.map_device,
                            scales=args.scales, compare_with_scales=args.compare_with_scales,
                            dry_run=args.dry_run, subsets_dir=args.subsets_dir)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
