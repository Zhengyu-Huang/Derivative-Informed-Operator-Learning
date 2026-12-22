"""Generate or reuse NACA labels, train the current models and verify designs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from .transport import CHORD_POINT, LEGACY_POINT
from .data_utility import fno_root, is_main, raw_path, relocate_records, saved_path, subset_path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = ROOT / "data/NACA/data/m3_t2p5e-3_val512_test512_d1e-3"
SCALES = (1, 2, 4, 8)
ARMS = ("diol", "diol_dt", "output")
SEEDS = tuple(range(20260920, 20260925))
SUMMARY_FILES = ("accuracy.csv", "risk_optimization.csv", "cp_errors.png", "jvp_errors.png",
                 "drag_error.png", "lift_error.png", "risk_optimization.png")


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def local_plan(plan):
    """Translate a historical plan without altering its on-disk identity."""
    root = Path(plan["root"])
    return relocate_records(plan, legacy=True) if saved_path(root) != root else plan


def data_files(source):
    return [raw_path(source, name) for name in (
        "config.input.json", "manifest.json", "protocol.json", "train.npz", "fno_train.npz",
        "validation.npz", "fno_validation.npz", "test.npz")]


def write(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def safe_root(value):
    path = Path(value).resolve()
    parent = (ROOT / "data/NACA/data").resolve()
    if path == parent or not path.is_relative_to(parent):
        raise ValueError("Use a dedicated new cohort inside data/NACA/data, never the existing data root")
    return path


def executable(directory, name):
    for filename in (name + ".exe", name):
        path = Path(directory) / filename
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"Missing {name} executable in {directory}")


def command(module, *values):
    return [sys.executable, "-B", "-u", "-m", "script.NACA." + module] + list(map(str, values))


def model_plan(training, baseline, dt_root, point=CHORD_POINT):
    from .evaluate_ensembles import model_selection_metadata

    selection = model_selection_metadata(training, baseline, dt_root, point)
    arms = selection.pop("arms")
    return {"model_selection": selection, "model_versions": {
        arm: {"root": item["training_root"], "linearization_point": item["linearization_point"],
              "algorithm_version": item["algorithm_version"]} for arm, item in arms.items()}}


def comparison_stages(source, root, device, training, baseline, dt_root, point=CHORD_POINT):
    selection = ["--training-root", training, "--baseline-training-root", baseline,
                 "--linearization-point", point, "--dt-training-root", dt_root]
    search, verified = root / "optimization_risk_8starts_3sigma", root / "selection_all_candidates_su2"
    return [
        {"name": "evaluate", "command": command("evaluate_ensembles", "--device", device,
            "--data-root", source / "subsets", "--output", root / "ensemble_metrics.json", *selection)},
        {"name": "test_plots", "command": command("plot_results", "--test_error", "--data-root", source,
            "--evaluation", root / "ensemble_metrics.json", "--test-npz", source / "test.npz",
            "--output-dir", root / "figures", *selection)},
        {"name": "search", "command": command("optimize_risk", "search", "--data-root", source,
            "--output-root", search, "--device", device, *selection, "--risk-multiplier", 3)},
        {"name": "verify_all", "command": command("verify_all_candidates", "--data-root", source,
            "--search-root", search, "--output-root", verified, *selection)},
        {"name": "summary_plots", "command": command("plot_results", "--data-root", source,
            "--evaluation", root / "ensemble_metrics.json", "--optimization-root", search,
            "--selection-root", verified, "--output-dir", root / "figures", *selection)},
    ]


def build_plan(args):
    if getattr(args, "train_only", False) and getattr(args, "existing_data_root", None) is None:
        raise ValueError("--train-only requires --existing-data-root")
    if getattr(args, "existing_data_root", None) is not None:
        if getattr(args, "reuse_training_from", None) is not None:
            raise ValueError("--existing-data-root cannot be combined with --reuse-training-from")
        return build_retraining_plan(args)
    if any(getattr(args, name, None) is None for name in ("su2_bin_dir", "su2_template", "su2_mesh")):
        raise ValueError("Fresh data generation requires --su2-bin-dir, --su2-template and --su2-mesh")
    root = safe_root(args.root)
    config = Path(args.config).resolve()
    assets = {"config": config, "template": Path(args.su2_template).resolve(),
              "mesh": Path(args.su2_mesh).resolve(),
              "SU2_DEF": executable(args.su2_bin_dir, "SU2_DEF"),
              "SU2_CFD": executable(args.su2_bin_dir, "SU2_CFD")}
    for path in assets.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    configuration = read(config)
    reuse = getattr(args, "reuse_training_from", None)
    if reuse is not None:
        reuse = Path(reuse).resolve(strict=True)
        if reuse == root:
            raise ValueError("Reuse source and new output cohort must differ")
        for name in ("manifest.json", "protocol.json", "config.input.json", "train.npz", "fno_train.npz"):
            assets["reuse_" + name] = raw_path(reuse, name)
            if not assets["reuse_" + name].is_file():
                raise FileNotFoundError(assets["reuse_" + name])
    heldout = configuration.get("heldout_protocol", {})
    if (heldout.get("version") != 2 or heldout.get("fno_validation_points") != 1536
            or heldout.get("test_distance") != .001
            or configuration["data"]["local_pair_triples"].get("validation") != 512
            or configuration["data"].get("centered_triples", {}).get("test") != 512):
        raise ValueError("The controller requires independent validation and 512 normalized test triples")
    neighbors = configuration.get("training_neighbors_without_base", {})
    if (neighbors.get("enabled") is not True or neighbors.get("count") != 3
            or neighbors.get("time") != .0025 or neighbors.get("fno_points") != 24576
            or configuration["data"]["local_pair_triples"]["train"] != 8192):
        raise ValueError("The full controller requires the approved M=3, t=0.0025 four-scale protocol")
    from .evaluate_ensembles import resolve_model_roots

    subsets = root / "subsets"
    roots = resolve_model_roots(root)
    stages = [
        {"name": "generate", "command": command("generate_data", "--config", config, "--output-dir", root,
            "--su2-bin-dir", Path(args.su2_bin_dir).resolve(), "--su2-template", assets["template"], "--su2-mesh", assets["mesh"])},
        {"name": "subsets", "command": command("data_utility", "subsets", "--source-triples", root / "train.npz",
            "--fno-pool", raw_path(root, "fno_train.npz"), "--validation-npz", root / "validation.npz",
            "--test-npz", root / "test.npz", "--config", root / "config.input.json", "--output-root", subsets)},
        {"name": "train", "command": command("train_fno", "--all", "--epochs", 500,
            "--device", args.device, "--data-root", subsets)},
    ]
    stages[1]["command"] += ["--fno-validation-npz", str(raw_path(root, "fno_validation.npz"))]
    if reuse is not None:
        stages[0]["command"] += ["--reuse-training-from", str(reuse)]
    stages += comparison_stages(root, root, args.device, *roots)
    return {"schema_version": 1, "root": str(root), "repository": str(ROOT.resolve()),
            "config": str(config), "device": args.device, "assets": {k: str(v) for k, v in assets.items()},
            "neighbors": 3, "training_time": .0025, "base_used_in_training": False,
            "scales": list(SCALES), "sample_sizes": [3072 * scale for scale in SCALES],
            "arms": list(ARMS), "seeds": list(SEEDS), "models": 60, "ensemble_groups": 12,
            "search_bound": .0025, "risk_multiplier": 3, "search_starts_per_group": 8,
            "verification_candidates": 96, "stages": stages,
            "data_root": str(root), "results_root": str(root), **model_plan(*roots)}


def build_retraining_plan(args, *, point=CHORD_POINT):
    """Reuse sealed labels and authenticated baseline arms; never generate PDE data."""
    source = Path(args.existing_data_root).resolve(strict=True)
    train_only = bool(getattr(args, "train_only", False))
    root = safe_root(source if args.root == DEFAULT_ROOT else args.root)
    if not root.is_relative_to(source):
        raise ValueError("Use the source cohort or a result directory inside it")
    config = source / "config.input.json"
    from .evaluate_ensembles import authenticate_checkpoint, resolve_model_roots, validate_training_completion

    training, baseline, dt_root = resolve_model_roots(
        source, training_root=root / "training",
        baseline_training_root=getattr(args, "baseline_training_root", None),
        dt_training_root=getattr(args, "dt_training_root", None))
    paths = data_files(source)
    paths += validate_subsets(source)
    subset_plan = read(source / "subsets/subset_plan.json")
    reused = (("output", baseline), ("diol_dt", dt_root))
    for arm, model_root in reused:
        data_arm = "diol" if arm == "diol_dt" else "output"
        validation_key = "validation" if arm == "diol_dt" else "fno_validation"
        for scale in SCALES:
            expected_hashes = {"train": subset_plan["scales"][str(scale)]["train_sha256"][data_arm],
                               "validation": subset_plan["source_sha256"][validation_key],
                               "test": subset_plan["source_sha256"]["test"]}
            for seed in SEEDS:
                directory = model_root / f"x{scale}/{arm}/seed{seed}/{arm}"
                authenticate_checkpoint(directory / "best.pt", arm=arm, seed=seed,
                    expected_data_hashes=expected_hashes,
                    linearization_point=point)
                paths += [directory / name for name in ("best.pt", "metrics.json", "history.json")]
                paths.append(directory.parent / "config.resolved.json")
    if not train_only:
        from .data_utility import SU2EndpointRunner
        solver = SU2EndpointRunner(read(config), ROOT)
        solver_assets = {"template": solver.template_path, "mesh": solver.mesh_path,
                         "SU2_DEF": solver.su2_def, "SU2_CFD": solver.su2_cfd}
        if {name: digest(path) for name, path in solver_assets.items()} != read(source / "protocol.json")["source_hashes"]:
            raise ValueError("SU2 assets differ from the data-generation protocol")
        paths += list(solver_assets.values())
    from .train_utility import preflight_algorithm_output
    for scale in SCALES:
        for seed in SEEDS:
            directory = training / f"x{scale}/diol/seed{seed}"
            if point == LEGACY_POINT:
                # Reconstruct the archived plan only for read-only verification.
                validate_training_completion(directory / "diol", "diol", point)
            else:
                preflight_algorithm_output(directory, "diol", point)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required reusable artifact is missing: {path}")
    stages = [{"name": "train_diol", "command": command("train_fno", "--all", "--arm", "diol",
        "--epochs", 500, "--device", args.device, "--data-root", source / "subsets",
        "--output-root", training, "--linearization-point", point)}]
    if not train_only:
        stages += comparison_stages(source, root, args.device, training, baseline, dt_root, point)
    return {"schema_version": 1, "root": str(root), "data_root": str(source), "repository": str(ROOT.resolve()),
            "config": str(config), "device": args.device, "assets": {str(i): str(p) for i, p in enumerate(paths)},
            "neighbors": 3, "training_time": .0025, "base_used_in_training": False,
            "scales": list(SCALES), "sample_sizes": [3072 * s for s in SCALES], "arms": list(ARMS),
            "seeds": list(SEEDS), "models": 60, "trained_models": 20, "reused_fno_models": 20,
            "reused_dt_models": 20, "reused_models": 40, **model_plan(training, baseline, dt_root, point),
            "ensemble_groups": 12, "search_bound": .0025, "risk_multiplier": 3,
            "search_starts_per_group": 8, "verification_candidates": 0 if train_only else 96,
            "stages": stages, **({"train_only": True} if train_only else {})}


def preflight_environment(plan):
    configuration = read(plan["config"])
    minimum_gib = max(25., float(configuration["large_generation"]["minimum_free_disk_gib"]))
    existing = Path(plan["root"])
    while not existing.exists():
        existing = existing.parent
    free_gib = shutil.disk_usage(existing).free / 1024**3
    if free_gib < minimum_gib:
        raise RuntimeError(f"Need at least {minimum_gib:g} GiB free; found {free_gib:.2f}")
    if plan["device"] == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
    for stage in plan["stages"]:
        module = stage["command"][4]
        if not (ROOT / (module.replace(".", "/") + ".py")).is_file():
            raise FileNotFoundError(f"Pipeline module is missing: {module}")
    return {"free_disk_gib": free_gib, "minimum_free_disk_gib": minimum_gib,
            "device": plan["device"], "checked_at": now()}


def freeze(plan):
    root = Path(plan["root"])
    destination = root / "pipeline/frozen_inputs.json"
    sources = sorted((ROOT / "script/NACA").glob("*.py")) + sorted((ROOT / "src").glob("*.py"))
    sources += [ROOT / "requirements.txt"]
    paths = sorted(set(sources + [Path(p) for p in plan["assets"].values()]))
    hashes = {str(path.resolve()): digest(path) for path in paths}
    document = {"schema_version": 1, "plan": plan, "sha256": hashes}
    if destination.exists():
        previous = read(destination)
        if previous != document:
            raise ValueError("Frozen code, configuration, solver assets or command plan changed; use a new cohort")
    else:
        # Only the explicit reuse mode authenticates existing data and both
        # baseline ensembles. It must never adopt unrelated evaluation results.
        if plan.get("reused_models"):
            occupied = any((root / name).exists() for name in (
                "ensemble_metrics.json", "optimization_risk_8starts_3sigma", "selection_all_candidates_su2"))
        else:
            occupied = any((root / name).exists() for name in ("manifest.json", "protocol.json", "subsets", "training"))
            if is_main(root):
                occupied |= any((fno_root(root) / name).exists() for name in (
                    "train.npz", "validation.npz", "subsets", "training"))
        if occupied:
            raise ValueError("Cohort contains outputs without a controller freeze; choose a fresh directory")
        write(destination, document)
    return document


def verify_inputs(document):
    changed = [path for path, expected in document["sha256"].items()
               if not Path(path).is_file() or digest(path) != expected]
    if changed:
        raise ValueError(f"Frozen experiment inputs changed: {changed}")


def validate_subsets(root):
    plan = read(root / "subsets/subset_plan.json")
    if plan.get("schema_version") != 2 or plan.get("training_layout") != "three_neighbors_without_base":
        raise ValueError("Existing subsets have a different sampling protocol")
    paths = [root / "subsets/subset_plan.json"]
    for key, filename in (("full_triples", "train.npz"), ("fno_pool", "fno_train.npz"),
                          ("validation", "validation.npz"), ("test", "test.npz"), ("config", "config.input.json")):
        if digest(raw_path(root, filename)) != plan["source_sha256"][key]:
            raise ValueError(f"Subset source hash changed: {filename}")
    if digest(raw_path(root, "fno_validation.npz")) != plan["source_sha256"]["fno_validation"]:
        raise ValueError("Subset FNO validation source hash changed")
    for scale in SCALES:
        row = plan["scales"][str(scale)]
        if row["diol_triples"] != 1024 * scale or row["output_points"] != 3072 * scale:
            raise ValueError("Subset scale counts changed")
        for arm in ("diol", "output"):
            directory = subset_path(root / "subsets", f"x{scale}/{arm}")
            for filename, expected in (("train.npz", row["train_sha256"][arm]),
                    ("validation.npz", plan["source_sha256"]["fno_validation" if arm == "output" else "validation"]),
                    ("test.npz", plan["source_sha256"]["test"]),
                    ("config.input.json", plan["source_sha256"]["config"])):
                path = directory / filename
                if digest(path) != expected:
                    raise ValueError(f"Published subset hash changed: {path}")
                paths.append(path)
    return paths


def output_paths(root, stage):
    frozen_path = root / "pipeline/frozen_inputs.json"
    frozen_plan = local_plan(read(frozen_path)["plan"]) if frozen_path.is_file() else {}
    model_selection = frozen_plan.get("model_selection", {})
    if stage in {"evaluate", "test_plots", "summary_plots", "search", "verify_all"}:
        root = Path(frozen_plan.get("results_root", root))
    if stage == "generate":
        manifest = read(root / "manifest.json")
        if (manifest.get("training_layout") != "three_neighbors_without_base"
                or manifest.get("training_triples") != 8192 or manifest.get("fno_points") != 24576
                or manifest.get("training_successful_endpoint_labels") != 49152):
            raise ValueError("Generation did not complete the approved training dataset")
        paths = data_files(root)
        if digest(root / "protocol.json") != manifest["protocol_sha256"]:
            raise ValueError("Generation protocol hash changed")
        splits = ["train", "fno_train", "validation", "fno_validation", "test"]
        for split in splits:
            if digest(raw_path(root, f"{split}.npz")) != manifest["splits"][split]["sha256"]:
                raise ValueError(f"Generated split hash changed: {split}")
    elif stage == "subsets":
        paths = validate_subsets(root)
    elif stage in ("train", "train_diol"):
        from .evaluate_ensembles import authenticate_checkpoint, model_root

        paths = []
        arms = ARMS if stage == "train" else ("diol",)
        subset_plan = read(Path(frozen_plan["data_root"]) / "subsets/subset_plan.json")
        for scale in SCALES:
            for arm in arms:
                training = model_root(arm, model_selection["training_root"],
                                      model_selection["baseline_training_root"], model_selection["dt_training_root"])
                data_arm = "output" if arm == "output" else "diol"
                validation = "fno_validation" if arm == "output" else "validation"
                for seed in SEEDS:
                    run = training / f"x{scale}/{arm}/seed{seed}"
                    directory = run / arm
                    authenticate_checkpoint(directory / "best.pt", arm=arm, seed=seed,
                        linearization_point=model_selection["linearization_point"], expected_data_hashes={
                            "train": subset_plan["scales"][str(scale)]["train_sha256"][data_arm],
                            "validation": subset_plan["source_sha256"][validation],
                            "test": subset_plan["source_sha256"]["test"]})
                    paths.extend(directory / name for name in ("best.pt", "last.pt", "metrics.json", "history.json"))
                    paths.append(run / "config.resolved.json")
    elif stage == "evaluate":
        path = root / "ensemble_metrics.json"
        document = read(path)
        if "training_root" in document and saved_path(document["training_root"]) != Path(document["training_root"]):
            document = relocate_records(document, legacy=True)
        if set(document["groups"]) != {str(s) for s in SCALES} or any(
                set(document["groups"][str(s)]) != set(ARMS) for s in SCALES):
            raise ValueError("Ensemble evaluation did not cover all twelve groups")
        if "linearization_point" in model_selection:
            from .evaluate_ensembles import validate_evaluation_algorithm
            validate_evaluation_algorithm(document, model_selection["linearization_point"])
            if any(document.get(key) != model_selection[key] for key in
                   ("training_root", "baseline_training_root", "dt_training_root")):
                raise ValueError("Evaluation model roots differ from the frozen mixed-model selection")
            if document.get("test_sha256") != digest(Path(frozen_plan["data_root"]) / "test.npz"):
                raise ValueError("Evaluation test differs from the frozen cohort")
        paths = [path]
    elif stage == "test_plots":
        paths = [root / "figures" / name for name in ("NACA_test_error_mean_std.png", "NACA_test_error_statistics.csv")]
    elif stage == "summary_plots":
        paths = [root / "figures" / name for name in SUMMARY_FILES]
    elif stage == "search":
        directory = root / "optimization_risk_8starts_3sigma"
        document = read(directory / "frozen_searches.json")
        paths = [directory / "frozen_searches.json"]
        for scale in SCALES:
            for arm in ARMS:
                path = directory / f"x{scale}/{arm}/search.json"
                if digest(path) != document["searches"][str(scale)][arm]["search_sha256"] or len(read(path)["records"]) != 8:
                    raise ValueError(f"Frozen search is incomplete: {path}")
                paths.append(path)
    elif stage == "verify_all":
        directory = root / "selection_all_candidates_su2"
        report = read(directory / "selection_report.json")
        if report.get("status") != "complete" or report.get("candidate_count") != 96 or report.get("group_count") != 12:
            raise ValueError("All-candidate SU2 verification is incomplete")
        paths = [directory / "selection_report.json", directory / "plan.json"]
        paths.extend(sorted(directory.glob("x*/*/start_*/result.json")))
        if len(paths) != 98:
            raise ValueError("Expected all 96 SU2 endpoint result records")
    else:
        raise ValueError(f"Unknown pipeline stage: {stage}")
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError(f"Missing outputs after {stage}")
    return paths


def _output_name(root, path):
    """Use a relative name in every receipt, including the shared sibling."""
    if is_main(root) and path.is_relative_to(fno_root(root)):
        return "fno/" + path.relative_to(fno_root(root)).as_posix()
    return path.relative_to(root).as_posix()


def finish_stage(root, stage):
    paths = output_paths(root, stage["name"])
    record = {"stage": stage, "finished_at": now(),
              "outputs_sha256": {_output_name(root, p): digest(p) for p in paths}}
    write(root / "pipeline/stages" / (stage["name"] + ".json"), record)


def completed_stage(root, stage):
    marker = root / "pipeline/stages" / (stage["name"] + ".json")
    if not marker.exists():
        return False
    record = read(marker)
    archived = read(root / "pipeline/frozen_inputs.json")["plan"]
    original = next((s for s in archived["stages"] if s["name"] == stage["name"]), None)
    old_root = Path(archived["root"])
    moved = old_root != root and saved_path(old_root) == root
    if (record["stage"] != original
            or (relocate_records(original, legacy=True) if moved else original) != stage):
        raise ValueError("Completed stage command changed")
    # Rebuild expected locations from the experiment. Never follow arbitrary
    # relative names from the receipt, including for sibling FNO outputs.
    hashes = record["outputs_sha256"]
    if moved:
        hashes = {_output_name(root, saved_path(old_root / key)): value for key, value in hashes.items()}
    outputs = {_output_name(root, path): path for path in output_paths(root, stage["name"])}
    if set(hashes) != set(outputs) or len(hashes) != len(record["outputs_sha256"]):
        raise ValueError(f"Completed scientific stage has incomplete output hashes: {stage['name']}")
    for relative, path in outputs.items():
        allowed_root = fno_root(root) if is_main(root) and relative.startswith("fno/") else root
        if not path.resolve().is_relative_to(allowed_root) or not path.is_file() or digest(path) != hashes[relative]:
            raise ValueError(f"Completed stage output changed: {relative}")
    return True


def completed_scientific_run(plan):
    """Authenticate finished scientific outputs without rerunning or rewriting them.

    Plot files may be redrawn with new fonts or layouts. The saved code hashes
    remain the provenance of the finished run, rather than requirements on the
    current reader. Incomplete pipelines continue to use the strict freeze.
    """
    root = Path(plan["root"])
    status_path = root / "experiment_status.json"
    if not status_path.is_file():
        return None
    status = read(status_path)
    if status.get("status") != "complete":
        return None
    frozen = read(root / "pipeline/frozen_inputs.json")
    saved_plan = local_plan(frozen["plan"])
    identity = lambda value: {key: item for key, item in value.items() if key != "stages"}
    if frozen.get("schema_version") != 1 or identity(saved_plan) != identity(plan):
        raise ValueError("Completed experiment scientific plan changed")
    scientific = lambda value: [stage for stage in value["stages"]
                                if not stage["name"].endswith("_plots")]
    stages = scientific(plan)
    if scientific(saved_plan) != stages:
        raise ValueError("Completed experiment scientific stage command changed")
    if any(stage["name"] not in status.get("completed_stages", []) for stage in stages):
        raise ValueError("Complete status does not cover every scientific stage")
    hashes = frozen["sha256"]
    if saved_plan is not frozen["plan"]:
        hashes = relocate_records(hashes, legacy=True)
        if len(hashes) != len(frozen["sha256"]):
            raise ValueError("Conflicting historical experiment input hashes")
    required_assets = {str(Path(path).resolve()) for path in plan["assets"].values()}
    if not required_assets.issubset(hashes):
        raise ValueError("Completed experiment lacks its frozen configuration or solver assets")
    code_roots = {(ROOT / "script/NACA").resolve(), (ROOT / "src").resolve()}
    for name, expected in hashes.items():
        path = Path(name).resolve()
        if (not isinstance(expected, str) or len(expected) != 64
                or any(char not in "0123456789abcdef" for char in expected)):
            raise ValueError("Invalid recorded experiment input hash")
        if path.parent in code_roots and path.suffix == ".py":
            continue  # Keep the producing implementation's identity in the original freeze.
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Frozen experiment inputs changed: {path}")
    for stage in stages:
        if not completed_stage(root, stage):
            raise ValueError(f"Completed scientific stage marker is missing: {stage['name']}")
    if any(stage["name"] == "verify_all" for stage in stages):
        from .verify_all_candidates import verify_all

        results = Path(plan.get("results_root", root))
        verify_all(Path(plan["data_root"]), results / "optimization_risk_8starts_3sigma",
                   results / "selection_all_candidates_su2", verify_only=True, **plan["model_selection"])
    if saved_plan is not frozen["plan"]:
        status = relocate_records(status, legacy=True)
    return {**status, "reuse_mode": "completed_scientific_stages",
            "authenticated_scientific_stages": [stage["name"] for stage in stages],
            "plot_artifacts_revalidated": False}


def verify_completed(root):
    """Rebuild the expected plan and check completed stages without scheduling jobs."""
    root = safe_root(root)
    saved = local_plan(read(root / "pipeline/frozen_inputs.json")["plan"])
    if Path(saved["root"]) != root:
        raise ValueError("Frozen experiment root differs from the requested directory")
    args = parser().parse_args(["--root", str(root), "--device", saved["device"]])
    if saved.get("reused_models"):
        args.existing_data_root = Path(saved["data_root"])
        args.train_only = saved.get("train_only", False)
        args.baseline_training_root = Path(saved["model_selection"]["baseline_training_root"])
        args.dt_training_root = Path(saved["model_selection"]["dt_training_root"])
    else:
        assets = saved["assets"]
        args.config = Path(assets["config"])
        args.su2_bin_dir = Path(assets["SU2_CFD"]).parent
        args.su2_template = Path(assets["template"])
        args.su2_mesh = Path(assets["mesh"])
        if "reuse_manifest.json" in assets:
            args.reuse_training_from = Path(assets["reuse_manifest.json"]).parent
    if saved.get("reused_models") and saved["model_selection"]["linearization_point"] == LEGACY_POINT:
        plan = build_retraining_plan(args, point=LEGACY_POINT)
    else:
        plan = build_plan(args)
    result = completed_scientific_run(plan)
    if result is None:
        raise ValueError("No completed experiment to verify")
    return {"status": "verified", "root": str(root), "models": plan["models"],
            "candidates": plan["verification_candidates"], "training_runs": 0, "su2_calls": 0,
            "authenticated_scientific_stages": result["authenticated_scientific_stages"]}


@contextmanager
def pipeline_lock(root):
    path = root / "pipeline/controller.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        if not handle.read(1):
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def environment(root):
    env = os.environ.copy()
    cache = root / "pipeline_cache"
    for child in ("tmp", "matplotlib"):
        (cache / child).mkdir(parents=True, exist_ok=True)
    env.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MPLCONFIGDIR=str(cache / "matplotlib"),
               TEMP=str(cache / "tmp"), TMP=str(cache / "tmp"), TMPDIR=str(cache / "tmp"))
    return env


def run_stage(root, stage, publish):
    # Prefix publication is atomic. If a crash occurred after publication but
    # before the controller marker, authenticate it rather than overwrite it.
    if stage["name"] == "subsets" and (root / "subsets/subset_plan.json").exists():
        validate_subsets(root)
        return
    log = root / "pipeline_logs" / (stage["name"] + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", buffering=1) as stream:
        stream.write(f"\n[{now()}] {json.dumps(stage['command'])}\n")
        child = subprocess.Popen(stage["command"], cwd=ROOT, env=environment(root), stdout=stream,
                                 stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        publish(child_pid=child.pid, log=str(log))
        try:
            while child.poll() is None:
                frozen = read(root / "pipeline/frozen_inputs.json")["plan"]
                reused = int(frozen.get("reused_models", 0))
                arms = ("diol",) if reused else ARMS
                count = sum(1 for arm in arms for _ in Path(frozen["model_versions"][arm]["root"]).glob(
                    f"x*/{arm}/seed*/{arm}/metrics.json"))
                publish(completed_new_models=count, reused_models=reused, completed_models=count + reused)
                time.sleep(10)
            if child.returncode:
                raise RuntimeError(f"Stage {stage['name']} exited {child.returncode}; inspect {log}")
        finally:
            if child.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], capture_output=True, check=False)
                else:
                    child.terminate()
                child.wait(timeout=30)
            publish(child_pid=None)


def run(plan):
    completed = completed_scientific_run(plan)
    if completed is not None:
        print("Reused completed scientific stages after read-only authentication; plot files were not frozen again.",
              flush=True)
        return completed
    root = Path(plan["root"])
    status_path = root / "experiment_status.json"
    state = {"schema_version": 1, "status": "starting", "pid": os.getpid(), "started_at": now(),
             "root": str(root), "expected_models": plan.get("models", 60),
             "expected_candidates": plan.get("verification_candidates", 96), "completed_stages": [],
             "expected_new_models": plan.get("trained_models", 60),
             "reused_models": plan.get("reused_models", plan.get("reused_fno_models", 0)), "completed_new_models": 0,
             **({"model_versions": plan["model_versions"]} if "model_versions" in plan else {}),
             "search_bound": .0025, "risk_multiplier": 3, "training_time": .0025, "neighbors": 3}
    def publish(**updates):
        state.update(updates, updated_at=now())
        write(status_path, state)
    with pipeline_lock(root):
        frozen = freeze(plan)
        try:
            publish()
            for stage in plan["stages"]:
                verify_inputs(frozen)
                publish(status="running", stage=stage["name"])
                if not completed_stage(root, stage):
                    print(f"[{now()}] Starting {stage['name']}", flush=True)
                    run_stage(root, stage, publish)
                    verify_inputs(frozen)
                    finish_stage(root, stage)
                else:
                    print(f"[{now()}] Verified completed stage: {stage['name']}", flush=True)
                state["completed_stages"].append(stage["name"])
                publish()
            publish(status="complete", stage=None, pid=None, completed_models=plan.get("models", 60),
                    completed_new_models=plan.get("trained_models", 60), finished_at=now())
        except BaseException as error:
            publish(status="failed", pid=None, error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
            raise
    return state


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    result.add_argument("--config", type=Path, default=ROOT / "script/NACA/configs/naca_normalized_test.json")
    result.add_argument("--su2-bin-dir", type=Path)
    result.add_argument("--su2-template", type=Path)
    result.add_argument("--su2-mesh", type=Path)
    result.add_argument("--reuse-training-from", type=Path, help="Reuse authenticated original training labels; regenerate all held-out splits")
    result.add_argument("--existing-data-root", type=Path,
                        help="Reuse sealed labels, FNO and DT checkpoints and train the transported-chord model")
    result.add_argument("--train-only", action="store_true",
                        help="With --existing-data-root, stop after the selected training stages; no evaluation, optimization or SU2")
    result.add_argument("--baseline-training-root", type=Path,
                        help="Output-only FNO baseline root for --existing-data-root")
    result.add_argument("--dt-training-root", type=Path,
                        help="Completed Gaussian-reference DT models to reuse with transported_chord")
    result.add_argument("--linearization-point", choices=(CHORD_POINT,), default=CHORD_POINT)
    result.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    modes = result.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Validate paths and print commands without generating data or training")
    modes.add_argument("--verify-only", action="store_true",
                       help="Verify completed scientific results in --root without writing or launching jobs")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.verify_only:
        root = args.existing_data_root if args.root == DEFAULT_ROOT and args.existing_data_root else args.root
        result = verify_completed(root)
        print(json.dumps(result, indent=2))
        return result
    plan = build_plan(args)
    check = preflight_environment(plan)
    if args.dry_run:
        print(json.dumps({"plan": plan, "preflight": check}, indent=2))
    else:
        run(plan)


if __name__ == "__main__":
    main()
