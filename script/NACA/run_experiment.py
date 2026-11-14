"""Resume the fresh M=3, t=0.0025 data/training/small-box optimization pipeline.

All products belong to one dedicated cohort. The controller freezes code,
configuration and solver assets, and hashes every completed stage's outputs.
It never imports completed experiments or runs a direct SU2 reference search.
"""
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

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = ROOT / "data/NACA/data/m3_t2p5e-3"
SCALES = (1, 2, 4, 8)
ARMS = ("diol", "diol_dt", "output")
SEEDS = tuple(range(20260920, 20260925))


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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


def build_plan(args):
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
    neighbors = configuration.get("training_neighbors_without_base", {})
    if (neighbors.get("enabled") is not True or neighbors.get("count") != 3
            or neighbors.get("time") != .0025 or neighbors.get("fno_points") != 24576
            or configuration["data"]["local_pair_triples"]["train"] != 8192):
        raise ValueError("The full controller requires the approved M=3, t=0.0025 four-scale protocol")
    subsets, training = root / "subsets", root / "training"
    search = root / "optimization_risk_8starts_3sigma"
    selection = root / "selection_all_candidates_su2"
    base = [sys.executable, "-B", "-u", "-m"]
    def command(module, *arguments):
        return base + ["script.NACA." + module] + [str(arg) for arg in arguments]
    stages = [
        {"name": "generate", "command": command("generate_data", "--config", config, "--output-dir", root,
            "--su2-bin-dir", Path(args.su2_bin_dir).resolve(), "--su2-template", assets["template"], "--su2-mesh", assets["mesh"])},
        {"name": "subsets", "command": command("data_utility", "subsets", "--source-triples", root / "train.npz",
            "--fno-pool", root / "fno_train.npz", "--validation-npz", root / "validation.npz",
            "--test-npz", root / "test.npz", "--config", root / "config.input.json", "--output-root", subsets)},
        {"name": "train", "command": command("train_fno", "--all", "--epochs", 500,
            "--device", args.device, "--data-root", subsets, "--output-root", training)},
        {"name": "evaluate", "command": command("evaluate_ensembles", "--device", args.device,
            "--data-root", subsets, "--training-root", training, "--output", root / "ensemble_metrics.json")},
        {"name": "test_plots", "command": command("plot_results", "--test_error", "--evaluation", root / "ensemble_metrics.json",
            "--training-root", training, "--test-npz", root / "test.npz", "--output-dir", root / "figures")},
        {"name": "search", "command": command("optimize_risk", "search", "--data-root", root,
            "--output-root", search, "--risk-multiplier", 3, "--device", args.device)},
        {"name": "verify_all", "command": command("verify_all_candidates", "--data-root", root,
            "--search-root", search, "--output-root", selection)},
    ]
    return {"schema_version": 1, "root": str(root), "repository": str(ROOT.resolve()),
            "config": str(config), "device": args.device, "assets": {k: str(v) for k, v in assets.items()},
            "neighbors": 3, "training_time": .0025, "base_used_in_training": False,
            "scales": list(SCALES), "sample_sizes": [3072 * scale for scale in SCALES],
            "arms": list(ARMS), "seeds": list(SEEDS), "models": 60, "ensemble_groups": 12,
            "search_bound": .0025, "risk_multiplier": 3, "search_starts_per_group": 8,
            "verification_candidates": 96, "stages": stages}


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
        # Existing generated data without this controller's freeze is not adopted.
        if any((root / name).exists() for name in ("manifest.json", "protocol.json", "subsets", "training")):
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
        if digest(root / filename) != plan["source_sha256"][key]:
            raise ValueError(f"Subset source hash changed: {filename}")
    for scale in SCALES:
        row = plan["scales"][str(scale)]
        if row["diol_triples"] != 1024 * scale or row["output_points"] != 3072 * scale:
            raise ValueError("Subset scale counts changed")
        for arm in ("diol", "output"):
            directory = root / f"subsets/x{scale}/{arm}"
            for filename, expected in (("train.npz", row["train_sha256"][arm]),
                    ("validation.npz", plan["source_sha256"]["validation"]),
                    ("test.npz", plan["source_sha256"]["test"]),
                    ("config.input.json", plan["source_sha256"]["config"])):
                path = directory / filename
                if digest(path) != expected:
                    raise ValueError(f"Published subset hash changed: {path}")
                paths.append(path)
    return paths


def output_paths(root, stage):
    if stage == "generate":
        manifest = read(root / "manifest.json")
        if (manifest.get("training_layout") != "three_neighbors_without_base"
                or manifest.get("training_triples") != 8192 or manifest.get("fno_points") != 24576
                or manifest.get("training_successful_endpoint_labels") != 49152):
            raise ValueError("Generation did not complete the approved training dataset")
        paths = [root / name for name in ("manifest.json", "protocol.json", "config.input.json",
                                          "train.npz", "fno_train.npz", "validation.npz", "test.npz")]
        if digest(root / "protocol.json") != manifest["protocol_sha256"]:
            raise ValueError("Generation protocol hash changed")
        for split in ("train", "fno_train", "validation", "test"):
            if digest(root / f"{split}.npz") != manifest["splits"][split]["sha256"]:
                raise ValueError(f"Generated split hash changed: {split}")
    elif stage == "subsets":
        paths = validate_subsets(root)
    elif stage == "train":
        paths = []
        for scale in SCALES:
            for arm in ARMS:
                for seed in SEEDS:
                    run = root / f"training/x{scale}/{arm}/seed{seed}"
                    directory = run / arm
                    metrics, history = read(directory / "metrics.json"), read(directory / "history.json")
                    if (metrics.get("method") != arm or metrics.get("seed") != seed or len(history) != 500
                            or metrics["checkpoint_sha256"] != digest(directory / "best.pt")):
                        raise ValueError(f"Incomplete or inconsistent trained model: {directory}")
                    paths.extend(directory / name for name in ("best.pt", "last.pt", "metrics.json", "history.json"))
                    paths.append(run / "config.resolved.json")
    elif stage == "evaluate":
        path = root / "ensemble_metrics.json"
        document = read(path)
        if set(document["groups"]) != {str(s) for s in SCALES} or any(
                set(document["groups"][str(s)]) != set(ARMS) for s in SCALES):
            raise ValueError("Ensemble evaluation did not cover all twelve groups")
        paths = [path]
    elif stage == "test_plots":
        paths = [root / "figures" / name for name in ("NACA_test_error_mean_std.png", "NACA_test_error_statistics.csv")]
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


def finish_stage(root, stage):
    paths = output_paths(root, stage["name"])
    record = {"stage": stage, "finished_at": now(),
              "outputs_sha256": {p.relative_to(root).as_posix(): digest(p) for p in paths}}
    write(root / "pipeline/stages" / (stage["name"] + ".json"), record)


def completed_stage(root, stage):
    marker = root / "pipeline/stages" / (stage["name"] + ".json")
    if not marker.exists():
        return False
    record = read(marker)
    if record["stage"] != stage:
        raise ValueError("Completed stage command changed")
    for relative, expected in record["outputs_sha256"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or digest(path) != expected:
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
    saved_plan = frozen["plan"]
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
        expected = {path.relative_to(root).as_posix() for path in output_paths(root, stage["name"])}
        marker = read(root / "pipeline/stages" / (stage["name"] + ".json"))
        if set(marker["outputs_sha256"]) != expected:
            raise ValueError(f"Completed scientific stage has incomplete output hashes: {stage['name']}")
    if any(stage["name"] == "verify_all" for stage in stages):
        from .verify_all_candidates import verify_all

        verify_all(root, root / "optimization_risk_8starts_3sigma",
                   root / "selection_all_candidates_su2")
    return {**status, "reuse_mode": "completed_scientific_stages",
            "authenticated_scientific_stages": [stage["name"] for stage in stages],
            "plot_artifacts_revalidated": False}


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
                count = len(list((root / "training").glob("x*/*/seed*/*/metrics.json")))
                publish(completed_models=count)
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
             "root": str(root), "expected_models": 60, "expected_candidates": 96, "completed_stages": [],
             "search_bound": .0025, "risk_multiplier": 3, "training_time": .0025, "neighbors": 3}
    def publish(**updates):
        state.update(updates, updated_at=now())
        write(status_path, state)
    with pipeline_lock(root):
        try:
            frozen = freeze(plan)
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
            publish(status="complete", stage=None, pid=None, completed_models=60, finished_at=now())
        except BaseException as error:
            publish(status="failed", pid=None, error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
            raise
    return state


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    result.add_argument("--config", type=Path, default=ROOT / "data/NACA/config.input.json")
    result.add_argument("--su2-bin-dir", type=Path, required=True)
    result.add_argument("--su2-template", type=Path, required=True)
    result.add_argument("--su2-mesh", type=Path, required=True)
    result.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    result.add_argument("--dry-run", action="store_true", help="Validate paths and print commands without generating data or training")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    plan = build_plan(args)
    check = preflight_environment(plan)
    if args.dry_run:
        print(json.dumps({"plan": plan, "preflight": check}, indent=2))
    else:
        run(plan)


if __name__ == "__main__":
    main()
