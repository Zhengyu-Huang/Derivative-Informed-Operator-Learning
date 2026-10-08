"""Evaluate authenticated five-member physical FNO means without PDE solves."""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
import torch
from torch import nn
from torch.func import jvp

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "script.NRD"

from .data_utility import (
    _assert_subset_arrays, _read_subset_sources, _subset_expected_arrays,
    atomic_write_json, authenticate_subsets, canonical_hash, file_sha256,
    load_subset_arrays, normalization_statistics, normalize_scale, normalize_scales,
    scale_label, scaled_triple_count,
)
from .train_utility import FEML2, load_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "data" / "NRD" / "data"
SCALES = (0.25, 0.5, 1, 2)
LEGACY_FULL_SCALES = (1, 2, 4, 8)
SEEDS = (20260920, 20260921, 20260922, 20260923, 20260924)
ARMS = ("diol", "output")
METRIC_KEYS = ("state_sample_relative_l2_mean", "jvp_sample_relative_l2_mean")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class PhysicalEnsemble(nn.Module):
    """Average physical outputs first; autodiff differentiates that same mean."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)
        if not self.members:
            raise ValueError("An ensemble needs at least one member")

    def forward(self, fields):
        result = self.members[0](fields)
        for member in self.members[1:]:
            result = result + member(fields)
        return result / len(self.members)


def evaluate_ensemble(ensemble, fields, states, metric, beta, batch_size=16):
    """Mean-prediction errors and sample predictive spread on the same inputs.

    Spread is the pointwise sample standard deviation of five physical member
    predictions (denominator 4), followed by a relative FE L2 norm per input.
    It is neither the standard deviation of member errors nor a standard error
    of the ensemble mean. All endpoints count equally; JVPs use each center.
    """
    if len(ensemble.members) != 5:
        raise ValueError("Evaluation requires exactly five ensemble members")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    fields, states = torch.as_tensor(fields), torch.as_tensor(states)
    if (fields.ndim != 4 or fields.shape[1] != 3 or fields.shape != states.shape
            or not len(fields) or not torch.isfinite(fields).all() or not torch.isfinite(states).all()):
        raise ValueError("Evaluation requires matching finite nonempty [batch,3,x,y] triples")
    reference = next(ensemble.parameters(), None)
    if reference is None:
        reference = next(ensemble.buffers(), fields)
    device, dtype = reference.device, reference.dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Evaluation model must use float32 or float64 real fields")
    errors, spreads = {key: [] for key in METRIC_KEYS}, {key: [] for key in METRIC_KEYS}
    modes = [member.training for member in ensemble.members]
    was_training = ensemble.training
    ensemble.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(fields), batch_size):
                a = fields[start:start + batch_size].to(device=device, dtype=dtype)
                u = states[start:start + batch_size].to(device=device, dtype=dtype)
                points = a.flatten(0, 1)
                predictions = torch.stack([member(points) for member in ensemble.members])
                direction = (a[:, 2] - a[:, 1]) / beta
                tangents = torch.stack([jvp(member, (a[:, 0],), (direction,))[1]
                                        for member in ensemble.members])
                targets = (u.flatten(0, 1), (u[:, 2] - u[:, 1]) / beta)
                for key, values, target in zip(METRIC_KEYS, (predictions, tangents), targets):
                    if values.shape != (5, *target.shape) or not torch.isfinite(values).all():
                        raise FloatingPointError(f"Invalid member predictions for {key}")
                    denominator = metric.norm(target).clamp_min(torch.finfo(dtype).eps)
                    relative = metric.norm(values.mean(0) - target) / denominator
                    relative_spread = metric.norm(values.std(dim=0, correction=1)) / denominator
                    if not torch.isfinite(relative).all() or not torch.isfinite(relative_spread).all():
                        raise FloatingPointError(f"Nonfinite ensemble metric: {key}")
                    errors[key].append(relative.cpu().double())
                    spreads[key].append(relative_spread.cpu().double())
    finally:
        ensemble.train(was_training)
        for member, mode in zip(ensemble.members, modes):
            member.train(mode)
    return {"test_metrics": {key: float(torch.cat(values).mean()) for key, values in errors.items()},
            "test_member_prediction_std": {key: float(torch.cat(values).mean()) for key, values in spreads.items()}}


def _authenticate_materialized_groups(subsets_root, plan, scales, fingerprint):
    """Bind current exports to the historical source prefixes, without a cache.

    Checkpoints predate these NPZ exports. Their frozen source fingerprint and
    normalization provide the bridge; the export hashes are new audit evidence.
    """
    spec = plan["specification"]
    if spec["source_fingerprint"] != fingerprint:
        raise ValueError("Subset source fingerprint mismatch")
    source = _read_subset_sources(spec)
    bindings, test_files = {}, {}
    try:
        for scale in scales:
            label = scale_label(scale)
            for arm in ARMS:
                prefix = f"x{label}/{arm}"
                configuration = f"{prefix}/config.json"
                subset_config = _read_json(subsets_root / configuration)
                files = {}
                for split in ("train", "validation", "test"):
                    relative = f"{prefix}/{split}.npz"
                    _assert_subset_arrays(subsets_root / relative,
                        _subset_expected_arrays(source, spec, label, arm, split))
                    files[split] = {"file": relative, "sha256": plan["files"][relative]["sha256"]}
                    if split == "test":
                        test_files[relative] = files[split]["sha256"]
                fields, states = load_subset_arrays(subsets_root, scale, arm, "train")
                normalization = {key: float(np.float32(value)) for key, value in
                                 normalization_statistics(fields, states).items()}
                del fields, states
                bindings[(scale, arm)] = {
                    "binding_method": "verified_historical_source_prefix",
                    "checkpoint_recorded_materialized_file_hashes": False,
                    "subset_plan_hash": plan["plan_hash"], "source_fingerprint": fingerprint,
                    "config_file": configuration, "config_sha256": plan["files"][configuration]["sha256"],
                    "files": files, "normalization": normalization,
                    "base_diol_triples": spec["base_diol_triples"],
                    **{key: subset_config[key] for key in ("training_samples", "training_forward_labels",
                                                          "validation_triples", "test_triples")}}
    finally:
        del source
    if len(set(test_files.values())) != 1:
        raise ValueError("All selected arm/scale test files must have identical hashes")
    return bindings, test_files


def _selection(scales, seeds, allow_incomplete_training):
    scales, seeds = normalize_scales(scales), tuple(seeds)
    if len(seeds) != 5 or len(set(seeds)) != 5 or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds):
        raise ValueError("Every ensemble requires five distinct nonnegative integer seeds")
    if not allow_incomplete_training and seeds != SEEDS:
        raise ValueError("Formal evaluation requires the five frozen training seeds")
    return scales, seeds


def load_ensemble_members(training_root, scale, arm, seeds=SEEDS, *, device="cpu",
                          dtype=torch.float32, dataset_fingerprint=None,
                          allow_incomplete_training=False, subset_binding=None):
    """Authenticate completed runs and load their frozen best checkpoints.

    The smoke option permits completed shorter runs, never an in-progress run.
    Each returned source record binds checkpoint, metrics and optional history.
    """
    scale = normalize_scale(scale)
    if arm not in ARMS:
        raise ValueError("Unsupported training arm or scale")
    seeds = tuple(seeds)
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("An ensemble requires exactly five distinct seeds")
    if not allow_incomplete_training and seeds != SEEDS:
        raise ValueError("Formal evaluation requires the five frozen training seeds")
    root = Path(training_root).resolve()
    members, records = [], []
    expected_configuration = None
    fingerprint = dataset_fingerprint
    for seed in seeds:
        run_dir = root / f"x{scale_label(scale)}" / arm / f"seed{seed}"
        metrics_path, checkpoint_path = run_dir / "metrics.json", run_dir / "best.pt"
        protocol_path, history_path = run_dir / "protocol.json", run_dir / "history.json"
        missing = [str(path) for path in (metrics_path, checkpoint_path, protocol_path, history_path) if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing ensemble inputs: " + ", ".join(missing))
        metrics = _read_json(metrics_path)
        epochs = metrics.get("epochs")
        if (metrics.get("status") != "complete" or isinstance(epochs, bool)
                or not isinstance(epochs, int) or epochs < 1
                or metrics.get("completed_epochs") != epochs
                or (not allow_incomplete_training and epochs != 500)):
            raise ValueError(f"Training run is not complete at the required epoch count: {run_dir}")
        if metrics.get("best_checkpoint") != "best.pt":
            raise ValueError(f"Unexpected best-checkpoint path: {metrics_path}")
        checksum = file_sha256(checkpoint_path)
        if checksum != metrics.get("best_checkpoint_sha256"):
            raise ValueError(f"Best checkpoint checksum mismatch: {checkpoint_path}")
        model, checkpoint = load_checkpoint(checkpoint_path, device=device, dtype=dtype)
        protocol = checkpoint["protocol"]
        envelope = _read_json(protocol_path)
        if (envelope.get("protocol") != protocol
                or envelope.get("protocol_hash") != canonical_hash(protocol)
                or envelope.get("protocol_hash") != checkpoint["protocol_hash"]):
            raise ValueError(f"Saved training protocol differs from checkpoint: {protocol_path}")
        if (protocol.get("kind") != "NRD_FNO_training" or protocol.get("schema_version") != 1
                or any(protocol.get(key) != value for key, value in
                       (("scale", scale), ("arm", arm), ("seed", seed), ("epochs", epochs)))
                or checkpoint["protocol_hash"] != metrics.get("protocol_hash")):
            raise ValueError(f"Checkpoint identity differs from its training run: {checkpoint_path}")
        if fingerprint is None:
            fingerprint = protocol.get("dataset_fingerprint")
        if not isinstance(fingerprint, dict) or protocol.get("dataset_fingerprint") != fingerprint:
            raise ValueError(f"Checkpoint dataset fingerprint mismatch: {checkpoint_path}")
        architecture = checkpoint["model_config"]
        training_config = protocol.get("training_config")
        if not isinstance(training_config, dict) or scale not in normalize_scales(training_config.get("scales", ())):
            raise ValueError(f"Checkpoint actual scale is absent from its configured schedule: {checkpoint_path}")
        if (training_config.get("model") != architecture
                or protocol.get("normalization") != checkpoint.get("normalization")):
            raise ValueError(f"Checkpoint architecture or normalization differs from its protocol: {checkpoint_path}")
        best_epoch, best_value = checkpoint.get("epoch"), checkpoint.get("validation", {}).get("total")
        history = _read_json(history_path)
        if (isinstance(best_epoch, bool) or not isinstance(best_epoch, int) or not 1 <= best_epoch <= epochs
                or best_epoch != metrics.get("best_epoch") or not isinstance(best_value, (int, float))
                or not math.isfinite(best_value) or best_value != metrics.get("best_validation_total")
                or not isinstance(history, list) or len(history) != epochs
                or any(not isinstance(row, dict) or row.get("epoch") != i + 1
                       or not isinstance(row.get("validation_total"), (int, float))
                       or not math.isfinite(row["validation_total"]) for i, row in enumerate(history))
                or min(history, key=lambda row: row["validation_total"])["epoch"] != best_epoch
                or history[best_epoch - 1]["validation_total"] != best_value):
            raise ValueError(f"Best checkpoint and completed training history disagree: {run_dir}")
        # Completed seeds may have been scheduled alongside different scales;
        # all settings that affect this member's training must still agree.
        scientific_config = {key: value for key, value in training_config.items() if key != "scales"}
        run_configuration = {"model_config": architecture, "training_config": scientific_config,
                             "normalization": protocol["normalization"],
                             "epochs": epochs, "training_samples": protocol.get("training_samples"),
                             "training_forward_labels": protocol.get("training_forward_labels")}
        if expected_configuration is None:
            expected_configuration = run_configuration
        elif run_configuration != expected_configuration:
            raise ValueError(f"Ensemble members use different training configurations: {run_dir}")
        if not allow_incomplete_training:
            expected_labels = scaled_triple_count(3072, scale)
            expected_samples = scaled_triple_count(1024 if arm == "diol" else 3072, scale)
            expected_counts = {"training_forward_labels": expected_labels, "training_samples": expected_samples}
            if any(isinstance(protocol.get(key), bool) or not isinstance(protocol.get(key), int)
                   or protocol[key] != value for key, value in expected_counts.items()):
                raise ValueError(f"Formal equal-label training budget mismatch: {run_dir}")
        if subset_binding is not None:
            if (subset_binding["source_fingerprint"] != fingerprint
                    or protocol["normalization"] != subset_binding["normalization"]
                    or any(protocol.get(key) != subset_binding[key]
                           for key in ("training_samples", "training_forward_labels"))
                    or any(training_config.get(key) != subset_binding[key]
                           for key in ("base_diol_triples", "validation_triples", "test_triples"))
                    or training_config.get("dtype") != "float32"):
                raise ValueError(f"Checkpoint does not match its authenticated training subset: {run_dir}")
            batch = training_config.get("batch_triples" if arm == "diol" else "batch_points")
            samples = subset_binding["training_samples"]
            if (isinstance(batch, bool) or not isinstance(batch, int) or batch < 1
                    or samples % batch or protocol.get("steps_per_epoch") != samples // batch):
                raise ValueError(f"Checkpoint step count differs from its training subset: {run_dir}")
        record = {"seed": seed, "scale": scale, "arm": arm, "epochs": epochs,
                  "checkpoint": str(checkpoint_path), "checkpoint_sha256": checksum,
                  "metrics_file": str(metrics_path), "metrics_sha256": file_sha256(metrics_path),
                  "protocol_hash": checkpoint["protocol_hash"], "model_config": architecture,
                  "dataset_fingerprint": fingerprint,
                  "training_samples": protocol.get("training_samples"),
                  "training_forward_labels": protocol.get("training_forward_labels"),
                  "best_epoch": metrics.get("best_epoch"),
                  "best_validation_total": metrics.get("best_validation_total"),
                  "protocol_file": str(protocol_path), "protocol_file_sha256": file_sha256(protocol_path),
                  "history_file": str(history_path), "history_sha256": file_sha256(history_path),
                  "training_code_sha256": protocol.get("code_sha256", {}),
                  "training_versions": protocol.get("versions", {})}
        if subset_binding is not None:
            record["subset_binding"] = subset_binding
        records.append(record)
        members.append(model)
    return PhysicalEnsemble(members).eval(), records


def run_evaluation(data_dir=DEFAULT_DATA, training_root=None, output_path=None, *, device="cuda",
                   scales=SCALES, seeds=SEEDS, allow_incomplete_training=False, batch_size=16, subsets_dir=None):
    """Evaluate all ensemble means on the frozen centered test triples.

    Formal evaluation requires ten complete 500-epoch best checkpoints per
    requested scale and the original 64 test triples. A subset of scales is a
    formal cohort, not smoke. ``allow_incomplete_training`` labels the whole
    result as smoke and permits completed shorter runs.
    """
    scales, seeds = _selection(scales, seeds, allow_incomplete_training)
    root = Path(data_dir).resolve()
    training_root = Path(training_root).resolve() if training_root else root / "training"
    cohort = "_".join(f"x{scale_label(scale)}" for scale in scales)
    full_cohort = set(scales) == set(SCALES)
    default_name = "ensemble_metrics.json" if full_cohort else f"ensemble_metrics_{cohort}.json"
    output_path = Path(output_path).resolve() if output_path else root / default_name
    if not full_cohort and output_path == root / "ensemble_metrics.json":
        raise ValueError("A subset-scale evaluation requires its own cohort output path")
    mode = "smoke" if allow_incomplete_training else "formal"
    if allow_incomplete_training and output_path == (DEFAULT_DATA / "ensemble_metrics.json").resolve():
        raise ValueError("Smoke ensemble evaluation requires a separate output path")
    if output_path.exists():
        existing = _read_json(output_path)
        if existing.get("mode") != mode or existing.get("scales") != list(scales):
            raise ValueError("Refusing to overwrite an evaluation artifact from a different mode or scale cohort")
    missing = [str(training_root / f"x{scale_label(scale)}" / arm / f"seed{seed}" / name)
               for scale in scales for arm in ARMS for seed in seeds
               for name in ("best.pt", "metrics.json", "protocol.json", "history.json")
               if not (training_root / f"x{scale_label(scale)}" / arm / f"seed{seed}" / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing required training files:\n" + "\n".join(missing))
    subsets_root = Path(subsets_dir).resolve() if subsets_dir is not None else root / "subsets"
    expected_counts = ({} if allow_incomplete_training else
                       {"base_diol_triples": 1024, "validation_triples": 512, "test_triples": 64})
    plan, config, fingerprint = authenticate_subsets(subsets_root, data_dir=root, scales=scales, **expected_counts)
    bindings, test_files = _authenticate_materialized_groups(subsets_root, plan, scales, fingerprint)
    # Authentication checks that every scale and arm shares these held-out IDs
    # and arrays, so the same physical test inputs serve all ensemble members.
    fields, states = load_subset_arrays(subsets_root, scales[0], "diol", "test")
    if not allow_incomplete_training and (fields.shape != (64, 3, 65, 65) or states.shape != fields.shape):
        raise ValueError("Formal evaluation requires the original 64 centered 65x65 test triples")
    t = float(config["data"]["triple_dataset"]["test_time"])
    beta = float(np.sqrt(-np.expm1(-2 * t)))
    metric = FEML2(fields.shape[-1])
    results = []
    for scale in scales:
        for arm in ARMS:
            ensemble, members = load_ensemble_members(
                training_root, scale, arm, seeds, device=device, dtype=torch.float32,
                dataset_fingerprint=fingerprint, allow_incomplete_training=allow_incomplete_training,
                subset_binding=bindings[(scale, arm)])
            evaluated = evaluate_ensemble(ensemble, fields, states, metric, beta, batch_size=batch_size)
            results.append({"scale": scale, "arm": arm, "members": members,
                            "training_forward_labels": members[0]["training_forward_labels"],
                            **evaluated})
            print(f"NRD ensemble x{scale_label(scale)} {arm}: state={evaluated['test_metrics'][METRIC_KEYS[0]]:.6g}, "
                  f"JVP={evaluated['test_metrics'][METRIC_KEYS[1]]:.6g}", flush=True)
            del ensemble
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    report = {"schema_version": 2, "kind": "NRD_five_member_physical_mean_evaluation",
              "mode": mode, "status": "complete", "data_dir": str(root), "training_root": str(training_root),
              "dataset_fingerprint": fingerprint, "scales": list(scales), "seeds": list(seeds),
              "subsets": {"directory": str(subsets_root), "plan_hash": plan["plan_hash"],
                          "test_file": f"x{scale_label(scales[0])}/diol/test.npz",
                          "test_files_sha256": test_files,
                          "binding_method": "verified_historical_source_prefix"},
              "checkpoint_count": 10 * len(scales), "pde_solves": 0,
              "test": {"triples": len(fields), "endpoint_count": 3 * len(fields), "time": t, "beta": beta,
                       "member_order": ["center", "minus", "plus"], "nodes_per_axis": fields.shape[-1]},
              "definition": {"ensemble": "arithmetic mean of five physical state predictions before computing errors",
                             "jvp": "input JVP of that physical mean at center; reference (state_plus-state_minus)/beta",
                             "state_samples": "all three endpoints from every test triple",
                             "test_metrics": "arithmetic mean of per-input relative FE P1 L2 errors of the physical ensemble mean",
                             "test_member_prediction_std": "mean over inputs of FE L2 norm of pointwise sample standard deviation of five physical member predictions, divided by target FE L2 norm",
                             "member_std_denominator": 4,
                             "normalization": "target FE L2 norm clamped below by the evaluation dtype epsilon",
                             "member_std_is_standard_error": False,
                             "subset_checkpoint_binding": "Current NPZ hashes are evaluator evidence; historical checkpoints are bound through original source fingerprint, verified source prefixes, counts and recomputed training normalization."},
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
              "code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in
                              ("evaluate_ensembles.py", "train_utility.py", "data_utility.py")},
              "results": results}
    atomic_write_json(output_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--training-root", type=Path)
    parser.add_argument("--subsets-dir", type=Path, help="Materialized subset root (default: DATA_DIR/subsets)")
    parser.add_argument("--output-path", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scales", type=float, nargs="+", default=list(SCALES),
                        help="Explicit scale cohort; defaults to 0.25 0.5 1 2")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--allow-incomplete-training", action="store_true",
                        help="Mark this result as smoke and allow complete shorter runs; --scales alone remains formal")
    args = parser.parse_args(argv)
    report = run_evaluation(args.data_dir, args.training_root, args.output_path, device=args.device,
                            scales=args.scales, seeds=args.seeds, batch_size=args.batch_size,
                            allow_incomplete_training=args.allow_incomplete_training, subsets_dir=args.subsets_dir)
    print(json.dumps({key: report[key] for key in ("status", "mode", "checkpoint_count", "test", "pde_solves")}, indent=2))
    return report


if __name__ == "__main__":
    main()
