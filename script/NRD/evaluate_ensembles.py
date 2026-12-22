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
    DEFAULT_DATA, MAIN_NAME, PROTOCOL, _assert_subset_arrays, _read_subset_plan,
    _read_subset_sources, _subset_expected_arrays, atomic_write_json, atomic_write_npz,
    authenticate_dataset, authenticate_subsets, canonical_hash, dataset_arms, file_sha256,
    fno_root, load_subset_arrays, load_test_references, normalization_statistics, normalize_scale,
    normalize_scales, normalized_protocol, relocate_records, resolve_data_dir, saved_path,
    scale_label, scaled_triple_count, subset_path, training_group_size,
)
from .train_utility import (
    FEML2, REFERENCE_POINT, centered_references, comparison_training_config,
    load_checkpoint, model_root, resolve_model_roots, selection_metadata, validate_algorithm,
)


SCALES = (0.25, 0.5, 1, 2)
SEEDS = (20260920, 20260921, 20260922, 20260923, 20260924)
ARMS = ("diol", "output")
METRIC_KEYS = ("state_sample_relative_l2_mean", "jvp_sample_relative_l2_mean")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _member_statistics(scale, arm, labels, members):
    """Across-run mean and sample standard deviation of five model test means."""
    if len(members) != 5:
        raise ValueError("Expected five trained models")
    statistics = {}
    for key in METRIC_KEYS:
        values = [member.get(key) for member in members]
        if not all(not isinstance(value, bool) and isinstance(value, (int, float))
                   and math.isfinite(value) and value >= 0 for value in values):
            raise ValueError("Member test mean relative L2 errors must be finite and nonnegative")
        values = np.asarray(values, dtype=np.float64)
        shifted = values - values[0]
        center = shifted.mean()
        variance = float(np.square(shifted - center).sum() / 4.)
        statistics[key] = {"values": values.tolist(), "mean": float(values[0] + center),
                           "sample_variance": variance, "sample_std": float(np.sqrt(variance)), "count": 5, "ddof": 1}
        if not all(math.isfinite(statistics[key][name]) for name in ("mean", "sample_variance", "sample_std")):
            raise ValueError("Nonfinite across-member test statistics")
    return {"scale": scale, "arm": arm, "training_forward_labels": labels,
            "members": members, "statistics": statistics}


def member_test_error_statistics(evaluation_report):
    """Read five saved per-model test means, then summarize across models.

    Only metrics/protocol JSON files are read. There is no model loading,
    inference, PDE solve, or dependency on pointwise prediction archives.
    """
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def positive_integer(value):
        return not isinstance(value, bool) and isinstance(value, int) and value > 0

    def authenticated_json(record, path_key, hash_key):
        path, checksum = saved_path(record[path_key]), record[hash_key]
        require(path.is_file() and file_sha256(path) == checksum, f"Member test source SHA256 mismatch: {path}")
        sources[str(path)] = checksum
        return _read_json(path), path

    report = evaluation_report
    require(isinstance(report, dict) and report.get("status") == "complete"
            and report.get("kind") == "NRD_five_member_physical_mean_evaluation",
            "Member test statistics require a completed ensemble evaluation report")
    mode = report.get("mode")
    require(mode in {"formal", "smoke"}, "Missing evaluation mode")
    scales = normalize_scales(report["scales"])
    seeds = report.get("seeds")
    require(isinstance(seeds, list) and len(seeds) == 5 and len(set(seeds)) == 5
            and all(not isinstance(seed, bool) and isinstance(seed, int) and seed >= 0 for seed in seeds),
            "Member test statistics require five distinct seeds")
    require(mode != "formal" or tuple(seeds) == SEEDS, "Formal member statistics require the five fixed seeds")
    test = report["test"]
    endpoints, jvp_count = test.get("endpoint_count"), test.get("jvp_count", test.get("triples"))
    require(test.get("heldout_protocol") == PROTOCOL, "Unsupported held-out evaluation protocol")
    centers_only = True
    require(positive_integer(endpoints) and positive_integer(jvp_count)
            and endpoints == jvp_count and test.get("triples") == jvp_count,
            "Inconsistent evaluation test sample counts")
    require(mode != "formal" or (endpoints, jvp_count) == (512,512), "Formal member statistics have unexpected test counts")
    if centers_only:
        require(test.get("generated_labels") == 3*jvp_count and test.get("evaluated_outputs") == jvp_count,
                "Generated and evaluated test counts disagree")
    rows = report.get("results")
    require(isinstance(rows, list) and report.get("checkpoint_count") == 5 * len(rows),
            "Evaluation checkpoint count differs from its groups")
    expected_groups = {(scale, arm) for scale in scales for arm in ARMS}
    actual_groups = [(normalize_scale(row["scale"]), row["arm"]) for row in rows]
    require(len(actual_groups) == len(set(actual_groups)) and set(actual_groups) == expected_groups,
            "Missing, duplicate, or unexpected member-statistics groups")
    sources, results = {}, []
    for row, (scale, arm) in zip(rows, actual_groups):
        members = row.get("members")
        require(isinstance(members, list) and len(members) == 5
                and {member.get("seed") for member in members} == set(seeds)
                and all(not isinstance(member.get("seed"), bool) for member in members),
                f"Expected five distinct members for x{scale_label(scale)}/{arm}")
        labels = row.get("training_forward_labels")
        require(positive_integer(labels) and (mode != "formal" or labels == scaled_triple_count(3072, scale)),
                "Invalid member-statistics training budget")
        saved_members = []
        for member in members:
            seed = member["seed"]
            require(normalize_scale(member.get("scale")) == scale and member.get("arm") == arm,
                    "Evaluation member belongs to a different scale or arm")
            metrics, metrics_path = authenticated_json(member, "metrics_file", "metrics_sha256")
            envelope, protocol_path = authenticated_json(member, "protocol_file", "protocol_file_sha256")
            protocol = envelope.get("protocol")
            require(isinstance(protocol, dict) and envelope.get("protocol_hash") == canonical_hash(protocol)
                    == member.get("protocol_hash") == metrics.get("protocol_hash"), "Member test protocol identity mismatch")
            require(protocol.get("kind") == "NRD_FNO_training" and protocol.get("schema_version") == 1
                    and normalize_scale(protocol.get("scale")) == scale
                    and protocol.get("arm") == arm and protocol.get("seed") == seed,
                    "Saved test metrics belong to a different training member")
            validate_algorithm(protocol, arm)
            require(protocol.get("dataset_fingerprint") == member.get("dataset_fingerprint") == report.get("dataset_fingerprint")
                    and isinstance(report.get("dataset_fingerprint"), dict), "Member test dataset fingerprint mismatch")
            epochs = metrics.get("epochs")
            require(metrics.get("status") == "complete" and positive_integer(epochs)
                    and metrics.get("completed_epochs") == epochs == member.get("epochs") == protocol.get("epochs")
                    and (mode != "formal" or epochs == 500), "Member training is not complete at the required epoch count")
            require(protocol.get("training_forward_labels") == member.get("training_forward_labels") == labels,
                    "Member test metrics have a different training budget")
            checkpoint_path = saved_path(member["checkpoint"])
            require(metrics_path.name == "metrics.json" and protocol_path == metrics_path.with_name("protocol.json")
                    and checkpoint_path == metrics_path.with_name("best.pt")
                    and metrics.get("best_checkpoint") == "best.pt"
                    and isinstance(member.get("checkpoint_sha256"), str) and len(member["checkpoint_sha256"]) == 64
                    and metrics.get("best_checkpoint_sha256") == member["checkpoint_sha256"],
                    "Member test best-checkpoint identity mismatch")
            require(positive_integer(metrics.get("best_epoch")) and metrics["best_epoch"] <= epochs
                    and metrics["best_epoch"] == member.get("best_epoch")
                    and metrics.get("best_validation_total") == member.get("best_validation_total"),
                    "Member test best-checkpoint selection differs from the evaluation record")
            individual_test = metrics.get("test")
            require(isinstance(individual_test, dict)
                    and positive_integer(individual_test.get("endpoint_count"))
                    and positive_integer(individual_test.get("jvp_count"))
                    and individual_test["endpoint_count"] == endpoints and individual_test["jvp_count"] == jvp_count,
                    "Member test sample counts differ from the evaluation report")
            values = {key: individual_test.get(key) for key in METRIC_KEYS}
            saved_members.append({"seed": seed, "metrics_file": str(metrics_path),
                "metrics_sha256": member["metrics_sha256"], "protocol_file": str(protocol_path),
                "protocol_file_sha256": member["protocol_file_sha256"], "protocol_hash": member["protocol_hash"],
                "checkpoint_sha256": member["checkpoint_sha256"], **values})
        results.append(_member_statistics(scale, arm, labels, saved_members))
    return {"schema_version": 1, "kind": "NRD_member_test_error_statistics", "mode": mode,
            "scales": list(scales), "member_count": 5, "ddof": 1, "unit": "relative_fraction",
            "statistical_unit": "trained_model_test_mean_error", "test": {"endpoint_count": endpoints, "jvp_count": jvp_count},
            "evaluation_report_hash": canonical_hash(report), "results": results,
            "sources": [{"file": path, "sha256": checksum} for path, checksum in sorted(sources.items())],
            "definitions": {"member_error": "each trained model's stored mean relative FE L2 error over all test inputs",
                            "mean": "arithmetic mean of the five per-model test mean errors",
                            "sample_variance": "sum of squared deviations of the five per-model means divided by 4 (ddof=1)",
                            "sample_std": "square root of across-model sample variance; not a standard error or confidence interval",
                            "statistical_unit": "trained model, not an individual test input",
                            "pointwise_prediction_spread_used": False, "new_model_evaluations": 0, "new_PDE_solves": 0}}


def _sensitivity_dataset(root, arm):
    """Bind a completed training dataset to every held-out archive used by this arm."""
    _, config, fingerprint = authenticate_dataset(root)
    plan = _read_subset_plan(root / "subsets")
    spec = plan["specification"]
    if (plan.get("status") != "complete" or spec["source_fingerprint"] != fingerprint
            or spec["physical_config"] != config or saved_path(spec["source_root"]) != root
            or arm not in dataset_arms(config) or (arm == "diol" and dataset_arms(config) != ("diol",))
            or not normalized_protocol(config) or spec["test_triples"] != 512
            or config["data"]["triple_dataset"]["test_distance"] != .001):
        raise ValueError(f"Invalid sensitivity dataset or test protocol: {root}")
    digests = set()
    for scale in SCALES:
        name = f"x{scale_label(scale)}/{arm}/test.npz"
        record = plan["files"][name]
        path = subset_path(root / "subsets", name)
        if path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]:
            raise ValueError(f"Test subset checksum mismatch: {path}")
        digests.add(record["sha256"])
    if len(digests) != 1:
        raise ValueError(f"Different test sets across label budgets: {root}")
    return config, fingerprint, digests.pop()


def sensitivity_member_statistics(data_dir):
    """Compare completed DIOL-only training with shared FNO on identical tests.

    No physical ensemble evaluation is inferred or written. Check all four
    budgets even when a figure requests a smaller selection of scales.
    """
    from .train_fno import DEFAULT_CONFIG, configure_sampling
    from .train_utility import _read_completed_job, validate_training_dataset

    root = Path(data_dir).resolve()
    training = {"diol": root / "training", "output": fno_root(root) / "training"}
    jobs = {(scale, arm, seed): training[arm] / f"x{scale_label(scale)}" / arm / f"seed{seed}"
            for scale in SCALES for arm in ARMS for seed in SEEDS}
    # Fail before expensive checkpoint checks if a new sweep is still running.
    missing = [path for path in jobs.values() if not (path / "metrics.json").is_file()
               or _read_json(path / "metrics.json").get("status") != "complete"]
    if missing:
        raise ValueError(f"Sensitivity plots require four budgets and five complete runs per method. "
                         f"Missing or incomplete: {len(missing)} of {len(jobs)}, first: {missing[0]}")
    datasets = {"diol": _sensitivity_dataset(root, "diol"),
                "output": _sensitivity_dataset(root.parent / MAIN_NAME, "output")}
    if datasets["diol"][2] != datasets["output"][2]:
        raise ValueError("DIOL and shared FNO use different held-out test sets")
    results = []
    for arm in ARMS:
        physical, fingerprint, _ = datasets[arm]
        size = training_group_size(physical)
        config = configure_sampling(_read_json(DEFAULT_CONFIG), M=size, t=physical["data"]["ou_time"])
        validate_training_dataset(config, physical)
        for scale in SCALES:
            labels = scaled_triple_count(3072, scale)
            members = []
            for seed in SEEDS:
                path = jobs[scale, arm, seed]
                protocol = _read_json(path / "protocol.json")["protocol"]
                validate_algorithm(protocol, arm)
                if comparison_training_config(protocol["training_config"]) != comparison_training_config(config):
                    raise ValueError(f"Unexpected training configuration: {path}")
                expected = dict(protocol, kind="NRD_FNO_training", schema_version=1,
                                scale=scale, arm=arm, seed=seed, epochs=500, dataset_fingerprint=fingerprint,
                                training_forward_labels=labels, training_samples=labels // size if arm == "diol" else labels,
                                steps_per_epoch=labels // config["batch_points"])
                metrics = _read_completed_job(path, expected)
                test = metrics.get("test", {}) if metrics else {}
                if (any(test.get(key) != 512 for key in ("endpoint_count", "evaluated_outputs", "jvp_count"))
                        or test.get("generated_labels") != 1536 or test.get("parameter_norm") != "consistent_P1_FE_L2"
                        or test.get("reference_method") != "centered_finite_difference"):
                    raise ValueError(f"Expected completed 512-center FE-L2 test metrics: {path}")
                members.append({"seed": seed, "metrics_file": str(path / "metrics.json"),
                                **{key: test.get(key) for key in METRIC_KEYS}})
            results.append(_member_statistics(scale, arm, labels, members))
    return {"mode": "formal", "scales": list(SCALES), "member_count": 5, "ddof": 1,
            "statistical_unit": "trained_model_test_mean_error", "training_histories_read": True,
            "test_sha256": datasets["diol"][2], "results": results}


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


def evaluate_ensemble(ensemble, fields, states, metric, batch_size=16, *, save_predictions=False, test_references=None):
    """Mean-prediction errors and sample predictive spread on the same inputs.

    Spread is the pointwise sample standard deviation of five physical member
    predictions (denominator 4), followed by a relative FE L2 norm per input.
    It is neither the standard deviation of member errors nor a standard error
    of the ensemble mean. Both states and JVPs use each center only.
    Optional pointwise moments reuse these same forward/JVP evaluations and
    retain test-triple order; no member is evaluated a second time for export.
    """
    if len(ensemble.members) != 5:
        raise ValueError("Evaluation requires exactly five ensemble members")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(save_predictions, bool):
        raise ValueError("save_predictions must be boolean")
    fields, states = torch.as_tensor(fields), torch.as_tensor(states)
    if (fields.ndim != 4 or fields.shape[1] != 3 or fields.shape != states.shape
            or not len(fields) or not torch.isfinite(fields).all() or not torch.isfinite(states).all()):
        raise ValueError("Evaluation requires matching finite nonempty [batch,3,x,y] triples")
    if test_references is None:
        test_references = centered_references(fields, states, metric)
    reference = next(ensemble.parameters(), None)
    if reference is None:
        reference = next(ensemble.buffers(), fields)
    device, dtype = reference.device, reference.dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Evaluation model must use float32 or float64 real fields")
    errors, spreads = {key: [] for key in METRIC_KEYS}, {key: [] for key in METRIC_KEYS}
    moment_batches = {f"{kind}_{statistic}": [] for kind in ("state", "jvp")
                      for statistic in ("mean", "sample_variance", "sample_std")} if save_predictions else None
    modes = [member.training for member in ensemble.members]
    was_training = ensemble.training
    ensemble.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(fields), batch_size):
                a = fields[start:start + batch_size].to(device=device, dtype=dtype)
                u = states[start:start + batch_size].to(device=device, dtype=dtype)
                points = a[:,0]
                predictions = torch.stack([member(points) for member in ensemble.members])
                direction = torch.as_tensor(test_references["direction_center"][start:start+batch_size], device=device, dtype=dtype)
                tangents = torch.stack([jvp(member, (a[:, 0],), (direction,))[1]
                                        for member in ensemble.members])
                targets = (u[:,0], torch.as_tensor(test_references["state_derivative_center"][start:start+batch_size], device=device, dtype=dtype))
                for kind, key, values, target in zip(("state", "jvp"), METRIC_KEYS, (predictions, tangents), targets):
                    if values.shape != (5, *target.shape) or not torch.isfinite(values).all():
                        raise FloatingPointError(f"Invalid member predictions for {key}")
                    denominator = metric.norm(target).clamp_min(torch.finfo(dtype).eps)
                    mean, std = values.mean(0), values.std(dim=0, correction=1)
                    relative = metric.norm(mean - target) / denominator
                    relative_spread = metric.norm(std) / denominator
                    if not torch.isfinite(relative).all() or not torch.isfinite(relative_spread).all():
                        raise FloatingPointError(f"Nonfinite ensemble metric: {key}")
                    errors[key].append(relative.cpu().double())
                    spreads[key].append(relative_spread.cpu().double())
                    if save_predictions:
                        # Variance is over members at each input/node, not the
                        # square of an aggregated relative spread statistic.
                        variance = values.var(dim=0, correction=1)
                        for name, moment in (("mean", mean), ("sample_variance", variance), ("sample_std", std)):
                            if (not torch.isfinite(moment).all()
                                    or (name != "mean" and bool((moment < 0).any()))):
                                raise FloatingPointError(f"Invalid pointwise prediction moment: {kind}_{name}")
                            moment_batches[f"{kind}_{name}"].append(moment.detach().cpu().numpy())
    finally:
        ensemble.train(was_training)
        for member, mode in zip(ensemble.members, modes):
            member.train(mode)
    result = {"test_metrics": {key: float(torch.cat(values).mean()) for key, values in errors.items()},
              "test_member_prediction_std": {key: float(torch.cat(values).mean()) for key, values in spreads.items()}}
    if save_predictions:
        result["prediction_statistics_arrays"] = {key: np.concatenate(batches, axis=0)
                                                   for key, batches in moment_batches.items()}
    return result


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
                subset_config = _read_json(subset_path(subsets_root, configuration))
                files = {}
                for split in ("train", "validation", "test"):
                    relative = f"{prefix}/{split}.npz"
                    _assert_subset_arrays(subset_path(subsets_root, relative),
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
                # The training configuration names the DIOL count separately
                # from the output arm's independent three-point storage count.
                bindings[(scale, arm)]["validation_triples"] = spec["validation_triples"]
                if "validation_output_triples" in spec:
                    bindings[(scale, arm)]["validation_output_triples"] = spec["validation_output_triples"]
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
                          allow_incomplete_training=False, subset_binding=None,
                          baseline_training_root=None):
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
    root = model_root(arm, training_root, baseline_training_root)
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
        algorithm = validate_algorithm(protocol, arm)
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
            members_per_group = training_config.get("training_dataset_contract", {}).get("neighbors_per_center", 3)
            if (isinstance(members_per_group, bool) or not isinstance(members_per_group, int)
                    or members_per_group < 2 or expected_labels % members_per_group):
                raise ValueError(f"Invalid equal-label group size: {run_dir}")
            expected_samples = expected_labels // members_per_group if arm == "diol" else expected_labels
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
            if ("validation_output_triples" in subset_binding
                    and training_config.get("validation_output_triples", training_config["validation_triples"])
                    != subset_binding["validation_output_triples"]):
                raise ValueError(f"Output validation count differs from its authenticated subset: {run_dir}")
            batch = training_config.get("batch_triples" if arm == "diol" else "batch_points")
            samples = subset_binding["training_samples"]
            if (isinstance(batch, bool) or not isinstance(batch, int) or batch < 1
                    or samples % batch or protocol.get("steps_per_epoch") != samples // batch):
                raise ValueError(f"Checkpoint step count differs from its training subset: {run_dir}")
        record = {"seed": seed, "scale": scale, "arm": arm, "epochs": epochs,
                  **algorithm, "training_root": str(root),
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
                   scales=SCALES, seeds=SEEDS, allow_incomplete_training=False, batch_size=16, subsets_dir=None,
                   save_predictions=False, baseline_training_root=None):
    """Evaluate all ensemble means on the frozen centered test triples.

    Formal evaluation requires ten complete 500-epoch best checkpoints per
    requested scale and the 512 normalized centered test triples. A subset of scales is a
    formal cohort, not smoke. ``allow_incomplete_training`` labels the whole
    result as smoke and permits completed shorter runs.
    """
    if not isinstance(save_predictions, bool):
        raise ValueError("save_predictions must be boolean")
    scales, seeds = _selection(scales, seeds, allow_incomplete_training)
    root = Path(data_dir).resolve()
    physical_config = root / "triples_config.input.json"
    if physical_config.is_file() and dataset_arms(_read_json(physical_config)) == ("diol",):
        raise ValueError("Ensemble evaluation needs both DIOL and FNO subsets from the same source. "
                         "For DIOL-only sensitivity runs, use python -m script.NRD.plot_results "
                         f'--test-errors --data-dir "{root}"')
    training_root, baseline_training_root = resolve_model_roots(
        root, training_root, baseline_training_root)
    selection = selection_metadata(training_root, baseline_training_root)
    cohort = "_".join(f"x{scale_label(scale)}" for scale in scales)
    full_cohort = set(scales) == set(SCALES)
    default_name = "ensemble_metrics.json" if full_cohort else f"ensemble_metrics_{cohort}.json"
    output_path = Path(output_path).resolve() if output_path else root / default_name
    if not full_cohort and output_path == root / "ensemble_metrics.json":
        raise ValueError("A subset-scale evaluation requires its own cohort output path")
    mode = "smoke" if allow_incomplete_training else "formal"
    if allow_incomplete_training and output_path == (DEFAULT_DATA / default_name).resolve():
        raise ValueError("Smoke ensemble evaluation requires a separate output path")
    if output_path.exists():
        existing = _read_json(output_path)
        if existing.get("mode") != mode or existing.get("scales") != list(scales):
            raise ValueError("Refusing to overwrite an evaluation artifact from a different mode or scale cohort")
        previous = existing.get("model_selection")
        previous_root = Path(existing.get("training_root", ""))
        if relocate_records(previous, legacy=saved_path(previous_root) != previous_root) != selection:
            raise ValueError("Refusing to overwrite an evaluation artifact from a different model selection")
        if (output_path.parent / "pipeline/stages/evaluate.json").is_file():
            raise ValueError("This evaluation is frozen. Use --output-path for an independent evaluation.")
    missing = [str(model_root(arm, training_root, baseline_training_root) / f"x{scale_label(scale)}" / arm / f"seed{seed}" / name)
               for scale in scales for arm in ARMS for seed in seeds
               for name in ("best.pt", "metrics.json", "protocol.json", "history.json")
               if not (model_root(arm, training_root, baseline_training_root) / f"x{scale_label(scale)}" / arm / f"seed{seed}" / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing required training files:\n" + "\n".join(missing))
    subsets_root = Path(subsets_dir).resolve() if subsets_dir is not None else root / "subsets"
    plan, config, fingerprint = authenticate_subsets(subsets_root, data_dir=root, scales=scales)
    if not allow_incomplete_training:
        spec = plan["specification"]
        members_per_group = training_group_size(config)
        if (spec["base_diol_triples"] * members_per_group != 3072
                or spec["validation_triples"] * members_per_group != 1536
                or spec.get("validation_output_triples", spec["validation_triples"]) * 3 != 1536):
            raise ValueError("Formal evaluation requires matched training and validation label budgets")
    if not normalized_protocol(config):
        raise ValueError("Unsupported held-out evaluation protocol")
    bindings, test_files = _authenticate_materialized_groups(subsets_root, plan, scales, fingerprint)
    # Authentication checks that every scale and arm shares these held-out IDs
    # and arrays, so the same physical test inputs serve all ensemble members.
    fields, states = load_subset_arrays(subsets_root, scales[0], "diol", "test")
    if not allow_incomplete_training and (fields.shape != (512,3,65,65) or states.shape != fields.shape):
        raise ValueError("Formal evaluation test count or grid differs from the frozen protocol")
    references = load_test_references(subsets_root, scales[0], "diol")
    metric = FEML2(fields.shape[-1])
    results = []
    comparison_config = None
    for scale in scales:
        for arm in ARMS:
            ensemble, members = load_ensemble_members(
                training_root, scale, arm, seeds, device=device, dtype=torch.float32,
                dataset_fingerprint=fingerprint, allow_incomplete_training=allow_incomplete_training,
                subset_binding=bindings[(scale, arm)], baseline_training_root=baseline_training_root)
            for member in members:
                training = _read_json(member["protocol_file"])["protocol"]["training_config"]
                current_config = comparison_training_config(training)
                if comparison_config is None:
                    comparison_config = current_config
                elif current_config != comparison_config:
                    raise ValueError("Comparison members use different architecture or training hyperparameters")
            evaluated = evaluate_ensemble(ensemble, fields, states, metric, batch_size=batch_size,
                                          test_references=references,
                                          **({"save_predictions": True} if save_predictions else {}))
            if save_predictions:
                arrays = evaluated.pop("prediction_statistics_arrays")
                target = output_path.parent / (output_path.stem + "_predictions") / f"x{scale_label(scale)}" / arm / "prediction_statistics.npz"
                atomic_write_npz(target, **arrays)
                test_file = f"x{scale_label(scale)}/{arm}/test.npz"
                evaluated["prediction_statistics"] = {"file": str(target), "sha256": file_sha256(target),
                    "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in arrays.items()},
                    "test_file": str(subset_path(subsets_root, test_file)), "test_file_sha256": test_files[test_file],
                    "member_count": 5, "ddof": 1, "state_member_order": ["center"],
                    "jvp_input": "center", "distance": config["data"]["triple_dataset"]["test_distance"], "parameter_norm": "consistent_P1_FE_L2"}
                del arrays
            results.append({"scale": scale, "arm": arm, "members": members,
                            **selection["arms"][arm],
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
              "model_selection": selection, "baseline_training_root": str(baseline_training_root),
              "linearization_point": REFERENCE_POINT,
              "dataset_fingerprint": fingerprint, "scales": list(scales), "seeds": list(seeds),
              "subsets": {"directory": str(subsets_root), "plan_hash": plan["plan_hash"],
                          "test_file": f"x{scale_label(scales[0])}/diol/test.npz",
                          "test_files_sha256": test_files,
                          "binding_method": "verified_historical_source_prefix"},
              "checkpoint_count": 10 * len(scales), "pde_solves": 0,
              "test": {},
              "definition": {"ensemble": "arithmetic mean of five physical state predictions before computing errors",
                             "jvp": "input JVP of the physical mean along the saved effective mass-unit direction; FD reference divided by actual endpoint distance",
                             "state_samples": "centers only",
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
    report["test"] = {"heldout_protocol": PROTOCOL, "triples": len(fields),
        "generated_labels": 3*len(fields), "evaluated_outputs": len(fields),
        "endpoint_count": len(fields), "jvp_count": len(fields),
        "distance": config["data"]["triple_dataset"]["test_distance"],
        "parameter_norm": "consistent_P1_FE_L2", "member_order": ["center","minus","plus"],
        "nodes_per_axis": fields.shape[-1]}
    report["definition"].update(state_samples="centers only", jvp="AD JVP along saved effective mass-unit direction; reference (state_plus-state_minus)/actual FE L2 endpoint distance computed in float64")
    if save_predictions:
        report["definition"]["prediction_statistics"] = {
            "mean": "pointwise arithmetic mean of five physical member predictions",
            "sample_variance": "pointwise sum of squared member deviations from the mean divided by 4 (ddof=1)",
            "sample_std": "pointwise sample standard deviation; not divided by sqrt(5)",
            "units": "means and std use physical state/JVP units; variances use their squared physical units",
            "order": "test record order; state and JVP at centers only; saved mass-unit direction",
            "not_squared_aggregate_spread": True, "additional_model_evaluations": 0}
        report["definition"]["prediction_statistics"]["order"] = "test record order; state and JVP at centers only; saved mass-unit direction"
    atomic_write_json(output_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--M", type=int, help="Select the NRD dataset by OU group size")
    parser.add_argument("--t", type=float, help="Select the NRD dataset by OU time")
    parser.add_argument("--training-root", "--training-dir", dest="training_root", type=Path)
    parser.add_argument("--baseline-training-root", "--baseline-training-dir", dest="baseline_training_root", type=Path)
    parser.add_argument("--subsets-dir", type=Path, help="Materialized subset root (default: DATA_DIR/subsets)")
    parser.add_argument("--output-path", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scales", type=float, nargs="+", default=list(SCALES),
                        help="Explicit scale cohort; defaults to 0.25 0.5 1 2")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save-predictions", action="store_true",
                        help="Save per-input physical state/JVP means, pointwise sample variances and standard deviations")
    parser.add_argument("--allow-incomplete-training", action="store_true",
                        help="Mark this result as smoke and allow complete shorter runs; --scales alone remains formal")
    args = parser.parse_args(argv)
    data_dir = resolve_data_dir(args.data_dir, args.M, args.t)
    report = run_evaluation(data_dir, args.training_root, args.output_path, device=args.device,
                            scales=args.scales, seeds=args.seeds, batch_size=args.batch_size,
                            allow_incomplete_training=args.allow_incomplete_training, subsets_dir=args.subsets_dir,
                            save_predictions=args.save_predictions, baseline_training_root=args.baseline_training_root)
    print(json.dumps({key: report[key] for key in ("status", "mode", "checkpoint_count", "test", "pde_solves")}, indent=2))
    return report


if __name__ == "__main__":
    main()
