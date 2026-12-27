"""Physical FNO inference and per-sample FEM relative-L2 DIOL losses.

DIOL uses every unordered pair in an OU-neighbor group. Every output and
every edge secant is normalized by its own target norm, before averaging.
This module owns single-model training, normalization, checkpointing, and
strict resume checks. The train_fno entry point selects and serializes jobs.
"""
from __future__ import annotations

from copy import deepcopy
import math
import os
from pathlib import Path
import platform
import random
import tempfile
import time

import numpy as np

import torch
from torch import Tensor, nn
from torch.func import jvp

from src.fno2d import FNO2d
from .data_utility import (
    PROTOCOL, _exclusive_lock, _replace_with_retry, atomic_write_json, canonical_hash, file_sha256,
    baseline_training_root as default_baseline_root, load_subset_arrays, load_test_references,
    normalization_statistics, normalize_scale,
    normalize_scales, read_json, scale_label, scaled_triple_count, training_contract,
)

ROOT = Path(__file__).resolve().parents[2]


def all_edges(group_size: int):
    """All unordered endpoint pairs, in deterministic lexicographic order."""
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2:
        raise ValueError("OU group size must be an integer >= 2")
    return tuple((i, j) for i in range(group_size) for j in range(i + 1, group_size))


# Retain the public three-neighbor name used by existing callers and tests.
ALL_EDGES = all_edges(3)
NORMALIZATION_KEYS = ("input_mean", "input_scale", "output_mean", "output_scale")
REFERENCE_POINT = "gaussian_reference"
REFERENCE_DERIVATIVE = "mean_per_edge_relative_FE_L2_of_gaussian_reference_JVP_vs_state_difference"
REFERENCE_ALGORITHM_VERSION = "gaussian_reference_v2"


def gaussian_reference_scale(ou_time):
    """Return q_t for the zero-mean NRD prior; never rescale the JVP direction."""
    if (isinstance(ou_time, bool) or not isinstance(ou_time, (int, float))
            or not math.isfinite(ou_time) or ou_time <= 0):
        raise ValueError("Gaussian-reference linearization requires a positive finite OU time")
    return math.sqrt((1.0 + math.exp(-2.0 * ou_time)) / 2.0)


class PhysicalFNO2d(nn.Module):
    """Apply frozen scalar normalization, preserving physical-input JVPs.

    Both input coefficients and outputs have shape ``[batch,x,y]``.  The
    physical state boundary is zero after denormalization, even when the
    learned output mean is nonzero; coefficient boundary values remain free.
    """

    def __init__(self, core: nn.Module, normalization: dict):
        super().__init__()
        if set(normalization) != set(NORMALIZATION_KEYS):
            raise ValueError("normalization must contain input/output mean and scale")
        self.core = core
        parameter = next(core.parameters(), None)
        dtype = parameter.dtype if parameter is not None else torch.get_default_dtype()
        if dtype.is_complex:
            dtype = torch.float64 if dtype == torch.complex128 else torch.float32
        device = parameter.device if parameter is not None else None
        for key in NORMALIZATION_KEYS:
            value = float(normalization[key])
            if not math.isfinite(value) or ("scale" in key and value <= 0):
                raise ValueError(f"Invalid normalization {key}")
            self.register_buffer(key, torch.tensor(value, dtype=dtype, device=device))

    @property
    def normalization(self):
        return {key: float(getattr(self, key).detach().cpu()) for key in NORMALIZATION_KEYS}

    def forward(self, fields: Tensor) -> Tensor:
        if fields.ndim != 3 or fields.shape[0] < 1 or min(fields.shape[-2:]) < 3:
            raise ValueError("Expected physical fields [batch,x,y] with each axis >= 3")
        normalized = (fields - self.input_mean) / self.input_scale
        state = self.output_mean + self.output_scale * self.core(normalized)
        if state.shape != fields.shape:
            raise ValueError("FNO core output must match the scalar input field shape")
        nx, ny = fields.shape[-2:]
        ix = torch.arange(nx, device=fields.device)
        iy = torch.arange(ny, device=fields.device)
        mask = ((ix > 0) & (ix < nx - 1))[:, None] & ((iy > 0) & (iy < ny - 1))[None, :]
        return state * mask.to(state.dtype)


class FEML2(nn.Module):
    """Exact P1 L2 norm on the uniform unit-square triangular mesh.

    Diagonals join (i,j) and (i+1,j+1), matching NRDFEMSolver.  On a triangle,
    v^T M_T v = area/12 * (sum(v_i^2) + sum(v_i)^2).  Factoring this as the
    Euclidean norm of four linear components avoids the NaN backward of a
    naive ``sqrt(quadratic_form)`` at an exactly zero error.
    """

    def __init__(self, nodes_per_axis: int):
        super().__init__()
        if isinstance(nodes_per_axis, bool) or not isinstance(nodes_per_axis, int) or nodes_per_axis < 2:
            raise ValueError("nodes_per_axis must be an integer >= 2")
        self.nodes_per_axis = nodes_per_axis
        self.mass_factor = 1.0 / (24.0 * (nodes_per_axis - 1)**2)

    def _components(self, value: Tensor) -> Tensor:
        if (value.ndim < 2 or value.shape[-2:] != (self.nodes_per_axis,)*2
                or value.dtype not in (torch.float32, torch.float64)):
            raise ValueError("FEM norm requires float32/float64 nodal fields on the configured grid")
        a, b = value[..., :-1, :-1], value[..., 1:, :-1]
        c, d = value[..., 1:, 1:], value[..., :-1, 1:]
        return torch.stack((a, b, c, a+b+c, a, c, d, a+c+d), dim=-3).flatten(start_dim=-3)

    def norm_squared(self, value: Tensor) -> Tensor:
        return self._components(value).square().sum(dim=-1) * self.mass_factor

    def norm(self, value: Tensor) -> Tensor:
        return torch.linalg.vector_norm(self._components(value), dim=-1) * math.sqrt(self.mass_factor)

    def relative_values(self, prediction: Tensor, target: Tensor) -> Tensor:
        if prediction.shape != target.shape or prediction.dtype != target.dtype:
            raise ValueError("Relative L2 inputs must have matching shape and dtype")
        denominator = self.norm(target).clamp_min(torch.finfo(target.dtype).eps)
        return self.norm(prediction - target) / denominator

    def relative_l2(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Mean of individual relative L2 norms, not a squared or pooled ratio."""
        return self.relative_values(prediction, target).mean()


def batch_losses(model, fields: Tensor, states: Tensor, metric: FEML2, arm: str, *,
                 ou_time=None):
    """Return total/output/derivative losses in physical units (lambda_DF=1).

    ``diol`` consumes ``[B,M,n,n]`` groups with M >= 2; ``output`` accepts
    independent ``[B,n,n]`` points or grouped validation data.
    For each edge (i,j), the new algorithm differentiates at (a_i+a_j)/(2*q_t)
    along a_j-a_i and compares with u_j-u_i. The common h_t cancels
    in the relative loss; its denominator floor is defined on the full chord.
    """
    if arm not in {"diol", "output"}:
        raise ValueError("arm must be diol or output")
    if fields.shape != states.shape or fields.ndim not in (3, 4) or fields.shape[0] < 1:
        raise ValueError("Fields and states require matching nonempty point or group batches")
    if fields.ndim == 4 and fields.shape[1] < 2:
        raise ValueError("OU group batches require at least two members")
    if arm == "diol" and fields.ndim != 4:
        raise ValueError("DIOL requires [batch,M,x,y] groups")
    n, m = fields.shape[-2:]
    predictions = model(fields.reshape(-1, n, m))
    output = metric.relative_l2(predictions, states.reshape(-1, n, m))
    derivative = output.new_zeros(())
    if arm == "diol":
        edges = all_edges(fields.shape[1])
        midpoints = torch.cat([(fields[:, i] + fields[:, j])/2 for i, j in edges])
        midpoints = midpoints / gaussian_reference_scale(ou_time)
        directions = torch.cat([fields[:, j] - fields[:, i] for i, j in edges])
        differences = torch.cat([states[:, j] - states[:, i] for i, j in edges])
        _, tangents = jvp(model, (midpoints,), (directions,))
        derivative = metric.relative_l2(tangents, differences)
    return {"total": output + derivative, "output": output, "derivative": derivative}


def centered_references(fields, states, metric):
    """Compute effective mass-unit directions and FD targets before dtype conversion."""
    fields = torch.as_tensor(fields).double()
    states = torch.as_tensor(states).double()
    delta = fields[:,2] - fields[:,1]
    distance = metric.norm(delta)
    if not torch.isfinite(distance).all() or bool((distance <= 0).any()):
        raise ValueError("Centered tests require finite, nonzero endpoint distance")
    return {"direction_center": delta/distance[:,None,None],
            "state_derivative_center": (states[:,2]-states[:,1])/distance[:,None,None],
            "endpoint_distance": distance}


def _centered_batches(model, fields, states, metric, batch_size, test_references, *, check_finite=False):
    """Use the same centers, directions and FD targets for one model or an ensemble."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    fields, states = torch.as_tensor(fields), torch.as_tensor(states)
    if fields.ndim != 4 or fields.shape[1] != 3 or fields.shape != states.shape or not len(fields):
        raise ValueError("Evaluation requires matching nonempty [batch,3,x,y] test triples")
    if check_finite and (not torch.isfinite(fields).all() or not torch.isfinite(states).all()):
        raise ValueError("Evaluation requires finite test triples")
    if test_references is None:
        test_references = centered_references(fields, states, metric)
    reference = next(model.parameters(), None)
    if reference is None:
        reference = next(model.buffers(), fields)
    device, dtype = reference.device, reference.dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Evaluation model must use float32 or float64 real fields")
    for start in range(0, len(fields), batch_size):
        batch = slice(start, start + batch_size)
        # Form references above in double precision, then convert to the model dtype.
        center = fields[batch].to(device=device, dtype=dtype)[:, 0]
        target = states[batch].to(device=device, dtype=dtype)[:, 0]
        direction = torch.as_tensor(test_references["direction_center"][batch], device=device, dtype=dtype)
        secant = torch.as_tensor(test_references["state_derivative_center"][batch], device=device, dtype=dtype)
        yield center, target, direction, secant


def evaluate_model(model, fields, states, metric: FEML2, batch_size=16, *, test_references=None):
    """Evaluate center states and normalized centered-difference JVP references.

    Test triples must have order center/minus/plus.  Primary summaries are
    per-sample relative-L2 mean/median/p90/max; pooled ratios are separate.
    This routine does not solve PDEs or choose checkpoints.
    """
    batches = _centered_batches(model, fields, states, metric, batch_size, test_references)
    values = {"state": [], "jvp": []}
    energies = {"state": [0., 0.], "jvp": [0., 0.]}
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for center, target, direction, secant in batches:
                prediction = model(center)
                _, tangent = jvp(model, (center,), (direction,))
                for name, predicted, true in (("state", prediction, target), ("jvp", tangent, secant)):
                    relative = metric.relative_values(predicted, true)
                    if not torch.isfinite(relative).all():
                        raise FloatingPointError(f"Nonfinite {name} evaluation metric")
                    values[name].append(relative.detach().cpu().double())
                    energies[name][0] += float(metric.norm_squared((predicted - true).double()).sum())
                    energies[name][1] += float(metric.norm_squared(true.double()).sum())
    finally:
        model.train(was_training)
    result = dict(endpoint_count=len(fields), generated_labels=3*len(fields), evaluated_outputs=len(fields),
                  jvp_count=len(fields), reference_method="centered_finite_difference", parameter_norm="consistent_P1_FE_L2")
    for name in values:
        relative = torch.cat(values[name])
        for statistic, value in (("mean", relative.mean()), ("median", relative.quantile(.5)),
                                  ("p90", relative.quantile(.9)), ("max", relative.max())):
            result[f"{name}_sample_relative_l2_{statistic}"] = float(value)
        error, reference_energy = energies[name]
        result[f"{name}_pooled_relative_l2"] = math.sqrt(error) / max(
            math.sqrt(reference_energy), torch.finfo(target.dtype).eps)
    return result


def load_checkpoint(path: str | Path, device="cpu", dtype=torch.float32):
    """Load a self-contained physical model with its frozen normalization.

    The FNO's real tensors store both spectral real/imaginary components;
    conversion to float64 preserves both.  The explicit complex branch also
    prevents accidental imaginary-part truncation for future complex buffers.
    """
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Checkpoint inference dtype must be float32 or float64")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != 1 or checkpoint.get("kind") != "NRD_FNO2d":
        raise ValueError("Not an NRD FNO2d checkpoint")
    if not isinstance(checkpoint.get("protocol"), dict) or checkpoint.get("protocol_hash") != canonical_hash(checkpoint["protocol"]):
        raise ValueError("Checkpoint protocol hash mismatch")
    try:
        model = PhysicalFNO2d(FNO2d(**checkpoint["model_config"]), checkpoint["normalization"])
        state = checkpoint["model_state"]
        # Reject conflicting duplicated normalization, rather than silently
        # preferring either the metadata or its state-dict buffers.
        for key in NORMALIZATION_KEYS:
            expected = torch.as_tensor(checkpoint["normalization"][key], dtype=state[key].dtype)
            if not torch.equal(state[key].reshape(()), expected):
                raise ValueError(f"Checkpoint normalization mismatch: {key}")
        # Match the saved floating precision before load_state_dict, avoiding
        # a float64 -> default-float32 -> float64 round-trip.
        saved_dtype = state["input_mean"].dtype
        if saved_dtype not in (torch.float32, torch.float64):
            raise ValueError("Invalid checkpoint normalization dtype")
        model = model.to(dtype=saved_dtype)
        model.load_state_dict(state, strict=True)
    except (KeyError, TypeError, RuntimeError) as error:
        raise ValueError("Malformed NRD FNO2d checkpoint") from error
    complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    model._apply(lambda value: value.to(device=device, dtype=(complex_dtype if value.is_complex()
                                  else dtype if value.is_floating_point() else value.dtype)))
    return model.eval(), checkpoint


def atomic_torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _rng_state(generator):
    state = np.random.get_state()
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader": generator.get_state(), "python": random.getstate(),
            "numpy": [state[0], torch.from_numpy(state[1].copy()), state[2], state[3], state[4]]}


def _restore_rng(state, generator):
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    generator.set_state(state["loader"])
    random.setstate(state["python"])
    s = state["numpy"]
    np.random.set_state((s[0], s[1].numpy(), s[2], s[3], s[4]))


def _cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _checkpoint(model, protocol, epoch, validation, state=None):
    return {"schema_version": 1, "kind": "NRD_FNO2d", "model_config": model.core.config(),
            "normalization": model.normalization, "model_state": _cpu_state(model) if state is None else state,
            "protocol": protocol, "protocol_hash": canonical_hash(protocol),
            "epoch": epoch, "validation": validation}


NORMALIZED_DATASET_CONTRACT = {
    "training_construction": "three_OU_neighbors_without_base", "train_time": .0025,
    "validation_time": .0025, "output_training_selection": "first_neighbor_of_independent_triples",
    "heldout_protocol": PROTOCOL, "test_distance": .001,
    "validation_output_construction": "independent_first_neighbors_grouped_for_storage"}
# Public name retained for callers using the unchanged default M=3 protocol.
M3_DATASET_CONTRACT = NORMALIZED_DATASET_CONTRACT


def _training_contract_parameters(config):
    """Validate the configured sampling contract without changing frozen M=3 metadata."""
    contract = config.get("training_dataset_contract")
    if not isinstance(contract, dict):
        raise ValueError("Unsupported NRD training dataset contract")
    group_size = contract.get("neighbors_per_center", 3)
    all_edges(group_size)
    expected = dict(NORMALIZED_DATASET_CONTRACT)
    if group_size != 3:
        expected.update(training_construction="OU_neighbors_without_base",
                        neighbors_per_center=group_size)
    for key in ("train_time", "validation_time"):
        value = contract.get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"NRD training dataset contract {key} must be positive and finite")
        expected[key] = value
    if contract != expected:
        raise ValueError("Unsupported NRD training dataset contract")
    return contract, group_size


def validate_training_dataset(config, physical_config):
    """Bind the configured group size and OU times to the authenticated data."""
    contract, group_size = _training_contract_parameters(config)
    if physical_config.get("prior", {}).get("mean", 0) != 0:
        raise ValueError("Gaussian-reference NRD training requires a centered prior")
    data = physical_config.get("data", {})
    try:
        actual = training_contract(physical_config)
    except (KeyError, TypeError, ValueError):
        actual = None
    if (actual != contract
            or data.get("neighbors_per_center") != group_size
            or data.get("ou_time") != contract["train_time"]):
        count = "three" if group_size == 3 else str(group_size)
        raise ValueError(f"NRD training dataset contract requires {count} OU neighbors "
                         f"without a base at t={contract['train_time']}")


def validate_reference_loss(loss):
    """Reject missing or inconsistent DIOL provenance before reading any weights."""
    if (loss.get("linearization_point") != REFERENCE_POINT
            or loss.get("algorithm_version") != REFERENCE_ALGORITHM_VERSION
            or loss.get("derivative") != REFERENCE_DERIVATIVE):
        raise ValueError("DIOL algorithm version/linearization point differs from gaussian_reference_v2")


# Model locations and algorithm checks shared by evaluation, inversion and plots.
def default_training_root(data_dir):
    return Path(data_dir) / "training"


def model_root(arm, training_root, baseline_training_root=None):
    if arm not in ("diol", "output"):
        raise ValueError(f"Unknown NRD arm: {arm}")
    return Path(baseline_training_root if arm == "output" and baseline_training_root is not None
                else training_root).resolve()


def resolve_model_roots(data_root, training_root=None, baseline_training_root=None):
    """Published cases share the FNO baseline. Custom training roots can hold both arms."""
    source = Path(data_root).resolve()
    if training_root is None:
        training_root = default_training_root(source)
        baseline_training_root = baseline_training_root or default_baseline_root(source)
    training_root = Path(training_root).resolve()
    return training_root, model_root("output", training_root, baseline_training_root)


def arm_identity(arm):
    if arm not in ("diol", "output"):
        raise ValueError(f"Unknown NRD arm: {arm}")
    return {"linearization_point": REFERENCE_POINT if arm == "diol" else None,
            "algorithm_version": REFERENCE_ALGORITHM_VERSION if arm == "diol" else "output_only"}


def validate_algorithm(protocol, arm):
    """Only DIOL uses a derivative rule. FNO checkpoints may predate the updated point."""
    if arm == "diol":
        validate_reference_loss(protocol.get("training_config", {}).get("loss", {}))
    return arm_identity(arm)


def comparison_training_config(config):
    """Allow only derivative-rule fields and the already permitted scale schedule to differ."""
    result = deepcopy(config)
    result.pop("scales", None)
    if "loss" in result:
        for key in ("linearization_point", "algorithm_version", "derivative"):
            result["loss"].pop(key, None)
    return result


def selection_metadata(training_root, baseline_training_root):
    return {"linearization_point": REFERENCE_POINT, "training_root": str(Path(training_root).resolve()),
            "baseline_training_root": str(model_root("output", training_root, baseline_training_root)),
            "arms": {arm: {**arm_identity(arm),
                           "training_root": str(model_root(arm, training_root, baseline_training_root))}
                     for arm in ("diol", "output")}}


def validate_training_config(config):
    config = deepcopy(config)
    _, group_size = _training_contract_parameters(config)
    validate_reference_loss(config["loss"])
    for key in ("train_time", "validation_time"):
        gaussian_reference_scale(config["training_dataset_contract"][key])
    for key in ("epochs", "base_diol_triples", "batch_triples", "batch_points", "validation_triples", "test_triples", "cpu_threads"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if "validation_output_triples" in config:
        value = config["validation_output_triples"]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("validation_output_triples must be a positive integer")
    if config["batch_points"] != group_size * config["batch_triples"]:
        raise ValueError("Equal-label comparison requires batch_points = M * batch_triples")
    if (config["loss"]["edges"] != [list(edge) for edge in all_edges(group_size)] or config["loss"]["lambda_df"] != 1
            or config["loss"]["squared_relative_error"] or config["dtype"] != "float32"):
        raise ValueError("This trainer requires all unordered group edges and unsquared relative L2")
    if config["optimizer"]["kind"] != "Adam" or config["scheduler"]["kind"] != "OneCycleLR":
        raise ValueError("The NRD protocol requires Adam and OneCycleLR")
    config["scales"] = list(normalize_scales(config["scales"]))
    for scale in config["scales"]:
        if scaled_triple_count(config["base_diol_triples"], scale) % config["batch_triples"]:
            raise ValueError("Training sample count must be exactly divisible by the batch size")
    if set(config["arms"]) != {"diol", "output"} or not config["seeds"]:
        raise ValueError("Both comparison arms and explicit seeds are required")
    return config


def _history_matches(history, epochs, best_epoch, best_value):
    """The saved checkpoint must be the first minimum of the validation loss."""
    if not isinstance(history, list) or len(history) != epochs or not history:
        return False
    for epoch, row in enumerate(history, 1):
        if (not isinstance(row, dict) or row.get("epoch") != epoch
                or not isinstance(row.get("validation_total"), (int, float))
                or not math.isfinite(row["validation_total"])):
            return False
    best = min(history, key=lambda row: row["validation_total"])
    return best["epoch"] == best_epoch and best["validation_total"] == best_value


def _read_completed_job(root, expected_protocol):
    """Authenticate a completed model without rewriting its frozen provenance.

    Source fingerprints and the schedule of other scales may differ.
    Every mathematical, data, normalization, environment and device field must
    still agree. Partial jobs never use this compatibility path.
    """
    root = Path(root)
    metrics_path = root / "metrics.json"
    if not metrics_path.exists():
        return None
    metrics = read_json(metrics_path)
    if not isinstance(metrics, dict):
        raise ValueError("Completed model metadata is malformed")
    if metrics.get("status") != "complete":
        return None
    try:
        envelope = read_json(root / "protocol.json")
        frozen, digest = envelope["protocol"], envelope["protocol_hash"]
        if digest != canonical_hash(frozen):
            raise ValueError("Completed model protocol hash mismatch")
        frozen_math, expected_math = deepcopy(frozen), deepcopy(expected_protocol)
        for value in (frozen_math, expected_math):
            fingerprints = value.pop("code_sha256")
            if (not isinstance(fingerprints, dict) or not fingerprints
                    or any(not isinstance(sha, str) or len(sha) != 64
                           or any(char not in "0123456789abcdef" for char in sha)
                           for sha in fingerprints.values())):
                raise ValueError("Completed model source fingerprint is invalid")
            # The configured scale list schedules independent jobs. Reusing a
            # completed member is valid only if its actual scale belongs to
            # both schedules; all remaining scientific fields still match.
            configured = normalize_scales(value["training_config"]["scales"])
            if normalize_scale(value["scale"]) not in configured:
                raise ValueError("Completed model actual scale is absent from its configured schedule")
            value["training_config"].pop("scales")
            # Output-only members predate the change in the DIOL rule. No
            # derivative loss is evaluated for these training or validation jobs.
            if value.get("arm") == "output":
                for key in ("derivative", "algorithm_version", "linearization_point"):
                    value["training_config"]["loss"].pop(key, None)
        if frozen_math != expected_math:
            raise ValueError("Completed model training protocol changed; use another output directory")
        epochs = expected_protocol["epochs"]
        if (metrics["protocol_hash"] != digest or metrics["epochs"] != epochs
                or isinstance(metrics["completed_epochs"], bool) or metrics["completed_epochs"] != epochs
                or metrics["best_checkpoint"] != "best.pt"
                or file_sha256(root / "best.pt") != metrics["best_checkpoint_sha256"]):
            raise ValueError("Completed model metadata or checkpoint checksum mismatch")
        _, best = load_checkpoint(root / "best.pt", device="cpu")
        if (best["protocol"] != frozen or best["protocol_hash"] != digest
                or best["model_config"] != expected_protocol["training_config"]["model"]
                or best["normalization"] != expected_protocol["normalization"]
                or isinstance(best["epoch"], bool) or not isinstance(best["epoch"], int)
                or not 1 <= best["epoch"] <= epochs or best["epoch"] != metrics["best_epoch"]
                or best["validation"]["total"] != metrics["best_validation_total"]):
            raise ValueError("Completed model best checkpoint/metadata mismatch")
        history = read_json(root / "history.json")
        if not _history_matches(history, epochs, best["epoch"], best["validation"]["total"]):
            raise ValueError("Completed model epoch/history mismatch")
    except (KeyError, TypeError, OSError) as error:
        raise ValueError("Completed model metadata is missing or malformed") from error
    return metrics


def _epoch(model, fields, states, metric, arm, batch_size, *, generator=None, optimizer=None, scheduler=None,
           ou_time=None):
    training = optimizer is not None
    model.train(training)
    indices = torch.randperm(len(fields), generator=generator) if training else torch.arange(len(fields))
    totals = {key: 0. for key in ("total", "output", "derivative")}
    with torch.set_grad_enabled(training):
        for start in range(0, len(fields), batch_size):
            selection = indices[start:start+batch_size].to(fields.device)
            a, u = fields[selection], states[selection]
            if training:
                optimizer.zero_grad(set_to_none=True)
            losses = batch_losses(model, a, u, metric, arm,
                                  ou_time=ou_time)
            if not torch.isfinite(losses["total"]).item():
                raise FloatingPointError("Nonfinite training or validation loss")
            if training:
                losses["total"].backward()
                optimizer.step()
                scheduler.step()
            for key in totals:
                totals[key] += float(losses[key].detach()) * len(selection)
    return {key: value / len(fields) for key, value in totals.items()}


def run_job(config, subsets_root, fingerprint, physical_config, output_root, *, scale, arm, seed,
            device="cuda", max_new_epochs=None):
    """Train one model from an authenticated, materialized arm/scale subset.

    ``run_training`` authenticates the subset plan before dispatching jobs;
    each array read additionally verifies the selected archive. Planned epochs
    stay fixed when work is capped.
    """
    config = validate_training_config(config)
    validate_training_dataset(config, physical_config)
    _, group_size = _training_contract_parameters(config)
    scale = normalize_scale(scale)
    if scale not in config["scales"] or arm not in config["arms"] or seed not in config["seeds"]:
        raise ValueError("Job is not part of this training protocol")
    if max_new_epochs is not None and (isinstance(max_new_epochs, bool)
            or not isinstance(max_new_epochs, int) or max_new_epochs < 0):
        raise ValueError("max_new_epochs must be a nonnegative integer")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(config["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = bool(config["allow_tf32"])
    torch.backends.cudnn.allow_tf32 = bool(config["allow_tf32"])
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    sample_count = scaled_triple_count(config["base_diol_triples"], scale) * (group_size if arm == "output" else 1)
    batch_size = config["batch_points"] if arm == "output" else config["batch_triples"]
    if sample_count % batch_size:
        raise ValueError("Training sample count must be exactly divisible by the batch size")
    fields, states = load_subset_arrays(subsets_root, scale, arm, "train")
    if (len(fields) != sample_count or states.shape != fields.shape
            or (arm == "diol" and (fields.ndim != 4 or fields.shape[1] != group_size))
            or (arm == "output" and fields.ndim != 3)):
        raise ValueError("Materialized training subset does not match the configured sample count")
    normalization = normalization_statistics(fields, states)
    validation = load_subset_arrays(subsets_root, scale, arm, "validation")
    validation_count = (config.get("validation_output_triples", config["validation_triples"])
                        if arm == "output" else config["validation_triples"])
    if (len(validation[0]) != validation_count or validation[1].shape != validation[0].shape
            or validation[0].ndim != 4 or validation[0].shape[1] != (3 if arm == "output" else group_size)):
        raise ValueError("Materialized validation subset does not match the configured sample count")
    model = PhysicalFNO2d(FNO2d(**config["model"]), normalization).to(device)
    # Make the protocol's duplicate normalization agree with saved float buffers.
    normalization = model.normalization
    source_dir = Path(__file__).parent
    protocol = {"schema_version": 1, "kind": "NRD_FNO_training", "scale": scale, "arm": arm, "seed": seed,
        "epochs": config["epochs"], "training_config": config, "dataset_fingerprint": fingerprint,
        "normalization": normalization, "training_samples": sample_count,
        "training_forward_labels": sample_count * (group_size if arm == "diol" else 1),
        "steps_per_epoch": sample_count // batch_size, "device": str(device),
        "code_sha256": {**{name: file_sha256(source_dir / name) for name in
            ("train_fno.py", "train_utility.py", "data_utility.py", "subsets.py")}, "fno2d.py": file_sha256(ROOT / "src/fno2d.py")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__)}}
    protocol_hash = canonical_hash(protocol)
    root = Path(output_root) / f"x{scale_label(scale)}" / arm / f"seed{seed}"
    completed_metrics = _read_completed_job(root, protocol)
    if completed_metrics is not None:
        print(f"Already complete: x{scale} {arm} seed {seed}", flush=True)
        return completed_metrics
    with _exclusive_lock(root):
        # Another process might have completed between the read and the lock.
        completed_metrics = _read_completed_job(root, protocol)
        if completed_metrics is not None:
            return completed_metrics
        protocol_path = root / "protocol.json"
        if protocol_path.exists():
            if read_json(protocol_path) != {"protocol": protocol, "protocol_hash": protocol_hash}:
                raise ValueError(f"Training protocol changed: {root}; use another output directory")
        elif any(p.name != ".generation.lock" for p in root.iterdir()):
            raise ValueError("Unrecognized nonempty training directory")
        else:
            atomic_write_json(protocol_path, {"protocol": protocol, "protocol_hash": protocol_hash})
        metrics_path = root / "metrics.json"
        optimizer = torch.optim.Adam(model.parameters(), lr=config["optimizer"]["base_lr"],
                                     weight_decay=config["optimizer"]["weight_decay"])
        schedule = config["scheduler"]
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config["optimizer"]["base_lr"],
            epochs=config["epochs"], steps_per_epoch=sample_count // batch_size,
            div_factor=schedule["div_factor"], final_div_factor=schedule["final_div_factor"], pct_start=schedule["pct_start"])
        generator = torch.Generator().manual_seed(seed)
        history, best, completed, elapsed_before = [], None, 0, 0.
        last_path = root / "last.pt"
        if last_path.exists():
            saved = torch.load(last_path, map_location="cpu", weights_only=True)
            if saved["protocol"] != protocol or saved["protocol_hash"] != protocol_hash:
                raise ValueError("Resume checkpoint protocol mismatch")
            completed, history, best = saved["completed_epoch"], saved["history"], saved["best"]
            if (not 0 <= completed <= config["epochs"] or len(history) != completed
                    or [row["epoch"] for row in history] != list(range(1, completed+1))):
                raise ValueError("Resume epoch/history mismatch")
            if (not isinstance(best, dict) or best["protocol"] != protocol
                    or best["protocol_hash"] != protocol_hash or not 1 <= best["epoch"] <= completed
                    or best["validation"]["total"] != min(row["validation_total"] for row in history)):
                raise ValueError("Resume best checkpoint/history mismatch")
            model.load_state_dict(saved["model_state"])
            optimizer.load_state_dict(saved["optimizer_state"])
            scheduler.load_state_dict(saved["scheduler_state"])
            _restore_rng(saved["rng_state"], generator)
            elapsed_before = saved["elapsed_seconds"]
            # Restore the committed best, including after a crash between best/last writes.
            atomic_torch_save(root / "best.pt", best)
            del saved
        elif any((root / name).exists() for name in ("best.pt", "history.json", "metrics.json")):
            raise ValueError("Training products exist without a recoverable last.pt")
        a = torch.from_numpy(fields).to(device)
        u = torch.from_numpy(states).to(device)
        av, uv = (torch.from_numpy(value).to(device) for value in validation)
        del fields, states, validation
        metric = FEML2(a.shape[-1]).to(device)
        started = time.perf_counter()
        metrics = {"status": "training", "protocol_hash": protocol_hash, "epochs": config["epochs"],
            "completed_epochs": completed, "best_epoch": best["epoch"] if best else None,
            "best_validation_total": best["validation"]["total"] if best else None,
            "best_checkpoint": "best.pt", "training_wall_seconds": elapsed_before}
        end = config["epochs"] if max_new_epochs is None else min(config["epochs"], completed + max_new_epochs)
        contract = config["training_dataset_contract"]
        for epoch in range(completed+1, end+1):
            tick = time.perf_counter()
            training_values = _epoch(model, a, u, metric, arm, batch_size,
                generator=generator, optimizer=optimizer, scheduler=scheduler,
                ou_time=contract["train_time"])
            validation_values = _epoch(model, av, uv, metric, arm, config["batch_triples"],
                ou_time=contract["validation_time"])
            if not all(math.isfinite(x) for x in (*training_values.values(), *validation_values.values())):
                raise FloatingPointError(f"Nonfinite metrics at epoch {epoch}")
            history.append({"epoch": epoch, **{f"train_{k}": v for k, v in training_values.items()},
                **{f"validation_{k}": v for k, v in validation_values.items()},
                "learning_rate": optimizer.param_groups[0]["lr"], "epoch_wall_seconds": time.perf_counter()-tick})
            if best is None or validation_values["total"] < best["validation"]["total"]:
                best = _checkpoint(model, protocol, epoch, validation_values)
                atomic_torch_save(root / "best.pt", best)
            elapsed = elapsed_before + time.perf_counter()-started
            atomic_torch_save(last_path, {"protocol": protocol, "protocol_hash": protocol_hash,
                "completed_epoch": epoch, "model_state": _cpu_state(model),
                "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                "rng_state": _rng_state(generator), "history": history, "best": best, "elapsed_seconds": elapsed})
            completed = epoch
            atomic_write_json(root / "history.json", history)
            metrics = {"status": "training", "protocol_hash": protocol_hash, "epochs": config["epochs"],
                "completed_epochs": completed, "best_epoch": best["epoch"],
                "best_validation_total": best["validation"]["total"], "best_checkpoint": "best.pt",
                "training_wall_seconds": elapsed}
            atomic_write_json(metrics_path, metrics)
            print(f"x{scale} {arm} seed {seed}: epoch {epoch}/{config['epochs']} "
                  f"train={training_values['total']:.6g} val={validation_values['total']:.6g} "
                  f"({history[-1]['epoch_wall_seconds']:.1f}s)", flush=True)
        if completed == config["epochs"]:
            model.load_state_dict(best["model_state"])
            test_a, test_u = load_subset_arrays(subsets_root, scale, arm, "test")
            if (len(test_a) != config["test_triples"] or test_u.shape != test_a.shape
                    or test_a.ndim != 4 or test_a.shape[1] != 3):
                raise ValueError("Materialized test subset does not match the configured sample count")
            references = load_test_references(subsets_root, scale, arm)
            test = evaluate_model(model, test_a, test_u, metric,
                                  batch_size=config["batch_triples"], test_references=references)
            metrics.update(status="complete", test=test,
                best_checkpoint_sha256=file_sha256(root / "best.pt"),
                training_wall_seconds=elapsed_before+time.perf_counter()-started)
            atomic_write_json(metrics_path, metrics)
        elif max_new_epochs == 0:
            metrics = {"status": "training", "completed_epochs": completed, "epochs": config["epochs"]}
    return metrics


__all__ = ["PhysicalFNO2d", "FEML2", "batch_losses", "evaluate_model", "load_checkpoint",
           "atomic_torch_save", "validate_training_config", "run_job"]
