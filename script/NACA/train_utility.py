"""Training, validation, and epoch-level restart for the NACA FNO experiments."""

from __future__ import annotations

import argparse
import contextlib
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Iterator, Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.func import jvp
from torch.utils.data import DataLoader

from src.fno1d import FNO1d, PhysicalFNO1d, channel_statistics
from .data_utility import _sha256
from .pressure_metrics import (
    ALL_EDGES, SUFFIXES, EXPECTED_TRAIN_POINTS, SUPPORTED_TRAIN_POINTS,
    LocalPairTripleDataset, PointDataset, TripleDataset, validate_training_layout,
    _device_batch, _surface_sample_relative_l1, centered_metrics,
    _surface_quadrature_weights as _surface_quadrature_weights,
    _surface_sample_relative_l1_values as _surface_sample_relative_l1_values,
    _pressure_force_coefficients_batch as _pressure_force_coefficients_batch,
)

Method = Literal["diol", "diol_dt"]


# Every member uses the same minibatch OneCycleLR schedule; changing this
# function changes the experiment, not just an implementation detail.
def _make_scheduler(
    optimizer: torch.optim.Optimizer,
    training_config: dict[str, Any],
    *,
    steps_per_epoch: int,
    epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Build the configured per-minibatch learning-rate scheduler."""

    scheduler_config = training_config.get("scheduler")
    if scheduler_config is None or scheduler_config == "none":
        return None
    if not isinstance(scheduler_config, dict):
        raise ValueError("training.scheduler must be an object or 'none'")
    kind = str(scheduler_config.get("kind", "one_cycle")).lower()
    if kind != "one_cycle":
        raise ValueError(f"Unsupported training scheduler: {kind}")
    if steps_per_epoch <= 0 or epochs <= 0:
        raise ValueError("OneCycleLR requires positive steps_per_epoch and epochs")
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(training_config["base_lr"]),
        div_factor=float(scheduler_config.get("div_factor", 2.0)),
        final_div_factor=float(scheduler_config.get("final_div_factor", 100.0)),
        pct_start=float(scheduler_config.get("pct_start", 0.2)),
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
    )


def _make_model(
    config: dict[str, Any], train: LocalPairTripleDataset | PointDataset, seed: int,
) -> PhysicalFNO1d:
    """Initialize one seeded FNO and fit normalization on training labels only."""
    torch.manual_seed(seed)
    model_config = config["model"]
    core = FNO1d(
        modes=int(model_config["modes"]),
        width=int(model_config["width"]),
        in_channels=int(model_config["input_channels"]),
        out_channels=int(model_config["output_channels"]),
        layers=int(model_config["layers"]),
        padding=int(model_config["padding"]),
        projection_width=int(model_config["projection_width"]),
    )
    suffixes = ("",) if isinstance(train, PointDataset) else tuple(f"_{name}" for name in SUFFIXES)
    input_mean, input_scale = channel_statistics([train.data["geometry" + s] for s in suffixes])
    output_mean, output_scale = channel_statistics([train.data["pressure" + s] for s in suffixes])
    return PhysicalFNO1d(
        core,
        input_mean=input_mean,
        input_scale=input_scale,
        output_mean=output_mean,
        output_scale=output_scale,
    )


def _batch_losses(
    model: nn.Module,
    batch: dict[str, Tensor],
    *,
    method: Method,
    derivative_weight: float,
    edges: tuple[tuple[str, str], ...] = ALL_EDGES,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Paper loss: pressure relative L1 plus weighted three-edge JVP loss.

    The fourth return value remains zero for the recorded history schema.
    The FNO baseline uses independent points in both training and validation.
    """
    predictions = model(
        torch.cat([batch[f"geometry_{suffix}"] for suffix in SUFFIXES], dim=0)
    ).chunk(len(SUFFIXES), dim=0)
    output_loss = torch.stack(
        [
            _surface_sample_relative_l1(
                prediction - batch[f"pressure_{suffix}"],
                batch[f"pressure_{suffix}"],
                batch[f"geometry_{suffix}"],
            )
            for suffix, prediction in zip(SUFFIXES, predictions, strict=True)
        ]
    ).mean()
    if method not in ("diol", "diol_dt"):
        raise ValueError(f"Unsupported derivative method: {method}")
    reference, geometry_delta, pressure_delta = (
        torch.cat([batch[f"edge_{kind}_{left}_{right}"] for left, right in edges], dim=0)
        for kind in ("location", "direction", "target")
    )
    _, tangent = jvp(model, (reference,), (geometry_delta,))
    derivative_loss = _surface_sample_relative_l1(tangent - pressure_delta, pressure_delta, reference)
    total = output_loss + derivative_weight * derivative_loss
    return total, output_loss, derivative_loss, output_loss.new_zeros(())


def _epoch(
    model: nn.Module,
    loader: DataLoader[dict[str, Tensor]],
    *,
    method: Method,
    derivative_weight: float,
    edges: tuple[tuple[str, str], ...],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = np.zeros(4, dtype=np.float64)
    seen = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for cpu_batch in loader:
            batch = _device_batch(cpu_batch, device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            losses = _batch_losses(
                model,
                batch,
                method=method,
                derivative_weight=derivative_weight,
                edges=edges,
            )
            if optimizer is not None:
                losses[0].backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            batch_size = batch["geometry_center"].shape[0]
            totals += np.asarray([float(value.detach()) for value in losses]) * batch_size
            seen += batch_size
    if seen != len(loader.dataset):
        raise RuntimeError(f"Epoch consumed {seen}, expected {len(loader.dataset)}")
    totals /= seen
    return {
        "total": float(totals[0]),
        "output": float(totals[1]),
        "derivative": float(totals[2]),
        "drag": float(totals[3]),
    }


def _epoch_points(
    model: nn.Module,
    loader: DataLoader[dict[str, Tensor]],
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
) -> dict[str, float]:
    model.train(optimizer is not None)
    total = 0.0
    seen = 0
    context = torch.enable_grad() if optimizer is not None else torch.no_grad()
    with context:
        for cpu_batch in loader:
            batch = _device_batch(cpu_batch, device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            pressure = batch["pressure"]
            geometry = batch["geometry"]
            loss = _surface_sample_relative_l1(
                model(geometry) - pressure, pressure, geometry
            )
            if optimizer is not None:
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            size = geometry.shape[0]
            total += float(loss.detach()) * size
            seen += size
    if seen != len(loader.dataset):
        raise RuntimeError(f"Epoch consumed {seen}, expected {len(loader.dataset)}")
    value = total / seen
    return {"total": value, "output": value, "derivative": 0.0, "drag": 0.0}


def _save_torch_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _capture_rng(generator: torch.Generator) -> dict[str, Any]:
    name, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, has_gauss, cached),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader_generator": generator.get_state(),
    }


def _restore_rng(state: dict[str, Any], generator: torch.Generator) -> None:
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    generator.set_state(state["loader_generator"])


def _cpu_state(model: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _fno_restart_plan(
    config: dict[str, Any], input_hashes: dict[str, str],
    *, method: str, device: torch.device, **sizes: int,
) -> dict[str, Any]:
    if input_hashes is None or set(input_hashes) != {"train", "validation", "test"}:
        raise ValueError("Restartable FNO requires train, validation, and test file hashes")
    encoded = json.dumps(config, sort_keys=True, allow_nan=False).encode("utf-8")
    return {
        "schema_version": 1,
        "model_kind": "fno",
        "method": method,
        "device": str(device),
        "config_sha256": hashlib.sha256(encoded).hexdigest(),
        "data_sha256": input_hashes,
        **sizes,
    }


def _algorithm_metadata(config: dict[str, Any]) -> dict[str, str | None]:
    from .transport import ALGORITHM_VERSIONS
    if config["training"].get("methods") == ["output"]:
        return {"linearization_point": None, "algorithm_version": "output_only"}
    point = config["training"].get("linearization_point")
    if point not in ALGORITHM_VERSIONS:
        raise ValueError("Unsupported linearization point")
    return {"linearization_point": point, "algorithm_version": ALGORITHM_VERSIONS[point]}


def preflight_algorithm_output(output_dir: Path, method: str, point: str | None) -> None:
    """Reject incompatible artifacts before locks, config writes, or array loads."""
    from .transport import ALGORITHM_VERSIONS, canonical_algorithm, training_point
    point = training_point(method, point)
    output_dir = Path(output_dir)
    resolved = output_dir / "config.resolved.json"
    method_dir = output_dir / method
    if not resolved.exists():
        if any((method_dir/name).exists() for name in ("last.pt", "best.pt", "metrics.json", "history.json")):
            raise ValueError("Training products exist without config.resolved.json; use a distinct output directory")
        return
    with resolved.open(encoding="utf-8") as stream:
        frozen = json.load(stream)["training"]
    if method == "output":
        if frozen.get("methods") != ["output"] or frozen.get("lambda_df") != 0:
            raise ValueError("Training algorithm config differs from output-only FNO")
        return
    geometry = canonical_algorithm(frozen.get("derivative_geometry", {}))
    if (frozen.get("linearization_point") != point or geometry.get("linearization_point") != point
            or geometry.get("algorithm_version") != ALGORITHM_VERSIONS[point]):
        raise ValueError("Training algorithm config differs; use a distinct output directory")
    metrics = method_dir / "metrics.json"
    if metrics.exists():
        with metrics.open(encoding="utf-8") as stream:
            saved = canonical_algorithm(json.load(stream))
        if (saved.get("linearization_point") != point or saved.get("algorithm_version") != ALGORITHM_VERSIONS[point]):
            raise ValueError("Training algorithm metrics differ; use a distinct output directory")


def _fit_epochs(
    model, train_loader, validation_loader, *, method, run_epoch, epochs,
    optimizer, scheduler, generator, plan, method_dir, device,
):
    """Resume both training arms at epoch boundaries and restore the best weights."""
    history: list[dict[str, float]] = []
    best_value = math.inf
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    start_epoch = 1
    elapsed_before = 0.0
    last_path = method_dir / "last.pt"
    method_dir.mkdir(parents=True, exist_ok=True)
    outputs = ("best.pt", "metrics.json")
    if method != "output":
        outputs += ("history.json",)
    if last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        if saved["plan"] != plan:
            raise ValueError("FNO resume plan differs from last.pt; use a distinct output directory")
        completed_epoch = int(saved["completed_epoch"])
        if not 0 <= completed_epoch <= epochs:
            raise ValueError("FNO resume epoch is outside the configured training run")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        if scheduler is None:
            if saved["scheduler_state"] is not None:
                raise ValueError("FNO resume scheduler differs from the configured scheduler")
        else:
            scheduler.load_state_dict(saved["scheduler_state"])
        _restore_rng(saved["rng_state"], generator)
        history = saved["history"]
        best_value = float(saved["best_validation_total"])
        best_epoch = int(saved["best_epoch"])
        best_state = saved["best_model_state"]
        elapsed_before = float(saved["elapsed_seconds"])
        if len(history) != completed_epoch or (
            completed_epoch and int(history[-1]["epoch"]) != completed_epoch
        ):
            raise ValueError("FNO resume history does not match the completed epoch")
        start_epoch = completed_epoch + 1
    elif any((method_dir / name).exists() for name in outputs):
        raise RuntimeError("FNO outputs exist without last.pt; inspect before restarting")
    started = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        train_values = run_epoch(model, train_loader, device=device, optimizer=optimizer, scheduler=scheduler)
        validation_values = run_epoch(model, validation_loader, device=device, optimizer=None, scheduler=None)
        if not all(math.isfinite(value) for value in [*train_values.values(), *validation_values.values()]):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        record = {
            "epoch": float(epoch),
            **{f"train_{key}": value for key, value in train_values.items()},
            **{f"validation_{key}": value for key, value in validation_values.items()},
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        if validation_values["total"] < best_value:
            best_value = validation_values["total"]
            best_epoch = epoch
            best_state = _cpu_state(model)
        _save_torch_atomic(last_path, {
            "schema_version": 1,
            "plan": plan,
            "completed_epoch": epoch,
            "model_state": _cpu_state(model),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "rng_state": _capture_rng(generator),
            "history": history,
            "best_validation_total": best_value,
            "best_epoch": best_epoch,
            "best_model_state": best_state,
            "elapsed_seconds": elapsed_before + time.perf_counter() - started,
        })
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            summary = (f"[{method}] epoch {epoch}/{epochs}: "
                       f"train={train_values['total']:.5e} val={validation_values['total']:.5e}")
            if method != "output":
                summary += (f" val_Cp={validation_values['output']:.5e} "
                            f"val_DF={validation_values['derivative']:.5e} "
                            f"val_CD={validation_values['drag']:.5e}")
            print(summary, flush=True)
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    return history, best_epoch, best_value, elapsed_before + time.perf_counter() - started


def _train_diol_method(
    method: Method,
    config: dict[str, Any],
    train: LocalPairTripleDataset,
    validation: LocalPairTripleDataset,
    test: TripleDataset,
    *,
    output_dir: Path,
    device: torch.device,
    input_hashes: dict[str, str],
) -> dict[str, Any]:
    if method not in ("diol", "diol_dt"):
        raise ValueError("The DIOL trainer supports only the three-point method")
    training_config = config["training"]
    point = _algorithm_metadata(config)["linearization_point"]
    from .transport import training_point
    training_point(method, point)
    if train.linearization_point != point or validation.linearization_point != point:
        raise ValueError("Training/validation derivative locations disagree with the algorithm configuration")
    derivative_weight = float(training_config["lambda_df"])
    if not math.isfinite(derivative_weight) or derivative_weight < 0.0:
        raise ValueError("lambda_df must be finite and nonnegative")
    functional = training_config.get("functional_loss", {})
    drag_weight = float(functional.get("lambda_drag", 0.0))
    drag_epsilon = float(functional.get("drag_relative_epsilon", 1.0e-8))
    if drag_weight != 0.0:
        raise ValueError("The registered three-neighbor comparison requires lambda_drag=0")
    if not math.isfinite(drag_epsilon) or drag_epsilon <= 0.0:
        raise ValueError("drag_relative_epsilon must be finite and positive")
    edge_mode = str(training_config.get("local_secant_edges", "all_three"))
    if edge_mode != "all_three":
        raise ValueError("The registered three-neighbor comparison requires all_three edges")
    return _train_method(
        method, config, train, validation, test, output_dir=output_dir, device=device,
        input_hashes=input_hashes, derivative_weight=derivative_weight, drag_epsilon=drag_epsilon,
    )


def _train_output_method(
    config: dict[str, Any], train: PointDataset, validation: PointDataset,
    test_path: Path, *, output_dir: Path, device: torch.device,
    input_hashes: dict[str, str], expected_train_points: int = EXPECTED_TRAIN_POINTS,
) -> dict[str, Any]:
    training = config["training"]
    if len(train) != expected_train_points:
        raise ValueError(f"Expected {expected_train_points} training points, found {len(train)}")
    if str(training.get("model_kind", "fno")) != "fno":
        raise ValueError("The single-point trainer requires an FNO")
    if float(training.get("functional_loss", {}).get("lambda_drag", 0.0)) != 0.0:
        raise ValueError("The pointwise comparison requires lambda_drag=0")
    epochs = int(training["epochs"])
    triple_batch_size = int(training["batch_size_pairs"])
    point_batch_size = 3 * triple_batch_size
    if epochs <= 0 or triple_batch_size <= 0 or len(train) % point_batch_size:
        raise ValueError("Positive epochs and an exact point batch partition are required")
    return _train_method(
        "output", config, train, validation, test_path, output_dir=output_dir,
        device=device, input_hashes=input_hashes,
    )


def _train_method(
    method: str, config: dict[str, Any], train: PointDataset | LocalPairTripleDataset,
    validation: PointDataset | LocalPairTripleDataset, test: TripleDataset | Path,
    *, output_dir: Path, device: torch.device, input_hashes: dict[str, str],
    derivative_weight: float = 0.0, drag_epsilon: float = 1.0e-8,
) -> dict[str, Any]:
    """Match the training label count per batch and keep the original validation batch sizes."""
    training = config["training"]
    output_only = method == "output"
    batch_size = int(training["batch_size_pairs"])
    train_batch_size = 3 * batch_size if output_only else batch_size
    epochs = int(training["epochs"])
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = _make_model(config, train, seed).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(training["base_lr"]),
        weight_decay=float(training["weight_decay"]),
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train, batch_size=train_batch_size, shuffle=True, generator=generator,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation, batch_size=batch_size, shuffle=False,
        pin_memory=device.type == "cuda",
    )
    scheduler = _make_scheduler(
        optimizer, training, steps_per_epoch=len(train_loader), epochs=epochs,
    )

    if output_only:
        run_epoch = _epoch_points
        if len(train_loader) != len(train) // train_batch_size:
            raise ValueError("Optimizer steps do not match the fixed point count")
        plan = _fno_restart_plan(
            config, input_hashes, method=method, device=device,
            train_points=len(train), validation_points=len(validation),
            point_batch_size=train_batch_size, steps_per_epoch=len(train_loader), epochs=epochs,
        )
    else:
        run_epoch = partial(_epoch, method=method, derivative_weight=derivative_weight, edges=ALL_EDGES)
        plan = _fno_restart_plan(
            config, input_hashes, method=method, device=device, train_triples=len(train),
            validation_triples=len(validation), test_triples=len(test),
        )

    method_dir = output_dir / method
    history, best_epoch, best_value, elapsed = _fit_epochs(
        model, train_loader, validation_loader, method=method, run_epoch=run_epoch,
        epochs=epochs, optimizer=optimizer, scheduler=scheduler, generator=generator,
        plan=plan, method_dir=method_dir, device=device,
    )
    checkpoint = {
        "method": method,
        "model_kind": "fno",
        "best_epoch": best_epoch,
        "model_config": model.core.config(),
        "state_dict": _cpu_state(model),
        "experiment_config": config,
    }
    if output_only:
        checkpoint.update(
            training_data_kind="selected_single_points", **_algorithm_metadata(config),
            train_points=len(train), point_batch_size=train_batch_size, steps_per_epoch=len(train_loader),
        )
        extra = {
            "training_data_kind": "selected_single_points",
            "points_per_epoch": len(train),
            "point_batch_size": train_batch_size,
            "validation_points": len(validation),
            "validation_output_shapes": len(validation),
            "validation_outputs": len(validation),
        }
    else:
        checkpoint.update(
            training_data_kind="three_neighbors_without_base", local_secant_edge_mode="all_three",
            **_algorithm_metadata(config),
        )
        extra = {
            "training_data_kind": "three_neighbors_without_base",
            "local_secant_edge_mode": "all_three",
            "secants_per_triple": len(ALL_EDGES),
            "drag_loss_kind": "mean_per_airfoil_relative_l1_against_su2_CD",
            "drag_relative_epsilon": drag_epsilon,
            "drag_prediction": "differentiable_pressure_integral_from_predicted_Cp",
            "triples_per_epoch": len(train),
            "output_shapes_per_epoch": 3 * len(train),
            "secants_per_epoch": len(ALL_EDGES) * len(train),
            "beta": train.beta,
            "rho": train.rho,
            "validation_outputs": 3 * len(validation),
        }
    _save_torch_atomic(method_dir / "best.pt", checkpoint)
    _write_json_atomic(method_dir / "history.json", history)
    if isinstance(test, Path):
        test = TripleDataset(test)
    metrics: dict[str, Any] = {
        "method": method,
        **_algorithm_metadata(config),
        "model_kind": "fno",
        "seed": seed,
        **extra,
        "best_epoch": best_epoch,
        "validation_selection_loss": best_value,
        "training_wall_seconds": elapsed,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "training_loss_kind": "surface_sample_relative_l1",
        "derivative_weight": derivative_weight,
        "drag_weight": 0.0,
        "checkpoint_metric": "validation_total_loss",
        "optimizer": "Adam",
        "base_learning_rate": float(training["base_lr"]),
        "weight_decay": float(training["weight_decay"]),
        "scheduler": training["scheduler"],
        "steps_per_epoch": len(train_loader),
        "test_sampling_kind": test.sampling_kind,
        "test_distance": test.test_distance,
        **centered_metrics(
            model, test, batch_size=batch_size, device=device, aoa_deg=float(config["su2"]["angle_of_attack_deg"]),
            derivative_weight=derivative_weight, drag_epsilon=drag_epsilon,
        ),
    }
    metrics["data_sha256"] = input_hashes
    metrics["checkpoint_sha256"] = _sha256(method_dir / "best.pt")
    _write_json_atomic(method_dir / "metrics.json", metrics)
    return metrics


@contextlib.contextmanager
def _fno_training_lock(output_dir: Path) -> Iterator[None]:
    """Prevent concurrent restartable FNO processes from sharing an output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "training.lock").open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Another restartable FNO training process owns this output directory") from error
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Another restartable FNO training process owns this output directory") from error
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _training_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def train_diol_fno(args: argparse.Namespace) -> dict[str, Any]:
    """Run one DIOL training job, preserving epoch-level restart semantics."""
    requested_methods = getattr(args, "methods", None)
    method = "diol" if requested_methods is None else requested_methods[0] if len(requested_methods) == 1 else None
    if method not in ("diol", "diol_dt"):
        raise ValueError("Choose exactly one DIOL method: diol (chord) or diol_dt")
    from .transport import fit_geometry_transport, ou_pair_parameters, training_point
    point = training_point(method, getattr(args, "linearization_point", None))
    preflight_algorithm_output(args.output_dir, method, point)
    with args.config.open(encoding="utf-8") as stream:
        config = json.load(stream)
    validate_training_layout(args.dataset_dir / "train.npz", config, method)
    config["training"]["methods"] = [method]
    if args.epochs is not None:
        config["training"]["epochs"] = int(args.epochs)
    if args.seed is not None:
        config["seed"] = int(args.seed)
    if args.edge_mode is not None:
        config["training"]["local_secant_edges"] = args.edge_mode
    if getattr(args, "model_kind", None) is not None:
        config["training"]["model_kind"] = args.model_kind
    if getattr(args, "lambda_df", None) is not None:
        config["training"]["lambda_df"] = args.lambda_df
    if args.lambda_drag is not None:
        config["training"].setdefault("functional_loss", {})["lambda_drag"] = args.lambda_drag
    model_kind = str(config["training"].get("model_kind", "fno"))
    if model_kind != "fno":
        raise ValueError(f"Unsupported model kind: {model_kind}")
    config["training"]["linearization_point"] = point
    transport, record = fit_geometry_transport(args.dataset_dir / "train.npz")
    record.update(implementation_sha256=_sha256(Path(__file__).with_name("transport.py")))
    with np.load(args.dataset_dir / "train.npz", allow_pickle=False) as archive:
        pair_parameters = ou_pair_parameters(archive)
    record.update(**_algorithm_metadata(config), **pair_parameters,
                  method="analytic_dt" if method == "diol_dt" else "physical_chord",
                  location="T(latent_midpoint/q_t)",
                  direction_scale=1.0, difference_orientation="right_minus_left",
                  latent_mean=0.0)
    if method == "diol":
        with np.load(args.dataset_dir / "validation.npz", allow_pickle=False) as archive:
            validation_pair_parameters = ou_pair_parameters(archive)
        record.update(direction="geometry_right-geometry_left",
                      validation_pair_parameters=validation_pair_parameters)
    config["training"]["derivative_geometry"] = record
    resolved_path = args.output_dir / "config.resolved.json"
    if resolved_path.exists():
        with resolved_path.open(encoding="utf-8") as stream:
            if json.load(stream) != config:
                raise ValueError("Restartable FNO config differs; use a distinct output directory")
    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir == dataset_dir or output_dir.is_relative_to(dataset_dir):
        raise ValueError("Restartable FNO output directory must be separate from the dataset")
    input_hashes = {
        split: _sha256(args.dataset_dir / f"{split}.npz")
        for split in ("train", "validation", "test")
    }
    train = LocalPairTripleDataset(args.dataset_dir / "train.npz", edge_transport=transport,
                                  method=method, linearization_point=point)
    validation = LocalPairTripleDataset(args.dataset_dir / "validation.npz", edge_transport=transport,
                                       method=method, linearization_point=point)
    validate_training_layout(args.dataset_dir / "validation.npz", config, "diol")
    if len(validation) != config["data"]["local_pair_triples"]["validation"]:
        raise ValueError("DIOL validation triple count differs from configuration")
    test = TripleDataset(args.dataset_dir / "test.npz")
    device = _training_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not resolved_path.exists():
        _write_json_atomic(resolved_path, config)
    result = {
        "dataset_dir": str(args.dataset_dir.resolve()),
        "device": str(device),
        "seed": int(config["seed"]),
        "epochs": int(config["training"]["epochs"]),
        "edge_mode": str(config["training"]["local_secant_edges"]),
        "model_kind": str(config["training"].get("model_kind", "fno")),
        "methods": {
            method: _train_diol_method(
                method, config, train, validation, test, output_dir=args.output_dir,
                device=device, input_hashes=input_hashes,
            )
        },
    }
    _write_json_atomic(args.output_dir / "comparison.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def train_output_fno(args: argparse.Namespace) -> dict[str, Any]:
    preflight_algorithm_output(args.output_dir, "output", getattr(args, "linearization_point", None))
    expected_train_points = int(args.expected_train_points)
    if expected_train_points not in SUPPORTED_TRAIN_POINTS:
        raise ValueError(f"Supported point counts are {SUPPORTED_TRAIN_POINTS}")
    with args.config.open(encoding="utf-8") as stream:
        config = json.load(stream)
    validate_training_layout(args.train_npz, config, "output")
    config["training"]["methods"] = ["output"]
    config["training"]["model_kind"] = "fno"
    config["training"]["epochs"] = int(args.epochs)
    config["training"]["lambda_df"] = 0.0
    config["training"].setdefault("functional_loss", {})["lambda_drag"] = 0.0
    if args.seed is not None:
        config["seed"] = int(args.seed)
    train_path = args.train_npz.resolve()
    validation_path = args.validation_npz.resolve()
    test_path = args.test_npz.resolve()
    input_hashes = {
        "train": _sha256(train_path),
        "validation": _sha256(validation_path),
        "test": _sha256(test_path),
    }
    resolved_path = args.output_dir / "config.resolved.json"
    if resolved_path.exists():
        with resolved_path.open(encoding="utf-8") as stream:
            if json.load(stream) != config:
                raise ValueError("Resolved config differs; use a distinct output directory")
    else:
        _write_json_atomic(resolved_path, config)
    train = PointDataset(train_path, expected_count=expected_train_points)
    validate_training_layout(validation_path, config, "output")
    validation = PointDataset(validation_path, expected_count=config["heldout_protocol"]["fno_validation_points"])
    device = _training_device(args.device)
    metrics = _train_output_method(
        config, train, validation, test_path, output_dir=args.output_dir,
        device=device, input_hashes=input_hashes,
        expected_train_points=expected_train_points,
    )
    result = {
        "method": "output",
        "dataset_files": {
            "train": str(train_path),
            "validation": str(validation_path),
            "test": str(test_path),
        },
        "data_sha256": input_hashes,
        "device": str(device),
        "seed": int(config["seed"]),
        "epochs": int(config["training"]["epochs"]),
        "metrics": metrics,
    }
    _write_json_atomic(args.output_dir / "comparison.json", result)
    return result
