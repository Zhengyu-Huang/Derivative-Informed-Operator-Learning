"""Fast checks of the portable FNO training path; no SU2 or long training run."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from script.NACA import train_fno, train_utility
from script.NACA.evaluate_ensembles import load_model
from src.fno1d import FNO1d, PhysicalFNO1d
from script.NACA.transport import evaluate_transport, fit_geometry_transport, prepare_dt_edges, transport_jvp


def test_training_defaults_use_generated_subsets_and_runs_under_data() -> None:
    args = train_fno.build_parser().parse_args([
        "--scale", "1", "--arm", "diol", "--seed", "20260920",
    ])
    assert args.data_root == train_fno.REPOSITORY_ROOT / "data/NACA/data/m3_t2p5e-3/subsets"
    assert args.output_root == train_fno.REPOSITORY_ROOT / "data/NACA/data/m3_t2p5e-3/training"


def test_training_plan_covers_all_paper_members(tmp_path: Path) -> None:
    """The CLI must address all 4 scales x 3 arms x 5 independent seeds."""

    arguments = argparse.Namespace(
        all=True, scale=None, arm=None, seed=None,
        data_root=tmp_path / "data/NACA/data/subsets",
        output_root=tmp_path / "data/NACA/data/training",
    )
    jobs = train_fno.plan_jobs(arguments)
    assert len(jobs) == 60
    assert len({job.checkpoint for job in jobs}) == 60
    assert {(job.scale, job.arm, job.seed) for job in jobs} == set(
        product(train_fno.SCALES, train_fno.ARMS, train_fno.SEEDS)
    )
    assert jobs[0].dataset_dir == tmp_path / "data/NACA/data/subsets/x1/diol"
    assert jobs[-1].checkpoint == tmp_path / "data/NACA/data/training/x8/output/seed20260924/output/best.pt"
    dt_job = next(job for job in jobs if job.arm == "diol_dt")
    assert dt_job.dataset_dir == jobs[0].dataset_dir
    assert dt_job.checkpoint == tmp_path / "data/NACA/data/training/x1/diol_dt/seed20260920/diol_dt/best.pt"


def test_training_utility_contains_both_methods() -> None:
    """Both numerical trainers live under the single training CLI."""

    assert callable(train_utility._surface_sample_relative_l1)
    assert callable(train_utility.train_output_fno)
    assert callable(train_utility.train_diol_fno)
    assert callable(train_utility._batch_losses)
    assert len(train_utility.ALL_EDGES) == 3


def test_training_cli_dry_run_plans_without_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(train_fno, "_preflight", lambda *_: pytest.fail("dry-run preflighted data"))
    monkeypatch.setattr(train_fno, "run_job", lambda *_, **__: pytest.fail("dry-run trained a model"))
    train_fno.main([
        "--scale", "1", "--arm", "diol", "--seed", "20260920",
        "--data-root", str(tmp_path / "data/NACA/data/subsets"),
        "--output-root", str(tmp_path / "data/NACA/data/training"), "--dry-run",
    ])
    planned = json.loads(capsys.readouterr().out)
    assert len(planned) == 1
    assert (planned[0]["scale"], planned[0]["arm"], planned[0]["seed"]) == (1, "diol", 20260920)
    assert planned[0]["checkpoint"] == str(
        tmp_path / "data/NACA/data/training/x1/diol/seed20260920/diol/best.pt"
    )
    assert not (tmp_path / "data/NACA/data/training").exists()


@pytest.mark.parametrize("arm", ["diol", "diol_dt", "output"])
def test_training_job_dispatches_to_matching_utility_method(
    arm: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI passes each arm's data and fixed settings to its numerical method."""
    job = train_fno.TrainingJob(
        scale=2, arm=arm, seed=20260921,
        dataset_dir=tmp_path / "data/NACA/data/subsets" / "x2" / arm,
        output_dir=tmp_path / "data/NACA/data/training" / "x2" / arm / "seed20260921",
    )
    calls: list[tuple[str, argparse.Namespace]] = []
    locked = False

    @contextmanager
    def fake_lock(path: Path):
        nonlocal locked
        assert path == job.output_dir
        locked = True
        try:
            yield
        finally:
            locked = False

    def fake_trainer(method: str, args: argparse.Namespace) -> dict:
        assert locked
        calls.append((method, args))
        job.checkpoint.parent.mkdir(parents=True)
        job.checkpoint.write_bytes(b"stub checkpoint")
        return {}

    monkeypatch.setattr(train_utility, "_fno_training_lock", fake_lock)
    monkeypatch.setattr(train_utility, "train_diol_fno",
                        lambda args: fake_trainer(args.methods[0], args))
    monkeypatch.setattr(train_utility, "train_output_fno",
                        lambda args: fake_trainer("output", args))

    assert train_fno.run_job(job, epochs=7, device="cpu") == job.checkpoint
    assert len(calls) == 1
    method, args = calls[0]
    assert method == arm
    assert args.config == job.dataset_dir / "config.input.json"
    assert args.output_dir == job.output_dir
    assert (args.epochs, args.seed, args.device) == (7, job.seed, "cpu")
    if arm in ("diol", "diol_dt"):
        assert args.dataset_dir == job.dataset_dir
        assert (args.edge_mode, args.model_kind, args.methods) == (
            "all_three", "fno", [arm]
        )
        assert (args.lambda_df, args.lambda_drag, args.restartable_fno) == (
            1.0, 0.0, True
        )
    else:
        assert args.train_npz == job.dataset_dir / "train.npz"
        assert args.validation_npz == job.dataset_dir / "validation.npz"
        assert args.test_npz == job.dataset_dir / "test.npz"
        assert args.expected_train_points == 3072 * job.scale


def test_three_edge_jvp_loss_matches_exact_linear_pressure() -> None:
    """DIOL compares a midpoint JVP to each matching pressure secant."""

    class LinearPressure(torch.nn.Module):
        def forward(self, geometry: torch.Tensor) -> torch.Tensor:
            return geometry[:, :2, :]

    x = torch.linspace(0.05, 0.95, 16).repeat(2, 1)
    center = torch.stack((0.1 * x, -0.1 * x, x), dim=1)
    offset = torch.zeros_like(center)
    offset[:, 0, :] = 0.01 * x
    offset[:, 1, :] = -0.01 * x
    geometries = {
        "center": center,
        "minus": center - offset,
        "plus": center + 2.0 * offset,
    }
    batch = {
        **{f"geometry_{name}": value for name, value in geometries.items()},
        **{f"pressure_{name}": value[:, :2, :] for name, value in geometries.items()},
    }
    total, pressure, derivative, drag = train_utility._batch_losses(
        LinearPressure(), batch, method="diol", derivative_weight=1.0,
        edges=train_utility.ALL_EDGES,
    )
    assert len(train_utility.ALL_EDGES) == 3
    assert float(total) == pytest.approx(0.0, abs=1e-6)
    assert float(pressure) == pytest.approx(0.0, abs=1e-6)
    assert float(derivative) == pytest.approx(0.0, abs=1e-6)
    assert float(drag) == 0.0


def test_no_base_training_uses_three_neighbors_and_ignores_base_metadata(tmp_path: Path) -> None:
    x = np.linspace(0.05, 0.95, 16)[None, :]
    fields = {}
    for index, suffix in enumerate(train_utility.SUFFIXES, 1):
        geometry = np.stack((0.1 * x + index * 0.01, -0.1 * x, x), axis=1)
        fields.update({f"geometry_{suffix}": geometry,
                       f"pressure_{suffix}": geometry[:, :2],
                       f"lift_{suffix}": np.zeros(1), f"drag_{suffix}": np.zeros(1)})
    fields.update(training_layout=np.asarray("three_neighbors_without_base"),
                  endpoint_roles=np.asarray(["neighbor_1", "neighbor_2", "neighbor_3"]),
                  training_time=np.asarray(0.0025), rho=np.asarray(math.exp(-0.0025)),
                  beta=np.asarray(math.sqrt(-math.expm1(-0.005))),
                  geometry_base=np.full((1, 3, 16), np.nan),
                  pressure_base=np.full((1, 2, 16), np.nan))
    path = tmp_path / "train.npz"
    np.savez_compressed(path, **fields)
    config = {"training_neighbors_without_base": {"enabled": True, "count": 3, "time": 0.0025}}
    train_utility.validate_training_layout(path, config, "diol")
    data = train_utility.LocalPairTripleDataset(path)
    assert "geometry_base" not in data.data and "pressure_base" not in data.data
    assert sum(data.data[f"geometry_{s}"].shape[0] for s in train_utility.SUFFIXES) == 3

    class LinearPressure(torch.nn.Module):
        def forward(self, geometry: torch.Tensor) -> torch.Tensor:
            return geometry[:, :2]

    losses = train_utility._batch_losses(LinearPressure(), data.data, method="diol", derivative_weight=1.)
    assert all(float(value) == pytest.approx(0., abs=1e-6) for value in losses)
    # The same-shaped original archive must not silently become no-base data.
    fields["endpoint_roles"] = np.asarray(["base", "neighbor_1", "neighbor_2"])
    np.savez_compressed(path, **fields)
    with pytest.raises(ValueError, match="does not match M=3"):
        train_utility.validate_training_layout(path, config, "diol")


def test_no_base_training_rejects_legacy_config_and_unmarked_archive(tmp_path: Path) -> None:
    path = tmp_path / "train.npz"
    np.savez_compressed(path, rho=np.asarray(math.exp(-0.00125)))
    with pytest.raises(ValueError, match="regenerate data"):
        train_utility.validate_training_layout(path, {}, "diol")
    config = {"training_neighbors_without_base": {"enabled": True, "count": 3, "time": 0.0025}}
    with pytest.raises(ValueError, match="lacks no-base metadata"):
        train_utility.validate_training_layout(path, config, "diol")
    with pytest.raises(ValueError, match="independent Sobol pool"):
        train_utility.validate_training_layout(path, config, "output")
    np.savez_compressed(path, sampling_kind=np.asarray("independent_scrambled_sobol"),
                        endpoint_role=np.asarray("independent_fno"))
    train_utility.validate_training_layout(path, config, "output")


def test_generated_test_metadata_is_read_from_npz(tmp_path: Path) -> None:
    path = tmp_path / "test.npz"
    fields = {
        **{f"geometry_{suffix}": np.zeros((1, 3, 8)) for suffix in train_utility.SUFFIXES},
        **{f"pressure_{suffix}": np.zeros((1, 2, 8)) for suffix in train_utility.SUFFIXES},
        **{f"lift_{suffix}": np.zeros(1) for suffix in train_utility.SUFFIXES},
        **{f"drag_{suffix}": np.zeros(1) for suffix in train_utility.SUFFIXES},
        "direction_center": np.zeros((1, 3, 8)),
        "pressure_derivative_center": np.zeros((1, 2, 8)),
        "rho": np.asarray(math.exp(-0.005)),
        "beta": np.asarray(math.sqrt(-math.expm1(-0.01))),
        "half_step": np.asarray(math.sqrt(-math.expm1(-0.01)) / 2),
        "sampling_kind": np.asarray("uniform_center_symmetric_probit_tangent"),
    }
    np.savez_compressed(path, **fields)
    test = train_utility.TripleDataset(path)
    assert test.sampling_kind == "uniform_center_symmetric_probit_tangent"
    assert test.ou_time == pytest.approx(0.005)


def test_fno_checkpoint_loads_with_same_pressure(tmp_path: Path) -> None:
    """Model state and physical normalization survive the repository move."""

    torch.manual_seed(12)
    core = FNO1d(modes=4, width=8, layers=2, padding=2, projection_width=12)
    model = PhysicalFNO1d(
        core,
        input_mean=torch.tensor([0.1, -0.1, 0.5]),
        input_scale=torch.tensor([0.2, 0.2, 0.3]),
        output_mean=torch.tensor([0.2, -0.2]),
        output_scale=torch.tensor([0.5, 0.5]),
    ).eval()
    checkpoint = tmp_path / "best.pt"
    torch.save({
        "model_kind": "fno",
        "model_config": core.config(),
        "state_dict": model.state_dict(),
        "best_epoch": 1,
    }, checkpoint)
    restored, payload = load_model(checkpoint, torch.device("cpu"))
    sample = torch.randn(2, 3, 32)
    with torch.no_grad():
        assert torch.allclose(restored(sample), model(sample), atol=0, rtol=0)
    assert payload["best_epoch"] == 1


def _transport_archive(path: Path, *, dimension: int = 3, count: int = 12) -> dict:
    rng = np.random.default_rng(41)
    points = 16
    x = np.linspace(0, 1, points)
    baseline = np.stack((0.1 * np.sin(np.pi * x), -0.1 * np.sin(np.pi * x), x))
    basis = rng.normal(size=(dimension, 3, points))
    basis[:, 2] = 0.
    transport = {"baseline": baseline, "basis": basis, "bound": 0.005}
    arrays = {"uniform_bound_chords": np.asarray(0.005),
              "rho": np.asarray(math.exp(-.0025)), "beta": np.asarray(math.sqrt(-math.expm1(-.005))),
              "latent_base": np.full((count, dimension), np.nan),
              "training_layout": np.asarray("three_neighbors_without_base"),
              "endpoint_roles": np.asarray(["neighbor_1", "neighbor_2", "neighbor_3"]),
              "training_time": np.asarray(0.0025)}
    from scipy.special import ndtr
    for suffix in train_utility.SUFFIXES:
        z = rng.normal(size=(count, dimension))
        geom = evaluate_transport(z, **transport)
        arrays.update({f"latent_{suffix}": z,
                       f"amplitude_{suffix}": .005 * (2 * ndtr(z) - 1),
                       f"geometry_{suffix}": geom,
                       f"pressure_{suffix}": geom[:, :2] ** 2 + 0.2,
                       f"lift_{suffix}": np.zeros(count), f"drag_{suffix}": np.zeros(count)})
    np.savez_compressed(path, **arrays)
    return transport


def test_discrete_transport_fit_and_analytic_jvp_match_finite_difference(tmp_path: Path) -> None:
    path = tmp_path / "train.npz"
    expected = _transport_archive(path)
    actual, record = fit_geometry_transport(path)
    assert record["fit_rank"] == 4
    assert record["maximum_training_geometry_error"] < 1e-12
    np.testing.assert_allclose(actual["basis"], expected["basis"], atol=1e-12)
    np.testing.assert_allclose(actual["baseline"], expected["baseline"], atol=1e-12)
    z = np.asarray([[0.2, -0.4, 0.7], [-0.8, .3, .1]])
    v = np.asarray([[.7, -.2, .3], [.2, -.6, .5]])
    eps = 1e-5
    fd = (evaluate_transport(z + eps * v, **actual) - evaluate_transport(z - eps * v, **actual)) / (2 * eps)
    analytic = transport_jvp(z, v, basis=actual["basis"], bound=actual["bound"])
    np.testing.assert_allclose(analytic, fd, atol=1e-11, rtol=1e-7)


def test_dt_pairs_use_latent_midpoint_half_differences_and_no_base(tmp_path: Path) -> None:
    path = tmp_path / "train.npz"
    transport = _transport_archive(path)
    edges = prepare_dt_edges(path, transport)
    with np.load(path) as a:
        left, right = a["latent_center"], a["latent_minus"]
        midpoint = (left + right) / 2
        np.testing.assert_allclose(edges["dt_location_center_minus"], evaluate_transport(midpoint, **transport))
        np.testing.assert_allclose(edges["dt_direction_center_minus"], transport_jvp(
            midpoint, (left - right) / 2, basis=transport["basis"], bound=transport["bound"]))
        np.testing.assert_allclose(edges["dt_target_center_minus"], (a["pressure_center"] - a["pressure_minus"]) / 2)
        assert not np.allclose(edges["dt_location_center_minus"], (a["geometry_center"] + a["geometry_minus"]) / 2)
    dataset = train_utility.LocalPairTripleDataset(path, dt_transport=transport)
    assert "latent_base" not in dataset.data
    model = FNO1d(modes=4, width=8, layers=2, padding=2, projection_width=12)
    loss, *_ = train_utility._batch_losses(model, dataset.data, method="diol_dt", derivative_weight=1.)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("edge_mode,drag_weight", (("one", 0.), ("center_two", 0.), ("all_three", 1.)))
def test_training_rejects_partial_edges_and_extra_drag_loss(tmp_path, edge_mode, drag_weight):
    path = tmp_path / "train.npz"
    _transport_archive(path)
    dataset = train_utility.LocalPairTripleDataset(path)
    config = json.loads((REPOSITORY_ROOT / "data/NACA/config.input.json").read_text())
    config["model"].update(modes=4, width=8, layers=2, padding=2, projection_width=12)
    config["training"]["local_secant_edges"] = edge_mode
    config["training"]["functional_loss"]["lambda_drag"] = drag_weight
    with pytest.raises(ValueError, match="requires all_three edges|requires lambda_drag=0"):
        train_utility._train_diol_method("diol", config, dataset, dataset, tmp_path / "test.npz",
                                        output_dir=tmp_path / "output", device=torch.device("cpu"))
    assert not (tmp_path / "output").exists()


def test_transport_rejects_incompatible_latent_and_rank_deficiency(tmp_path: Path) -> None:
    path = tmp_path / "train.npz"
    transport = _transport_archive(path)
    with np.load(path) as a:
        arrays = {key: a[key] for key in a.files}
    arrays["latent_minus"] = arrays["latent_minus"] + .01
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="does not reconstruct"):
        prepare_dt_edges(path, transport)
    for suffix in train_utility.SUFFIXES:
        arrays[f"amplitude_{suffix}"][:] = 0.
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="rank deficient"):
        fit_geometry_transport(path)


def test_dt_training_resume_checkpoint_and_test_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the public DT trainer with all 38 design variables and CPU FNO."""
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    _transport_archive(dataset / "train.npz", dimension=38, count=16)
    with np.load(dataset / "train.npz") as archive:
        arrays = {key: archive[key] for key in archive.files}
    validation = {**arrays, "rho": np.asarray(math.exp(-.00125)),
                  "beta": np.asarray(math.sqrt(-math.expm1(-.0025)))}
    np.savez_compressed(dataset / "validation.npz", **validation)
    beta = math.sqrt(-math.expm1(-.01))
    test = {**arrays, "rho": np.asarray(math.exp(-.005)), "beta": np.asarray(beta),
            "half_step": np.asarray(beta / 2),
            "sampling_kind": np.asarray("uniform_center_symmetric_probit_tangent"),
            "direction_center": (arrays["geometry_plus"] - arrays["geometry_minus"]) / beta,
            "pressure_derivative_center": (arrays["pressure_plus"] - arrays["pressure_minus"]) / beta}
    np.savez_compressed(dataset / "test.npz", **test)
    config = json.loads((REPOSITORY_ROOT / "data/NACA/config.input.json").read_text())
    config["model"].update(modes=4, width=8, layers=2, padding=2, projection_width=12)
    config["training"].update(batch_size_pairs=4, epochs=2)
    path = dataset / "config.input.json"
    path.write_text(json.dumps(config))
    args = argparse.Namespace(config=path, dataset_dir=dataset, output_dir=tmp_path / "training",
                              methods=["diol_dt"], epochs=2, seed=20260920, edge_mode="all_three",
                              model_kind="fno", lambda_df=1., lambda_drag=0., restartable_fno=True,
                              device="cpu")
    original_epoch = train_utility._epoch
    calls = 0

    def interrupt_second_epoch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("simulated training interruption")
        return original_epoch(*args, **kwargs)

    monkeypatch.setattr(train_utility, "_epoch", interrupt_second_epoch)
    with pytest.raises(RuntimeError, match="simulated training interruption"):
        train_utility.train_diol_fno(args)
    last_path = args.output_dir / "diol_dt/last.pt"
    assert torch.load(last_path, weights_only=False)["completed_epoch"] == 1
    monkeypatch.setattr(train_utility, "_epoch", original_epoch)
    result = train_utility.train_diol_fno(args)
    assert result["methods"]["diol_dt"]["method"] == "diol_dt"
    last = torch.load(last_path, weights_only=False)
    assert last["completed_epoch"] == 2 and len(last["history"]) == 2
    checkpoint = args.output_dir / "diol_dt/best.pt"
    model, payload = load_model(checkpoint, torch.device("cpu"))
    assert payload["method"] == "diol_dt"
    transport_record = payload["experiment_config"]["training"]["derivative_geometry"]
    assert transport_record["fit_rank"] == 39 and len(transport_record["transport_sha256"]) == 64
    train_utility.train_diol_fno(args)
    resumed = torch.load(last_path, weights_only=False)
    assert resumed["history"] == last["history"]
