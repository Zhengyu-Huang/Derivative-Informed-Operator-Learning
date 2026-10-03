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


def test_training_defaults_use_generated_subsets_and_runs_under_data() -> None:
    args = train_fno.build_parser().parse_args([
        "--scale", "1", "--arm", "diol", "--seed", "20260920",
    ])
    assert args.data_root == train_fno.REPOSITORY_ROOT / "data/NACA/data/subsets"
    assert args.output_root == train_fno.REPOSITORY_ROOT / "data/NACA/data/training"


def test_training_plan_covers_all_paper_members(tmp_path: Path) -> None:
    """The CLI must address all 4 scales x 2 arms x 5 independent seeds."""

    arguments = argparse.Namespace(
        all=True, scale=None, arm=None, seed=None,
        data_root=tmp_path / "data/NACA/data/subsets",
        output_root=tmp_path / "data/NACA/data/training",
    )
    jobs = train_fno.plan_jobs(arguments)
    assert len(jobs) == 40
    assert len({job.checkpoint for job in jobs}) == 40
    assert {(job.scale, job.arm, job.seed) for job in jobs} == set(
        product(train_fno.SCALES, train_fno.ARMS, train_fno.SEEDS)
    )
    assert jobs[0].dataset_dir == tmp_path / "data/NACA/data/subsets/x1/diol"
    assert jobs[-1].checkpoint == tmp_path / "data/NACA/data/training/x8/output/seed20260924/output/best.pt"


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


@pytest.mark.parametrize("arm", ["diol", "output"])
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
                        lambda args: fake_trainer("diol", args))
    monkeypatch.setattr(train_utility, "train_output_fno",
                        lambda args: fake_trainer("output", args))

    assert train_fno.run_job(job, epochs=7, device="cpu") == job.checkpoint
    assert len(calls) == 1
    method, args = calls[0]
    assert method == arm
    assert args.config == job.dataset_dir / "config.input.json"
    assert args.output_dir == job.output_dir
    assert (args.epochs, args.seed, args.device) == (7, job.seed, "cpu")
    if arm == "diol":
        assert args.dataset_dir == job.dataset_dir
        assert (args.edge_mode, args.model_kind, args.methods) == (
            "all_three", "fno", ["diol"]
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
