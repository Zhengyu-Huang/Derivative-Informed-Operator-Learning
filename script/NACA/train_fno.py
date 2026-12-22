"""Train NACA0012 FNO and DIOL-FNO ensembles with equal label budgets.

Run from the repository root, for example::

    python -m script.NACA.train_fno --scale 1 --arm diol --seed 20260920

Both DIOL methods read the diol subset. FNO reads the output subset. Each contains
``train.npz``, ``validation.npz``, ``test.npz``, and ``config.input.json``.
Only existing SU2 labels are read here; training does not launch the solver.
Use ``--all`` to visit all four scales, three arms, and five seeds in order.
Each run has its own restart state and best checkpoint under the output root.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys


# Invoking a script by path puts script/NACA, not the repository root, on
# sys.path.  Add the root explicitly so imports work outside the source tree.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from script.NACA.data_utility import RUN_ROOT, baseline_training_root, subset_path
from script.NACA.transport import ALGORITHM_VERSIONS, CHORD_POINT, LINEARIZATION_POINTS, training_point

SCALES = (1, 2, 4, 8)
ARMS = ("diol", "diol_dt", "output")
SEEDS = (20260920, 20260921, 20260922, 20260923, 20260924)
DEFAULT_DATA_ROOT = RUN_ROOT / "subsets"


@dataclass(frozen=True)
class TrainingJob:
    """One independent model, identified by scale, training arm, and seed."""

    scale: int
    arm: str
    seed: int
    dataset_dir: Path
    output_dir: Path

    @property
    def linearization_point(self) -> str | None:
        return training_point(self.arm)

    @property
    def checkpoint(self) -> Path:
        # The original trainer appends the method directory to output_dir.
        return self.output_dir / self.arm / "best.pt"


def plan_jobs(args: argparse.Namespace) -> list[TrainingJob]:
    """Expand an explicit selection into independently restartable runs."""

    if not args.all and (args.scale is None or args.arm is None or args.seed is None):
        raise ValueError("Choose --scale, --arm, and --seed, or pass --all")
    scales = (args.scale,) if args.scale is not None else SCALES
    arms = (args.arm,) if args.arm is not None else ARMS
    seeds = (args.seed,) if args.seed is not None else SEEDS
    data_root = args.data_root.resolve()
    selected = getattr(args, "linearization_point", None)
    for arm in arms:
        training_point(arm, selected)
    source = data_root.parent
    defaults = {
        "diol": source / "training",
        "diol_dt": source / "training",
        "output": baseline_training_root(source),
    }
    return [
        TrainingJob(
            scale=scale,
            arm=arm,
            seed=seed,
            dataset_dir=subset_path(data_root, Path(f"x{scale}") / ("diol" if arm == "diol_dt" else arm)),
            output_dir=(args.output_root or defaults[arm]).resolve() / f"x{scale}" / arm / f"seed{seed}",
        )
        for scale in scales for arm in arms for seed in seeds
    ]


def _input_files(job: TrainingJob) -> dict[str, Path]:
    return {
        "config": job.dataset_dir / "config.input.json",
        "train": job.dataset_dir / "train.npz",
        "validation": job.dataset_dir / "validation.npz",
        "test": job.dataset_dir / "test.npz",
    }


def _preflight(jobs: list[TrainingJob], device: str) -> None:
    """Check all selections before the first model changes an output folder."""

    from script.NACA.train_utility import preflight_algorithm_output
    for job in jobs:
        preflight_algorithm_output(job.output_dir, job.arm, job.linearization_point)
    missing = [path for job in jobs for path in _input_files(job).values() if not path.is_file()]
    if missing:
        names = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Required generated data are missing:\n{names}")
    from script.NACA.train_utility import validate_training_layout

    checked: set[tuple[Path, str]] = set()
    for job in jobs:
        key = (job.dataset_dir, job.arm)
        if key not in checked:
            files = _input_files(job)
            config = json.loads(files["config"].read_text(encoding="utf-8"))
            validate_training_layout(files["train"], config, job.arm)
            checked.add(key)
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch has no available CUDA device")


def run_job(job: TrainingJob, *, epochs: int, device: str) -> Path:
    """Call the matching numerical trainer with the fixed comparison settings.

    DIOL uses all three neighbor-neighbor secants per local triple, without
    the latent generating base in its input or pressure loss,
    lambda_DF=1, and no drag loss. Output-only FNO uses 3072*scale pressure
    labels and no JVP loss. All arms select the lowest validation total loss
    over 500 epochs by default. The restart plans guard against data/config
    drift when an interrupted run resumes.
    """

    from script.NACA import train_utility as trainer

    trainer.preflight_algorithm_output(job.output_dir, job.arm, job.linearization_point)
    if epochs == 500 and (job.checkpoint.parent / "metrics.json").is_file():
        # A completed run records its producing code. Authenticate it without
        # changing its weights or comparing source hashes to a later reader.
        from script.NACA.evaluate_ensembles import authenticate_checkpoint
        files = _input_files(job)
        authenticate_checkpoint(job.checkpoint, arm=job.arm, seed=job.seed,
            expected_data_hashes={name: trainer._sha256(files[name]) for name in ("train", "validation", "test")},
            linearization_point=CHORD_POINT)
        return job.checkpoint
    namespace = dict(
        config=_input_files(job)["config"],
        output_dir=job.output_dir,
        epochs=epochs,
        seed=job.seed,
        device=device,
        linearization_point=job.linearization_point,
    )
    if job.arm in ("diol", "diol_dt"):
        arguments = argparse.Namespace(
            **namespace,
            dataset_dir=job.dataset_dir,
            edge_mode="all_three",
            model_kind="fno",
            lambda_df=1.0,
            lambda_drag=0.0,
            restartable_fno=True,
            methods=[job.arm],
        )
        # A per-run advisory file lock guards last.pt and best.pt on Windows
        # and POSIX systems if two training commands target the same model.
        with trainer._fno_training_lock(job.output_dir):
            trainer.train_diol_fno(arguments)
    else:
        files = _input_files(job)
        arguments = argparse.Namespace(
            **namespace,
            train_npz=files["train"],
            validation_npz=files["validation"],
            test_npz=files["test"],
            expected_train_points=3072 * job.scale,
        )
        with trainer._fno_training_lock(job.output_dir):
            trainer.train_output_fno(arguments)
    if not job.checkpoint.is_file():
        raise RuntimeError(f"Trainer completed without best checkpoint: {job.checkpoint}")
    return job.checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, choices=SCALES,
                        help="One data scale: 1, 2, 4, or 8")
    parser.add_argument("--arm", choices=ARMS,
                        help="diol and diol_dt use the same transported midpoint with a geometry chord or DT tangent, respectively. output trains FNO")
    parser.add_argument("--seed", type=int, choices=SEEDS,
                        help="One of the five fixed ensemble initialization seeds")
    parser.add_argument("--all", action="store_true",
                        help="Fill in omitted selectors with all four scales, three arms, and five seeds")
    parser.add_argument("--epochs", type=int, default=500,
                        help="500 for the full comparison; shorter runs are for local smoke checks")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                        help="Shared subset index directory (default: the published case/subsets)")
    parser.add_argument("--linearization-point", choices=LINEARIZATION_POINTS,
                        help="Optional consistency check: gaussian_reference for diol_dt, transported_chord for diol")
    parser.add_argument("--output-root", type=Path,
                        help="Override the selected arms' default directories")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print resolved input/output paths without loading data")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    try:
        jobs = plan_jobs(args)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps([
            {
                "scale": job.scale,
                "arm": job.arm,
                "seed": job.seed,
                "dataset_dir": str(job.dataset_dir),
                "checkpoint": str(job.checkpoint),
                "linearization_point": job.linearization_point,
                "algorithm_version": ALGORITHM_VERSIONS.get(job.linearization_point, "output_only"),
            }
            for job in jobs
        ], indent=2))
        return
    _preflight(jobs, args.device)
    for number, job in enumerate(jobs, 1):
        print(f"[{number}/{len(jobs)}] x{job.scale} {job.arm} seed {job.seed}", flush=True)
        checkpoint = run_job(job, epochs=args.epochs, device=args.device)
        print(f"best checkpoint: {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
