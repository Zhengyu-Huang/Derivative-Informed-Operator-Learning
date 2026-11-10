"""Small real-FEM checks of deterministic shards and commit integrity."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
from script.NRD import generate_data as generation
from script.NRD.data_utility import load_config, load_npz, make_solver


@pytest.fixture
def config():
    result = generation.smoke_config(load_config())
    result["pde"]["cells_per_axis"] = 3
    result["inverse"]["parameter_dimension"] = 16
    return result


def test_default_dry_run_creates_nothing(tmp_path, capsys):
    out = tmp_path / "absent"
    result = generation.main(["--output-dir", str(out), "--smoke", "--dry-run"])
    assert result["mode"] == "dry_run"
    assert result["total_forward_solves"] == 19
    assert not out.exists()
    capsys.readouterr()


def test_resume_matches_full_and_training_reuses_center(config, tmp_path):
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    expected = generation.run_generation(config, full)
    partial = generation.run_generation(config, resumed, max_new_shards=1)
    assert partial["status"] == "incomplete"
    assert partial["new_forward_solves"] == 2
    assert partial["next_stage"] == "centers" and partial["next_start"] == 2
    actual = generation.run_generation(config, resumed)
    assert actual["status"] == expected["status"] == "complete"
    assert actual["forward_solves_committed"] == expected["forward_solves_committed"] == 19
    assert actual["new_forward_solves"] == 17
    assert json.loads((resumed / "config.input.json").read_text()) == config
    attempts = [json.loads(line) for line in (resumed / "solver_attempts.jsonl").read_text().splitlines()]
    assert sum(record["event"] == "succeeded" for record in attempts) == 19
    for record in actual["shards"]:
        left, right = load_npz(full/record["file"]), load_npz(resumed/record["file"])
        assert left.keys() == right.keys()
        for key in left:
            np.testing.assert_array_equal(left[key], right[key])
    center = load_npz(full / "centers/00000000-00000002.npz")
    train = load_npz(full / "train/00000000-00000002.npz")
    np.testing.assert_array_equal(train["log_diffusivity"][:, 0], center["log_diffusivity"])
    np.testing.assert_array_equal(train["state"][:, 0], center["state"])
    again = generation.run_generation(config, resumed)
    assert again["new_forward_solves"] == again["new_shards"] == 0
    inverse = load_npz(full / "inverse.npz")
    np.testing.assert_array_equal(inverse["observations"], inverse["clean_observations"]+inverse["noise"])
    assert inverse["noise_std"] == pytest.approx(.01*np.max(np.abs(inverse["clean_observations"])))


def test_configuration_and_code_hash_mismatch_are_rejected(config, tmp_path):
    generation.run_generation(config, tmp_path, max_new_shards=1)
    changed = copy.deepcopy(config)
    changed["seed"] += 1
    with pytest.raises(ValueError, match="protocol mismatch"):
        generation.run_generation(changed, tmp_path)
    protocol = tmp_path / "protocol.json"
    content = json.loads(protocol.read_text())
    content["protocol"]["code_sha256"]["fem_solver.py"] = "different"
    protocol.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="protocol mismatch"):
        generation.run_generation(config, tmp_path)


def test_rejects_legacy_directory_and_corrupt_shard(config, tmp_path):
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "old.npy").write_bytes(b"foreign data")
    with pytest.raises(ValueError, match="legacy or foreign"):
        generation.run_generation(config, legacy)
    assert (legacy / "old.npy").read_bytes() == b"foreign data"
    root = tmp_path / "new"
    generation.run_generation(config, root, max_new_shards=1)
    (root / "centers/00000000-00000002.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        generation.run_generation(config, root)


def test_failure_records_original_sample_and_resume_retries_it(config, tmp_path):
    solver = make_solver(config)
    original = solver.solve
    calls = []
    def fail(field):
        calls.append(field.copy())
        if len(calls) == 1:
            raise RuntimeError("injected failure")
        return original(field)
    solver.solve = fail
    with pytest.raises(RuntimeError, match="injected failure"):
        generation.run_generation(config, tmp_path, solver_factory=lambda _: solver)
    errors = [json.loads(line) for line in (tmp_path / "errors.jsonl").read_text().splitlines()]
    assert errors[0]["stage"] == "centers" and errors[0]["sample_id"] == 0
    generation.run_generation(config, tmp_path, max_new_shards=1, solver_factory=lambda _: solver)
    np.testing.assert_array_equal(calls[0], calls[1])


def test_training_requires_committed_centers(config, tmp_path):
    with pytest.raises(ValueError, match="Generate center shard"):
        generation.run_generation(config, tmp_path, stages=["train"])


@pytest.mark.parametrize("flags", [
    ["--subsets", "--triples"], ["--subsets", "--config", "unused.json"],
    ["--subsets", "--smoke"], ["--subsets", "--stages", "train"],
    ["--subsets", "--workers", "4"], ["--subsets", "--max-new-shards", "1"],
    ["--triples", "--stages", "centers", "train", "validation", "test", "inverse"],
    ["--workers", "4"], ["--scales", "1"], ["--data-dir", "unused"],
    ["--subsets", "--generate", "--dry-run"],
    ["--verify", "--triples"], ["--verify", "--subsets"], ["--verify", "--generate"],
    ["--verify", "--config", "unused.json"], ["--verify", "--scales", "1"],
    ["--verify", "--workers", "1"], ["--verify", "--stages", "train"],
    ["--verify", "--smoke"], ["--verify", "--max-new-shards", "1"],
    ["--verify", "--output-dir", "unused"], ["--output", "unused.json"],
    ["--subsets", "--output", "unused.json"], ["--triples", "--output", "unused.json"],
])
def test_cli_rejects_unused_or_conflicting_options(flags):
    with pytest.raises(SystemExit) as error:
        generation.main(flags)
    assert error.value.code == 2


@pytest.mark.parametrize("write", [False, True])
def test_subset_cli_dispatches_only_saved_data_without_solver(tmp_path, monkeypatch, write):
    from script.NRD import data_utility
    from script.NRD.fem_solver import NRDFEMSolver
    calls = []

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Subset preparation must never solve a PDE")

    def operation(data_dir, output_dir=None, *, scales):
        calls.append((Path(data_dir), output_dir, tuple(scales)))
        return {"mode": "generated" if write else "dry_run", "new_forward_solves": 0}

    monkeypatch.setattr(NRDFEMSolver, "solve", forbidden)
    monkeypatch.setattr(data_utility, "plan_subsets", forbidden if write else operation, raising=False)
    monkeypatch.setattr(data_utility, "build_subsets", operation if write else forbidden, raising=False)
    source, target = tmp_path / "data", tmp_path / "subsets"
    flags = ["--subsets", "--data-dir", str(source), "--output-dir", str(target)]
    if write:
        flags.append("--generate")
    result = generation.main(flags)
    assert result["new_forward_solves"] == 0
    assert calls == [(source, target, (0.25, 0.5, 1, 2))]
    assert not source.exists() and not target.exists()


def test_verification_dry_run_never_loads_configuration_or_solver(tmp_path, monkeypatch):
    from script.NRD import data_utility
    def forbidden(*_args, **_kwargs):
        raise AssertionError("A verification plan must not inspect inputs or initialize a solver")
    monkeypatch.setattr(generation, "load_config", forbidden)
    monkeypatch.setattr(data_utility, "make_solver", forbidden)
    monkeypatch.setattr(data_utility, "verify_triples", forbidden)
    source, target = tmp_path / "missing_data", tmp_path / "new_report.json"
    plan = generation.main(["--verify", "--dry-run", "--data-dir", str(source), "--output", str(target)])
    assert plan["operation"] == "verify_triples" and plan["mode"] == "dry_run"
    assert plan["data_dir"] == str(source.resolve()) and plan["output"] == str(target.resolve())
    assert not plan["solver_initialized"] and not plan["inputs_authenticated"]
    assert plan["verification_forward_solves"] == 0 and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("status", ["passed", "verified_with_unknown_attempt_costs"])
def test_verification_cli_runs_without_generate_and_preserves_nonzero_unknown_exit(tmp_path, monkeypatch, status):
    from script.NRD import data_utility
    source, target = tmp_path / "data", tmp_path / "report.json"
    calls = []
    def verify(data_dir, output, *, progress=True):
        calls.append((data_dir, output, progress))
        return {"status": status, "verification_forward_solves": 0}
    monkeypatch.setattr(data_utility, "verify_triples", verify)
    arguments = ["--verify", "--data-dir", str(source), "--output", str(target)]
    if status == "passed":
        assert generation.main(arguments)["status"] == "passed"
    else:
        with pytest.raises(SystemExit) as error:
            generation.main(arguments)
        assert error.value.code == 2
    assert calls == [(source, target, True)] and not source.exists() and not target.exists()


def test_verification_default_report_path_targets_new_cohort_without_writing(monkeypatch):
    from script.NRD import data_utility
    calls = []
    monkeypatch.setattr(data_utility, "verify_triples", lambda data_dir, output: calls.append((data_dir, output)) or {"status": "passed"})
    generation.main(["--verify"])
    assert calls == [(PROJECT_ROOT / "data/NRD/data/m3_t2p5e-3", PROJECT_ROOT / "data/NRD/checks/m3_t2p5e-3/triples_verification.json")]
