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
    result = load_config()
    result["pde"]["cells_per_axis"] = 3
    result["inverse"]["parameter_dimension"] = 16
    return result


def test_default_dry_run_creates_nothing(tmp_path, capsys):
    out = tmp_path / "absent"
    result = generation.main(["--output-dir", str(out), "--dry-run"])
    assert result["mode"] == "plan"
    assert result["splits"]["train"]["member_order"] == ["OU_neighbor_1", "OU_neighbor_2", "OU_neighbor_3"]
    assert not out.exists()
    capsys.readouterr()


def test_inverse_observations_are_deterministic_and_reused(config, tmp_path):
    root = tmp_path / "inverse"
    result = generation.generate_inverse_observations(config, root)
    assert result["status"] == "complete" and result["new_forward_solves"] == 1
    saved = load_npz(root / "inverse.npz")
    again = generation.generate_inverse_observations(config, root)
    assert again["new_forward_solves"] == again["new_shards"] == 0
    np.testing.assert_array_equal(saved["observations"], saved["clean_observations"] + saved["noise"])
    assert saved["noise_std"] == pytest.approx(.01*np.max(np.abs(saved["clean_observations"])))
    other = tmp_path / "other"
    generation.generate_inverse_observations(config, other)
    for name, value in load_npz(other / "inverse.npz").items():
        np.testing.assert_array_equal(value, saved[name])


def test_inverse_configuration_and_hash_mismatch_are_rejected(config, tmp_path):
    generation.generate_inverse_observations(config, tmp_path)
    changed = copy.deepcopy(config)
    changed["seed"] += 1
    with pytest.raises(ValueError, match="protocol mismatch"):
        generation.generate_inverse_observations(changed, tmp_path)
    protocol = tmp_path / "protocol.json"
    content = json.loads(protocol.read_text())
    content["protocol"]["code_sha256"]["fem_solver.py"] = "different"
    protocol.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="protocol mismatch"):
        generation.generate_inverse_observations(config, tmp_path)


def test_inverse_foreign_directory_and_corrupt_state_are_rejected(config, tmp_path):
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "unowned.npy").write_bytes(b"foreign data")
    with pytest.raises(ValueError, match="foreign data"):
        generation.generate_inverse_observations(config, foreign)
    root = tmp_path / "new"
    generation.generate_inverse_observations(config, root)
    (root / "inverse.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        generation.generate_inverse_observations(config, root)


def test_inverse_failure_retries_the_same_truth(config, tmp_path):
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
        generation.generate_inverse_observations(config, tmp_path, solver_factory=lambda _: solver)
    errors = [json.loads(line) for line in (tmp_path / "errors.jsonl").read_text().splitlines()]
    assert errors[0]["stage"] == "inverse" and errors[0]["sample_id"] == 0
    generation.generate_inverse_observations(config, tmp_path, solver_factory=lambda _: solver)
    np.testing.assert_array_equal(calls[0], calls[1])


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
    assert calls == [(PROJECT_ROOT / "data/NRD/data/m3_t2p5e-3_val512_test512_d1e-3", PROJECT_ROOT / "data/NRD/checks/m3_t2p5e-3_val512_test512_d1e-3/triples_verification.json")]
