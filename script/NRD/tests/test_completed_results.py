"""Read-only verification of historical completed Newton-CG artifacts."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.NRD.optimize_risk import read_completed_result, same_problem_config
from script.NRD.data_utility import (
    GaussianFEMPrior, atomic_write_json, atomic_write_npz, canonical_hash,
    file_sha256, load_config, load_npz, make_solver,
)
from script.NRD.optimize_risk import load_inverse_data
from script.NRD.optimize_risk import build_initial_points, run_optimization


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def original_bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("completed_newton")
    config = load_config()
    config["pde"]["cells_per_axis"] = 4
    config["inverse"]["parameter_dimension"] = 25
    config["inverse"]["maxiter"] = 2
    result = run_optimization(config, root / "data", root / "output", progress=False)
    assert result["status"] == "completed"
    return root


@pytest.fixture
def bundle(tmp_path, original_bundle):
    shutil.copytree(original_bundle / "data", tmp_path / "data")
    shutil.copytree(original_bundle / "output", tmp_path / "output")
    config, data, provenance = load_inverse_data(tmp_path / "data")
    root = tmp_path / "output"
    report = read_json(root / "report.json")
    solver = make_solver(config)
    initials = build_initial_points(GaussianFEMPrior(solver, config), config["seed"])
    return dict(root=root, config=config, settings=report["optimization_settings"], data=data,
                initial_points=initials, solver=solver, provenance=provenance)


def snapshot(root):
    return {path.relative_to(root).as_posix(): (file_sha256(path), path.stat().st_mtime_ns)
            for path in root.rglob("*") if path.is_file()}


def replace_frozen_code_hash(root):
    """Create an internally consistent historical producer-hash fixture."""
    envelope = read_json(root / "protocol.json")
    envelope["protocol"]["code_sha256"]["optimize_risk.py"] = "0" * 64
    digest = canonical_hash(envelope["protocol"])
    envelope["protocol_hash"] = digest
    atomic_write_json(root / "protocol.json", envelope)
    report = read_json(root / "report.json")
    report["protocol_hash"] = digest
    for name in ("observations", "initial_points"):
        commit = read_json(root / f"{name}.json")
        commit["protocol_hash"] = digest
        atomic_write_json(root / f"{name}.json", commit)
        report["inputs"][name] = commit
    for record in report["starts"]:
        record["protocol_hash"] = digest
        atomic_write_json(root / "starts" / f"start_{record['id']:02d}.json", record)
    atomic_write_json(root / "report.json", report)


def test_config_compatibility_ignores_only_two_inverse_labels():
    a = load_config()
    b = deepcopy(a)
    b["inverse"]["optimizer"] = "historic label"
    b["inverse"]["optimizer_provenance"] = "historic implementation note"
    before_a, before_b = deepcopy(a), deepcopy(b)
    assert same_problem_config(a, b)
    assert a == before_a and b == before_b
    b["training_plan"]["optimizer"] = "SGD"
    assert not same_problem_config(a, b)
    b = deepcopy(a)
    b["prior"]["omega"] += 0.1
    assert not same_problem_config(a, b)


def test_completed_historical_code_and_label_changes_are_read_without_writes_or_pde(bundle, monkeypatch):
    root = bundle["root"]
    replace_frozen_code_hash(root)
    bundle["config"]["inverse"].update(optimizer="new cleaned label", optimizer_provenance="new note")
    before = snapshot(root)
    original_report = read_json(root / "report.json")

    def no_pde(*_args, **_kwargs):
        raise AssertionError("A historical completed result must not solve any PDE")

    monkeypatch.setattr(bundle["solver"], "solve", no_pde)
    monkeypatch.setattr(bundle["solver"], "adjoint", no_pde)
    monkeypatch.setattr(bundle["solver"], "tangent", no_pde)
    report = read_completed_result(**bundle)
    assert snapshot(root) == before
    assert report["reused_completed_result"] is True
    assert report["new_starts"] == report["new_optimization_forward_calls"] == report["new_observation_forward_calls"] == 0
    for key, value in original_report.items():
        if key not in {"new_starts", "new_optimization_forward_calls", "new_observation_forward_calls"}:
            assert report[key] == value
    report["starts"][0]["message"] = "mutated return value"
    assert read_json(root / "report.json") == original_report


def test_absent_or_partial_report_defers_to_strict_runner_without_writes(bundle):
    path = bundle["root"] / "report.json"
    report = read_json(path)
    report.update(status="incomplete", completed_starts=1, starts=report["starts"][:1])
    atomic_write_json(path, report)
    before = snapshot(bundle["root"])
    assert read_completed_result(**bundle) is None
    assert snapshot(bundle["root"]) == before
    path.unlink()
    assert read_completed_result(**bundle) is None


@pytest.mark.parametrize("change", ["seed", "noise", "prior", "settings", "solver", "provenance"])
def test_completed_result_rejects_different_mathematics_or_inputs(bundle, change):
    if change == "seed":
        bundle["config"]["seed"] += 1
    elif change == "noise":
        bundle["config"]["observation"]["noise_fraction"] *= 2
    elif change == "prior":
        bundle["config"]["prior"]["omega"] += 0.1
    elif change == "settings":
        bundle["settings"]["gtol"] *= 10
    elif change == "solver":
        bundle["solver"].relative_tolerance *= 10
    else:
        bundle["provenance"]["inverse_data_sha256"] = "bad"
    with pytest.raises(ValueError):
        read_completed_result(**bundle)


@pytest.mark.parametrize("damage", ["protocol", "input_commit", "initial_points", "observations",
                                    "endpoint", "map", "missing_start", "selected", "record_cost"])
def test_completed_result_rejects_corrupt_archives_or_metadata(bundle, damage):
    root = bundle["root"]
    if damage in {"initial_points", "observations", "map", "endpoint"}:
        relative = "starts/start_00.npz" if damage == "endpoint" else f"{damage}.npz"
        (root / relative).write_bytes(b"corrupt committed NPZ")
    elif damage == "missing_start":
        (root / "starts/start_03.json").unlink()
    elif damage == "protocol":
        envelope = read_json(root / "protocol.json")
        envelope["protocol_hash"] = "bad"
        atomic_write_json(root / "protocol.json", envelope)
    elif damage == "input_commit":
        commit = read_json(root / "initial_points.json")
        commit["protocol_hash"] = "bad"
        atomic_write_json(root / "initial_points.json", commit)
    else:
        report = read_json(root / "report.json")
        if damage == "selected":
            report["selected_start"] = (report["selected_start"] + 1) % 8
        else:
            # Keep report and start metadata mutually consistent, so this tests
            # recomputation from the archive rather than only JSON comparison.
            report["starts"][0]["objective"] += 1.0
            atomic_write_json(root / "starts/start_00.json", report["starts"][0])
        atomic_write_json(root / "report.json", report)
    with pytest.raises(ValueError):
        read_completed_result(**bundle)


def test_hash_valid_endpoint_cannot_change_its_frozen_initial(bundle):
    root = bundle["root"]
    path = root / "starts/start_00.npz"
    arrays = load_npz(path)
    arrays["initial_xi"][0] += 1
    atomic_write_npz(path, **arrays)
    report = read_json(root / "report.json")
    record = report["starts"][0]
    record["sha256"] = file_sha256(path)
    atomic_write_json(path.with_suffix(".json"), record)
    atomic_write_json(root / "report.json", report)
    with pytest.raises(ValueError, match="fixed initial"):
        read_completed_result(**bundle)
