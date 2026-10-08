"""Tiny real-PDE checks for the fixed eight-start MAP workflow.

All generated artifacts stay in pytest temporary directories.  These tests
exercise inverse observations and optimization only, never training data.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.NRD import optimize_risk
from script.NRD.data_utility import (
    GaussianFEMPrior, file_sha256, inclusion_truth, load_config, make_solver,
    observation_matrix, standard_normal,
)


@pytest.fixture
def tiny_config():
    config = load_config()
    config["pde"]["cells_per_axis"] = 4
    config["inverse"]["parameter_dimension"] = 25
    config["inverse"]["maxiter"] = 2
    return config


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def test_inverse_configuration_freezes_nominal_truth_without_mutating_input(tiny_config):
    config = deepcopy(tiny_config)
    config["inverse"]["truth"].update(annulus_value=-3.96, square_value=1.98, background=-1.98)
    config["inverse"]["planned_comparison_starts"] = 1
    before = deepcopy(config)
    configured = optimize_risk.configure_inverse(config)
    assert config == before
    assert configured is not config
    assert configured["inverse"]["truth"]["annulus_value"] == -4.0
    assert configured["inverse"]["truth"]["square_value"] == 2.0
    assert configured["inverse"]["truth"]["background"] == -2.0
    assert configured["inverse"]["planned_comparison_starts"] == 8
    configured["pde"]["cells_per_axis"] = 8
    assert config["pde"]["cells_per_axis"] == 4


def test_initial_points_are_eight_fixed_full_prior_draws_including_zero(tiny_config):
    solver = make_solver(tiny_config)
    prior = GaussianFEMPrior(solver, tiny_config)
    seed = tiny_config["seed"]
    points = optimize_risk.build_initial_points(prior, seed)
    np.testing.assert_array_equal(points["ids"], np.arange(8))
    assert points["xi"].shape == (8, 25)
    assert points["log_diffusivity"].shape == (8, 5, 5)
    np.testing.assert_array_equal(points["xi"][0], np.zeros(25))
    np.testing.assert_array_equal(points["log_diffusivity"][0], np.zeros((5, 5)))
    for index in range(1, 8):
        expected = standard_normal(seed, 42, index, prior.dimension)
        np.testing.assert_array_equal(points["xi"][index], expected)
        np.testing.assert_allclose(prior.encode(points["log_diffusivity"][index]), expected,
                                   rtol=2e-14, atol=2e-14)
    assert np.linalg.matrix_rank(points["xi"][1:]) == 7
    repeated = optimize_risk.build_initial_points(prior, seed)
    for name in points:
        np.testing.assert_array_equal(repeated[name], points[name])


@pytest.fixture
def partial_run(tmp_path, tiny_config):
    data_dir, output_dir = tmp_path / "data", tmp_path / "map"
    report = optimize_risk.run_optimization(
        tiny_config, data_dir, output_dir, max_new_starts=1, progress=False,
    )
    return tiny_config, data_dir, output_dir, report


def assert_endpoint_science(root, record, inputs, prior, H):
    arrays = read_npz(root / record["file"])
    index = record["id"]
    initial = read_npz(root / "initial_points.npz")
    np.testing.assert_array_equal(arrays["initial_xi"], initial["xi"][index])
    np.testing.assert_array_equal(arrays["initial_log_diffusivity"], initial["log_diffusivity"][index])
    np.testing.assert_allclose(arrays["log_diffusivity"], prior.decode(arrays["xi"]), atol=1e-13)
    predicted = H @ arrays["state"].ravel()
    residual = predicted - inputs["observations"]
    np.testing.assert_allclose(arrays["predicted_observations"], predicted, atol=1e-15)
    np.testing.assert_allclose(arrays["observation_residual"], residual, atol=1e-15)
    misfit = 0.5 * float(residual @ residual) / float(inputs["noise_std"])**2
    penalty = 0.5 * float(arrays["xi"] @ arrays["xi"])
    assert record["misfit"] == pytest.approx(misfit, rel=1e-13)
    assert record["prior"] == pytest.approx(penalty, rel=1e-13)
    assert record["objective"] == pytest.approx(misfit + penalty, rel=1e-13)
    assert record["gradient_inf"] == pytest.approx(np.linalg.norm(arrays["gradient_xi"], np.inf))
    assert record["objective"] <= record["initial_objective"]
    for entry in record["history"]:
        assert entry["objective"] == pytest.approx(entry["misfit"] + entry["prior"], rel=1e-13)
    assert record["history"][0]["iteration"] == 0
    assert record["history"][0]["prior"] == pytest.approx(0.5 * float(arrays["initial_xi"] @ arrays["initial_xi"]))
    return arrays


def test_one_start_uses_nominal_truth_and_one_fixed_noisy_observation_set(partial_run):
    config, data_dir, root, report = partial_run
    assert report["status"] == "incomplete"
    assert report["completed_starts"] == report["new_starts"] == 1
    assert report["new_observation_forward_calls"] == 1
    assert report["new_optimization_forward_calls"] > 0
    assert len(report["starts"]) == 1
    observations = read_npz(root / "observations.npz")
    inverse_data = read_npz(data_dir / "inverse.npz")
    for name in observations:
        np.testing.assert_array_equal(observations[name], inverse_data[name])
    assert observations["observations"].shape == (100,)
    sigma = float(observations["noise_std"])
    assert sigma == pytest.approx(0.01 * np.max(np.abs(observations["clean_observations"])))
    np.testing.assert_array_equal(observations["noise"], sigma * standard_normal(config["seed"], 41, 0, 100))
    np.testing.assert_array_equal(observations["observations"], observations["clean_observations"] + observations["noise"])
    solver = make_solver(config)
    np.testing.assert_array_equal(observations["log_diffusivity"], inclusion_truth(solver.nodes, config))
    assert set(np.unique(observations["log_diffusivity"])) == {-4., -2., 2.}
    prior = GaussianFEMPrior(solver, config)
    H = observation_matrix(solver.nodes, observations["observation_coordinates"])
    assert_endpoint_science(root, report["starts"][0], observations, prior, H)
    # This command creates precisely the one inverse archive, without training,
    # validation, center-pool, or test archives.
    assert [path.relative_to(data_dir).as_posix() for path in data_dir.rglob("*.npz")] == ["inverse.npz"]


def test_resume_finishes_same_eight_starts_preserving_commits_and_rerun_solves_nothing(partial_run, monkeypatch):
    config, data_dir, root, partial = partial_run
    immutable = [root / "starts" / "start_00.npz", root / "starts" / "start_00.json",
                 root / "initial_points.npz", root / "initial_points.json",
                 root / "observations.npz", root / "observations.json", root / "protocol.json"]
    before = {path: (file_sha256(path), path.stat().st_mtime_ns) for path in immutable}
    report = optimize_risk.run_optimization(config, data_dir, root, progress=False)
    assert report["status"] == "completed"
    assert report["completed_starts"] == 8
    assert report["new_starts"] == 7
    assert report["new_observation_forward_calls"] == 0
    assert report["failed_starts"] == 0
    assert [record["id"] for record in report["starts"]] == list(range(8))
    for path, snapshot in before.items():
        assert (file_sha256(path), path.stat().st_mtime_ns) == snapshot
    inputs = read_npz(root / "observations.npz")
    solver = make_solver(config)
    prior = GaussianFEMPrior(solver, config)
    H = observation_matrix(solver.nodes, inputs["observation_coordinates"])
    for record in report["starts"]:
        assert_endpoint_science(root, record, inputs, prior, H)
    finite = report["starts"]
    strict = [record for record in finite if record["strictly_converged"]]
    selected = min(strict or finite, key=lambda record: record["objective"])
    assert report["selected_start"] == selected["id"]
    assert report["min_objective_start"] == min(finite, key=lambda record: record["objective"])["id"]
    assert report["converged"] == bool(strict)
    assert report["global_optimum_certified"] is False
    mapped = read_npz(root / "map.npz")
    endpoint = read_npz(root / selected["file"])
    assert mapped["selected_start"] == selected["id"]
    for name in mapped.keys() - {"selected_start"}:
        np.testing.assert_array_equal(mapped[name], endpoint[name])

    def forbidden_solve(*_args, **_kwargs):
        raise AssertionError("A completed rerun must reuse all observations and endpoints")

    monkeypatch.setattr(type(solver), "solve", forbidden_solve)
    repeated = optimize_risk.run_optimization(config, data_dir, root, progress=False)
    assert repeated["new_starts"] == repeated["new_observation_forward_calls"] == 0
    assert repeated["new_optimization_forward_calls"] == 0
    assert repeated["starts"] == report["starts"]
    assert repeated["selected_start"] == report["selected_start"]


@pytest.mark.parametrize("damage", ["config", "settings", "protocol", "initial_points", "observations", "start_archive"])
def test_resume_rejects_changed_protocol_or_corrupt_frozen_files_before_optimization(partial_run, monkeypatch, damage):
    config, data_dir, root, _ = partial_run
    kwargs = {}
    if damage == "config":
        config = deepcopy(config)
        config["seed"] += 1
    elif damage == "settings":
        kwargs["maxiter"] = 3
    elif damage == "protocol":
        envelope = read_json(root / "protocol.json")
        envelope["protocol_hash"] = "invalid"
        (root / "protocol.json").write_text(json.dumps(envelope), encoding="utf-8")
    else:
        target = root / ("starts/start_00.npz" if damage == "start_archive" else damage + ".npz")
        target.write_bytes(b"corrupt committed archive")

    def forbidden_optimization(*_args, **_kwargs):
        raise AssertionError("Damaged inputs must be rejected before starting another optimization")

    monkeypatch.setattr(optimize_risk, "_optimize_start", forbidden_optimization)
    with pytest.raises(ValueError):
        optimize_risk.run_optimization(config, data_dir, root, progress=False, **kwargs)


def test_failure_is_a_terminal_fixed_start_without_replacement(partial_run, monkeypatch):
    config, data_dir, root, _ = partial_run
    original = optimize_risk._optimize_start

    def fail_start_one(objective, initial, index, settings, directory, progress):
        if index == 1:
            raise RuntimeError("Injected solver failure for fixed start one")
        return original(objective, initial, index, settings, directory, progress)

    monkeypatch.setattr(optimize_risk, "_optimize_start", fail_start_one)
    report = optimize_risk.run_optimization(config, data_dir, root, max_new_starts=2, progress=False)
    assert report["completed_starts"] == 3
    assert report["failed_starts"] == 1
    assert [record["id"] for record in report["starts"]] == [0, 1, 2]
    assert report["starts"][1]["status"] == "failed"
    assert "Injected solver failure" in report["starts"][1]["message"]
    assert not (root / "starts/start_01.npz").exists()
    assert report["selected_start"] in {0, 2}
    commit = (root / "starts/start_01.json").read_bytes()
    resumed = optimize_risk.run_optimization(config, data_dir, root, max_new_starts=0, progress=False)
    assert resumed["new_starts"] == 0
    assert (root / "starts/start_01.json").read_bytes() == commit


def test_interruption_before_start_commit_restarts_same_frozen_initial(tmp_path, tiny_config, monkeypatch):
    data_dir, root = tmp_path / "data", tmp_path / "map"
    writer = optimize_risk.atomic_write_json

    def interrupt_before_commit(path, payload):
        if Path(path) == root / "starts/start_00.json":
            raise OSError("Injected interruption before publishing start metadata")
        return writer(path, payload)

    monkeypatch.setattr(optimize_risk, "atomic_write_json", interrupt_before_commit)
    with pytest.raises(OSError, match="Injected interruption"):
        optimize_risk.run_optimization(tiny_config, data_dir, root, max_new_starts=1, progress=False)
    assert (root / "starts/start_00.npz").is_file()
    assert not (root / "starts/start_00.json").exists()
    uncommitted = read_npz(root / "starts/start_00.npz")
    frozen_hashes = {name: file_sha256(root / name)
                     for name in ("initial_points.npz", "observations.npz")}
    monkeypatch.setattr(optimize_risk, "atomic_write_json", writer)
    resumed = optimize_risk.run_optimization(tiny_config, data_dir, root, max_new_starts=1, progress=False)
    assert resumed["completed_starts"] == resumed["new_starts"] == 1
    assert resumed["new_observation_forward_calls"] == 0
    assert resumed["new_optimization_forward_calls"] > 0
    committed = read_npz(root / "starts/start_00.npz")
    for name in uncommitted:
        np.testing.assert_array_equal(committed[name], uncommitted[name])
    for name, digest in frozen_hashes.items():
        assert file_sha256(root / name) == digest


def test_newton_default_reuses_identical_inputs_in_separate_output_directories(tmp_path, tiny_config):
    data_dir = tmp_path / "data"
    old_root = tmp_path / "first_run"
    old = optimize_risk.run_optimization(tiny_config, data_dir, old_root,
                                         max_new_starts=1, progress=False)
    old_hashes = {path: file_sha256(path) for path in old_root.rglob("*") if path.is_file()}
    new = optimize_risk.run_optimization(tiny_config, data_dir, max_new_starts=1, progress=False)
    new_root = data_dir / optimize_risk.OUTPUT_NAME
    assert old["optimization_settings"]["optimizer"] == "inexact_Newton_CG"
    assert new["optimization_settings"]["optimizer"] == "inexact_Newton_CG"
    assert new["new_observation_forward_calls"] == 0
    for name in ("observations.npz", "initial_points.npz"):
        old_data, new_data = read_npz(old_root / name), read_npz(new_root / name)
        for key in old_data:
            np.testing.assert_array_equal(old_data[key], new_data[key])
    for path, digest in old_hashes.items():
        assert file_sha256(path) == digest
    record = new["starts"][0]
    assert record["status"] != "failed"
    assert record["hessian_products"] > 0
    assert record["solver_counters"]["tangent_solves"] == record["hessian_products"]
    assert new["completed_attempt_solver_counters"] == record["solver_counters"]
    assert record["forward_calls"] == record["solver_counters"]["forward_solves"]
