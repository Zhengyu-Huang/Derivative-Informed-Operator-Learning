"""Small numerical MAP checks and authenticated inverse-input rejection tests."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.NRD import optimize_risk as inverse
from script.NRD.data_utility import (
    GaussianFEMPrior, atomic_write_json, atomic_write_npz, canonical_hash,
    file_sha256, load_config, observation_matrix, sensor_coordinates,
)
from script.NRD.fem_solver import NRDFEMSolver


@pytest.fixture
def tiny_config():
    config = load_config()
    config["pde"]["cells_per_axis"] = 4
    config["inverse"]["parameter_dimension"] = 25
    return config


def make_bundle(root, config):
    """Analytic fake data used only to exercise archive validation, not the PDE."""
    n = config["pde"]["cells_per_axis"] + 1
    nodes = np.linspace(0., 1., n)
    x, y = np.meshgrid(nodes, nodes, indexing="ij")
    state = x*(1-x)*y*(1-y)
    coordinates = sensor_coordinates(config)
    clean = observation_matrix(nodes, coordinates) @ state.ravel()
    sigma = config["observation"]["noise_fraction"] * np.max(np.abs(clean))
    noise = sigma*np.linspace(-1., 1., len(clean))
    arrays = dict(log_diffusivity=np.zeros((n, n)), state=state,
                  observation_coordinates=coordinates, clean_observations=clean,
                  noise=noise, observations=clean+noise, noise_std=np.asarray(sigma))
    protocol = {"schema_version": 1, "config": config,
                "solver": {"backend": "analytic_fixture_only"}, "code_sha256": {}}
    digest = canonical_hash(protocol)
    atomic_write_json(root / "config.input.json", config)
    atomic_write_json(root / "protocol.json", {"protocol_hash": digest, "protocol": protocol})
    commit = dict(protocol_hash=digest, stage="inverse", start=0, stop=1,
                  file="inverse.npz", forward_solves=1, quality=[{}])
    publish_arrays(root, arrays, commit)
    return arrays, commit


def publish_arrays(root, arrays, commit):
    atomic_write_npz(root / "inverse.npz", **arrays)
    commit["sha256"] = file_sha256(root / "inverse.npz")
    commit["arrays"] = {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                        for name, value in arrays.items()}
    atomic_write_json(root / "inverse.json", commit)


def test_tiny_real_map_gradient_cache_and_optimization_decrease(tiny_config):
    solver = NRDFEMSolver(4, forcing=20.0, relative_tolerance=1e-12, absolute_tolerance=1e-13)
    prior = GaussianFEMPrior(solver, tiny_config)
    H = observation_matrix(solver.nodes, np.array([[0.2, 0.3], [0.4, 0.7], [0.8, 0.4]]))
    rng = np.random.default_rng(12)
    truth = rng.normal(scale=0.3, size=prior.dimension)
    state, _ = solver.solve(prior.decode(truth))
    objective = inverse.MAPObjective(solver, prior, H, H @ state.ravel(), 0.01)
    xi, direction = rng.normal(scale=0.1, size=(2, prior.dimension))
    value, gradient = objective.value_and_grad(xi)
    count = objective.forward_calls
    _, cached_gradient = objective.value_and_grad(xi.copy())
    assert objective.forward_calls == count
    cached_gradient[:] = 0
    np.testing.assert_array_equal(objective.value_and_grad(xi)[1], gradient)
    h = 1e-5
    difference = (objective.value_and_grad(xi+h*direction)[0] -
                  objective.value_and_grad(xi-h*direction)[0])/(2*h)
    assert gradient @ direction == pytest.approx(difference, rel=2e-7, abs=1e-7)
    initial_cost = objective.value_and_grad(np.zeros(prior.dimension))[0]
    selected, report = inverse.solve_map(objective, master_seed=5, starts=1, maxiter=20)
    final_cost, final_gradient = objective.value_and_grad(selected)
    assert final_cost < 0.5*initial_cost
    assert np.isfinite(final_gradient).all()
    assert report["optimization_settings"]["starts"] == 1
    assert report["optimization_settings"]["initialization"] == "zero_then_keyed_standard_normal"
    assert report["global_optimum_certified"] is False
    assert report["starts"][0]["objective"] == pytest.approx(final_cost)
    assert report["total_forward_calls"] == objective.forward_calls


@pytest.mark.parametrize("sigma", [0.0, -0.1, np.nan, np.inf, 1e-200, 1e200])
def test_map_rejects_invalid_or_unrepresentable_noise_variance(sigma):
    with pytest.raises(ValueError, match="noise_std|variance"):
        inverse.MAPObjective(None, SimpleNamespace(dimension=3), sparse.eye(3), np.zeros(3), sigma)


def test_map_rejects_inconsistent_or_nonfinite_observation_matrix():
    prior = SimpleNamespace(dimension=3)
    with pytest.raises(ValueError, match="Observation matrix"):
        inverse.MAPObjective(None, prior, sparse.eye(4), np.zeros(4), 0.1)
    with pytest.raises(ValueError, match="Observation matrix"):
        inverse.MAPObjective(None, prior, np.full((2, 3), np.nan), np.zeros(2), 0.1)
    with pytest.raises(ValueError, match="observation vector"):
        inverse.MAPObjective(None, prior, sparse.eye(3), [0, np.nan, 0], 0.1)


@pytest.mark.parametrize("kwargs", [dict(starts=0), dict(starts=1.5), dict(maxiter=0),
                                    dict(gtol=0), dict(gtol=np.nan), dict(master_seed=-1)])
def test_map_settings_rejected_before_objective_evaluation(kwargs):
    objective = SimpleNamespace(prior=SimpleNamespace(dimension=3))
    settings = dict(master_seed=2, starts=1, maxiter=5)
    settings.update(kwargs)
    with pytest.raises(ValueError):
        inverse.solve_map(objective, **settings)


def test_forward_failure_aborts_without_selecting_an_alternative():
    class FailingSolver:
        def solve(self, _field):
            raise RuntimeError("Injected Newton failure")

    prior = SimpleNamespace(dimension=3, decode=lambda xi: xi)
    objective = inverse.MAPObjective(FailingSolver(), prior, sparse.eye(3), np.ones(3), 0.1)
    with pytest.raises(RuntimeError, match="Injected Newton failure"):
        inverse.solve_map(objective, master_seed=5, starts=2, maxiter=2)
    assert objective.forward_calls == 1
    assert objective._xi is None


def test_inverse_bundle_authenticates_protocol_and_all_scientific_fields(tmp_path, tiny_config):
    arrays, commit = make_bundle(tmp_path, tiny_config)
    config, loaded, provenance = inverse.load_inverse_data(tmp_path)
    assert config == tiny_config
    assert provenance["generation_protocol_hash"] == commit["protocol_hash"]
    assert provenance["inverse_data_sha256"] == commit["sha256"]
    for name in arrays:
        np.testing.assert_array_equal(loaded[name], arrays[name])


def test_tiny_generated_inverse_passes_reference_cli_with_configured_iteration_limit(tmp_path, tiny_config):
    from script.NRD.generate_data import run_generation

    config = tiny_config
    config["data"].update(center_pool_size=2, centers_with_neighbors=1,
                          validation_triples=1, test_centers=1, shard_size=1,
                          training_forward_labels=4)
    config["inverse"]["maxiter"] = 2
    root, output = tmp_path / "generated", tmp_path / "map"
    generated = run_generation(config, root, stages=["inverse"])
    assert generated["new_forward_solves"] == 1
    inverse._inverse_main(["--data-dir", str(root), "--output-dir", str(output)])
    report = json.loads((output / "report.json").read_text())
    assert report["generation_protocol_hash"] == generated["protocol_hash"]
    assert report["optimization_settings"]["maxiter"] == 2
    assert report["optimization_settings"]["starts"] == 1
    assert report["planned_comparison_starts"] == 8
    assert report["matches_planned_start_count"] is False
    with np.load(output / "map.npz", allow_pickle=False) as result:
        assert result["xi"].shape == (25,)
        assert result["state"].shape == (5, 5)
        assert all(np.isfinite(result[key]).all() for key in result.files)


@pytest.mark.parametrize("damage", ["config", "protocol_hash", "commit_protocol", "file_hash", "schema"])
def test_inverse_cli_rejects_bad_provenance_before_constructing_solver(
    tmp_path, tiny_config, monkeypatch, damage,
):
    root, output = tmp_path / "data", tmp_path / "result"
    arrays, commit = make_bundle(root, tiny_config)
    if damage == "config":
        tiny_config["seed"] += 1
        atomic_write_json(root / "config.input.json", tiny_config)
    elif damage == "protocol_hash":
        envelope = json.loads((root / "protocol.json").read_text())
        envelope["protocol_hash"] = "bad"
        atomic_write_json(root / "protocol.json", envelope)
    elif damage == "commit_protocol":
        commit["protocol_hash"] = "bad"
        atomic_write_json(root / "inverse.json", commit)
    elif damage == "file_hash":
        (root / "inverse.npz").write_bytes(b"corrupt")
    else:
        commit["arrays"]["state"]["shape"] = [1]
        atomic_write_json(root / "inverse.json", commit)

    def forbidden_solver(_config):
        raise AssertionError("Input rejection must happen before solver construction")

    monkeypatch.setattr(inverse, "make_solver", forbidden_solver)
    with pytest.raises(ValueError):
        inverse._inverse_main(["--data-dir", str(root), "--output-dir", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("damage", ["negative_noise", "wrong_noise_scale", "sensor_coordinates",
                                    "boundary", "clean_observations", "noise_sum", "dtype"])
def test_hash_valid_but_physically_inconsistent_inverse_data_is_rejected(tmp_path, tiny_config, damage):
    arrays, commit = make_bundle(tmp_path, tiny_config)
    if damage == "negative_noise":
        arrays["noise_std"] *= -1
    elif damage == "wrong_noise_scale":
        arrays["noise_std"] *= 2
    elif damage == "sensor_coordinates":
        arrays["observation_coordinates"][0, 0] += 0.01
    elif damage == "boundary":
        arrays["state"][0, 0] = 0.1
    elif damage == "clean_observations":
        arrays["clean_observations"][0] += 1e-4
    elif damage == "noise_sum":
        arrays["observations"][0] += 1e-4
    else:
        arrays["state"] = arrays["state"].astype(np.float32)
    publish_arrays(tmp_path, arrays, commit)
    with pytest.raises(ValueError):
        inverse.load_inverse_data(tmp_path)
