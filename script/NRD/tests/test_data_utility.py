"""Check the FE Gaussian measure and the physical observation operator."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from script.NRD.data_utility import (GaussianFEMPrior, boundary_mass_matrix, inclusion_truth,
    l2_norm_squared, load_config, observation_matrix, ou_triple, sensor_coordinates, standard_normal)
from script.NRD.fem_solver import NRDFEMSolver
from script.NRD.optimize_risk import MAPObjective


def prior(solver):
    return GaussianFEMPrior(solver, {"omega": 10/3, "rho": 1/30,
                                    "boundary": "robin", "robin_denominator": 1.42})


def test_covariance_factor_and_whitening_use_consistent_mass():
    solver = NRDFEMSolver(cells_per_axis=4)
    p = prior(solver)
    np.testing.assert_allclose((p.L @ p.L.T).toarray(), p.mass.toarray(), atol=1e-16)
    transform = np.stack([p.decode(row).ravel() for row in np.eye(p.dimension)], axis=1)
    Ainv = np.linalg.inv(p.A.toarray())
    np.testing.assert_allclose(transform @ transform.T, Ainv @ p.mass.toarray() @ Ainv.T, atol=1e-13)
    xi = standard_normal(1, 2, 3, p.dimension)
    np.testing.assert_allclose(p.encode(p.decode(xi)), xi, atol=1e-13)
    assert p.penalty(p.decode(xi)) == pytest.approx(0.5 * xi @ xi)
    assert np.any(p.decode(xi)[0] != 0)


def test_prior_pullback_is_transpose_of_decode():
    p = prior(NRDFEMSolver(cells_per_axis=4))
    xi = standard_normal(1, 2, 3, p.dimension)
    g = standard_normal(1, 2, 4, p.dimension)
    assert g @ p.decode(xi).ravel() == pytest.approx(xi @ p.pullback(g), rel=1e-13)


def test_boundary_mass_has_correct_perimeter():
    B = boundary_mass_matrix(5)
    assert B.sum() == pytest.approx(4.)
    np.testing.assert_allclose(B.toarray(), B.toarray().T)


def test_observation_is_triangular_p1_not_bilinear():
    nodes = np.linspace(0, 1, 3)
    points = np.array([[0.3, 0.1], [0.1, 0.3], [0.5, 0.5], [1, 1], [0, 0]])
    H = observation_matrix(nodes, points)
    x, y = np.meshgrid(nodes, nodes, indexing="ij")
    np.testing.assert_allclose(H @ (2*x+3*y+1).ravel(), 2*points[:, 0]+3*points[:, 1]+1)
    assert (H @ (x*y).ravel())[0] == pytest.approx(0.05)
    np.testing.assert_allclose(H.sum(axis=1), 1)
    with pytest.raises(ValueError):
        observation_matrix(nodes, [[1.1, 0.5]])


def test_ou_sampling_is_keyed_and_uses_prior_innovations():
    p = prior(NRDFEMSolver(cells_per_axis=3))
    fields, innovations = ou_triple(p, 42, [10, 11, 12], 3, 0.00125)
    np.testing.assert_array_equal(fields[0], p.sample(42, 10, 3))
    np.testing.assert_allclose(fields[1:], np.exp(-0.00125)*fields[0]
                               + np.sqrt(-np.expm1(-0.0025))*innovations)
    again, _ = ou_triple(p, 42, [10, 11, 12], 3, 0.00125)
    np.testing.assert_array_equal(again, fields)
    with pytest.raises(ValueError):
        ou_triple(p, 42, [10, 10, 12], 3, 0.00125)


def test_reject_renamed_darcy_configuration(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"experiment_name": "darcy_kl256_pressure64_map_pilot"}))
    with pytest.raises(ValueError, match="legacy Darcy"):
        load_config(path)


def test_v2_problem_scale_three_level_truth_and_full_square_observations():
    config = load_config()
    assert config["pde"]["cells_per_axis"] == 64
    assert config["inverse"]["parameter_dimension"] == 4225
    truth = config["inverse"]["truth"]
    assert truth["kind"] == "low_annulus_high_square"
    assert truth["background"] == -2.0
    assert truth["annulus_value"] == -4.0
    assert truth["square_value"] == 2.0
    field = inclusion_truth(np.linspace(0., 1., 65), config)
    values, counts = np.unique(field, return_counts=True)
    np.testing.assert_array_equal(values, [-4., -2., 2.])
    np.testing.assert_array_equal(counts, [364, 3692, 169])
    assert field[16, 16] == -4.0  # Low annulus at (0.25, 0.25).
    assert field[48, 16] == 2.0   # High square at (0.75, 0.25).
    assert field[64, 64] == -2.0  # Background outside both regions.
    points = sensor_coordinates(config)
    assert points.shape == (100, 2)
    np.testing.assert_allclose(np.unique(points[:, 0]), np.linspace(0.1, 0.9, 10))
    np.testing.assert_allclose(np.unique(points[:, 1]), np.linspace(0.1, 0.9, 10))
    assert config["model_plan"]["output_metric"] == "L2_with_P1_mass"
    assert config["training_plan"]["common_normalization"] == "L2_energy_of_shared_N_training_centers_at_each_scale"


def test_output_l2_metric_integrates_values_without_the_gradient_energy():
    solver = NRDFEMSolver(cells_per_axis=4)
    state = solver.coordinates[:, 0].reshape(len(solver.nodes), len(solver.nodes))
    assert l2_norm_squared(state, solver) == pytest.approx(1/3, abs=1e-14)
    assert state.ravel() @ solver.stiffness_matrix @ state.ravel() == pytest.approx(1.)


@pytest.mark.parametrize("field,value", [("discretization", "quadrilateral_Q1"),
                                        ("state_boundary", "neumann")])
def test_reject_configuration_that_misdescribes_solver(tmp_path, field, value):
    config = load_config()
    config["pde"][field] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=field):
        load_config(path)


def test_full_map_gradient_matches_objective_difference():
    solver = NRDFEMSolver(cells_per_axis=8, forcing=lambda x, y: np.full_like(x, 10.))
    p = prior(solver)
    H = observation_matrix(solver.nodes, [[0.2, 0.2], [0.45, 0.65], [0.75, 0.85]])
    target, _ = solver.solve(np.zeros(p.shape))
    objective = MAPObjective(solver, p, H, H @ target.ravel() + 0.001, 0.01)
    xi = 0.1*standard_normal(2, 1, 0, p.dimension)
    direction = standard_normal(2, 1, 1, p.dimension)
    direction /= np.linalg.norm(direction)
    _, gradient = objective.value_and_grad(xi)
    epsilon = 1e-5
    difference = (objective.value_and_grad(xi+epsilon*direction)[0]
                  - objective.value_and_grad(xi-epsilon*direction)[0])/(2*epsilon)
    assert gradient @ direction == pytest.approx(difference, rel=2e-5, abs=1e-7)
