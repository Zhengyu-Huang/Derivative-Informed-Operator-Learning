"""Exact reduced Hessian checks for the nonlinear discrete FEM objective."""
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
from script.NRD.data_utility import GaussianFEMPrior, load_config, observation_matrix
from script.NRD.fem_solver import NRDFEMSolver
from script.NRD.optimize_risk import MAPObjective


def problem(cells=5, zero_residual=False):
    # A large source makes u^3 and its second derivative significant, so an
    # implementation that drops reaction curvature cannot pass the FD test.
    solver = NRDFEMSolver(cells, forcing=50., relative_tolerance=1e-12,
                          absolute_tolerance=1e-13)
    prior = GaussianFEMPrior(solver, load_config())
    x, y = np.meshgrid(solver.nodes, solver.nodes, indexing="ij")
    field = -.8+.35*np.sin(np.pi*x)*np.sin(np.pi*y)
    xi = prior.encode(field)
    coordinates = np.array([[.12, .16], [.24, .73], [.43, .35], [.52, .61],
                            [.68, .28], [.77, .85], [.88, .47]])
    H = observation_matrix(solver.nodes, coordinates)
    if zero_residual:
        state, _ = solver.solve(field)
        data = H @ state.ravel()
    else:
        data = np.array([.5, .8, 1.1, .4, .9, 1.0, .6])
    objective = MAPObjective(solver, prior, H, data, .35)
    return objective, xi


def test_exact_hessian_matches_gradient_finite_difference_with_nonlinear_reaction():
    objective, xi = problem()
    rng = np.random.default_rng(371)
    direction = rng.normal(size=len(xi))
    direction /= np.linalg.norm(direction)
    exact = objective.linearize_hessian(xi)(direction)
    errors = []
    for step in (2e-3, 1e-3):
        plus = objective.value_and_grad(xi+step*direction)[1]
        minus = objective.value_and_grad(xi-step*direction)[1]
        fd = (plus-minus)/(2*step)
        errors.append(np.linalg.norm(fd-exact)/np.linalg.norm(exact))
    assert errors[1] < 2e-7
    assert errors[1] < .35*errors[0]
    gn = objective.linearize_hessian(xi, gauss_newton=True)(direction)
    assert np.linalg.norm(exact-gn) > .01


@pytest.mark.parametrize("gauss_newton", [False, True])
def test_hessian_is_symmetric(gauss_newton):
    objective, xi = problem()
    rng = np.random.default_rng(114)
    v, w = rng.normal(size=(2, len(xi)))
    hessp = objective.linearize_hessian(xi, gauss_newton=gauss_newton)
    np.testing.assert_allclose(v @ hessp(w), w @ hessp(v), rtol=2e-12, atol=2e-11)


def test_gauss_newton_is_identity_plus_whitened_jacobian_gram_and_positive():
    objective, xi = problem(cells=3)
    hessp = objective.linearize_hessian(xi, gauss_newton=True)
    field, state = objective.last_field.copy(), objective.last_state.copy()
    basis = np.eye(len(xi))
    columns = []
    for direction in basis:
        tangent, _ = objective.solver.tangent(field, objective.prior.decode(direction), state)
        columns.append(objective.H @ tangent.ravel()/objective.sigma)
    jacobian = np.column_stack(columns)
    expected = basis+jacobian.T @ jacobian
    actual = np.column_stack([hessp(direction) for direction in basis])
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=3e-12)
    assert np.linalg.eigvalsh(actual).min() >= 1-1e-11


def test_exact_and_gauss_newton_agree_at_zero_residual():
    objective, xi = problem(zero_residual=True)
    direction = np.random.default_rng(817).normal(size=len(xi))
    exact = objective.linearize_hessian(xi)(direction)
    gn = objective.linearize_hessian(xi, gauss_newton=True)(direction)
    np.testing.assert_allclose(exact, gn, rtol=2e-12, atol=2e-11)


@pytest.mark.parametrize("gauss_newton", [False, True])
def test_frozen_hessian_survives_other_evaluations_and_reuses_lu(gauss_newton):
    objective, xi = problem()
    direction = np.random.default_rng(217).normal(size=len(xi))
    objective.value_and_grad(xi)
    forward_before = objective.forward_calls
    setup_before = objective.solver.counters.copy()
    hessp = objective.linearize_hessian(xi, gauss_newton=gauss_newton)
    expected_setup_solves = 0 if gauss_newton else 1
    assert objective.hessian_linearizations == 1
    assert objective.hessian_linear_solves == expected_setup_solves
    assert objective.solver.counters["linear_solves"]-setup_before["linear_solves"] == expected_setup_solves
    assert objective.solver.counters["factorizations"] == setup_before["factorizations"]
    expected = hessp(direction)
    assert objective.forward_calls == forward_before
    # Replaces every mutable solver cache and the objective's last-state cache.
    objective.value_and_grad(xi+.04*direction)
    last_state = objective.last_state.copy()
    before = objective.solver.counters.copy()
    calls = objective.forward_calls
    actual = hessp(direction)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(objective.last_state, last_state)
    assert objective.forward_calls == calls
    assert objective.solver.counters["forward_solves"] == before["forward_solves"]
    assert objective.solver.counters["factorizations"] == before["factorizations"]
    assert objective.solver.counters["linear_solves"]-before["linear_solves"] == 2
    assert objective.solver.counters["tangent_solves"]-before["tangent_solves"] == 1
    assert objective.solver.counters["adjoint_solves"]-before["adjoint_solves"] == 1
    assert objective.hessian_products == 2
    assert objective.hessian_linear_solves == expected_setup_solves+4


def test_invalid_hessian_direction_and_mode_fail_before_linear_solve():
    objective, xi = problem(cells=3)
    with pytest.raises(ValueError, match="boolean"):
        objective.linearize_hessian(xi, gauss_newton="false")
    hessp = objective.linearize_hessian(xi)
    count = objective.hessian_linear_solves
    for value in (np.zeros((len(xi), 1)), np.zeros(len(xi)-1), np.full(len(xi), np.nan)):
        with pytest.raises(ValueError, match="Hessian direction"):
            hessp(value)
    assert objective.hessian_linear_solves == count
    assert objective.hessian_products == 0
