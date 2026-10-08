"""Numerical validation of the triangular nonlinear NRD finite element model."""
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.NRD.fem_solver import (
    NRDFEMSolver, TRIANGLE_BARYCENTRIC, TRIANGLE_WEIGHTS, four_gaussian_forcing,
)


def exact_state(x, y):
    return np.sin(np.pi*x)*np.sin(np.pi*y)


def manufactured_forcing(x, y):
    u = exact_state(x, y)
    coefficient = np.exp(0.4*x-0.2*y)
    return coefficient*(2*np.pi**2*u - 0.4*np.pi*np.cos(np.pi*x)*np.sin(np.pi*y)
                        + 0.2*np.pi*np.sin(np.pi*x)*np.cos(np.pi*y)) + u**3


def integrated_error(solver, state):
    points = solver.quadrature_coordinates
    interpolated = np.einsum("qi,ti->tq", TRIANGLE_BARYCENTRIC, state.ravel()[solver.triangles])
    return np.sqrt(np.sum(solver.areas[:, None]*TRIANGLE_WEIGHTS*
                          (interpolated-exact_state(points[..., 0], points[..., 1]))**2))


def test_manufactured_nonlinear_variable_coefficient_second_order_convergence():
    errors = []
    for cells in (8, 16, 32):
        solver = NRDFEMSolver(cells, manufactured_forcing)
        x, y = np.meshgrid(solver.nodes, solver.nodes, indexing="ij")
        state, quality = solver.solve(0.4*x-0.2*y)
        errors.append(integrated_error(solver, state))
        assert quality["relative_residual"] < 1e-10
        assert quality["iterations"] >= 2
        assert quality["forward_solves"] == 1
        assert np.all(state[[0, -1], :] == 0)
        assert np.all(state[:, [0, -1]] == 0)
    rates = np.log2(np.asarray(errors[:-1])/errors[1:])
    assert np.all((rates > 1.85) & (rates < 2.15)), (errors, rates)


def test_triangle_geometry_and_mass_stiffness_integrate_linear_fields():
    solver = NRDFEMSolver(5)
    assert solver.triangles.shape == (50, 3)
    np.testing.assert_array_equal(solver.triangles[:2], [[0, 6, 7], [0, 7, 1]])
    np.testing.assert_array_equal(solver.coordinates[7], [0.2, 0.2])
    assert np.all(solver.areas > 0)
    one = np.ones(solver.ndof)
    x, y = solver.coordinates.T
    assert one @ solver.mass_matrix @ one == pytest.approx(1.0)
    assert x @ solver.mass_matrix @ y == pytest.approx(0.25)
    assert x @ solver.mass_matrix @ x == pytest.approx(1/3)
    assert x @ solver.stiffness_matrix @ x == pytest.approx(1.0)
    assert x @ solver.stiffness_matrix @ y == pytest.approx(0.0, abs=1e-14)
    np.testing.assert_allclose(solver.stiffness_matrix @ one, 0, atol=1e-14)


def test_default_mesh_and_figure_reconstructed_forcing_are_explicit():
    solver = NRDFEMSolver()
    assert solver.cells_per_axis == 64
    assert solver.n == 65
    assert solver.ndof == 4225
    assert solver.triangles.shape == (2*64**2, 3)
    source = solver.metadata()["forcing"]
    assert "reconstruction_not_published_exact" in source["kind"]
    centers = np.asarray([[0.2, 0.1], [0.9, 0.3], [0.1, 0.5], [0.7, 0.8]])
    assert source["centers"] == centers.tolist()
    x, y = np.array([0.21, 0.3]), np.array([0.1, 0.6])
    exact = np.sum(np.exp(-((x[:, None]-centers[:, 0])**2+
                            (y[:, None]-centers[:, 1])**2)/0.02), axis=1)/(0.02*np.pi)
    np.testing.assert_allclose(four_gaussian_forcing(x, y), exact, rtol=1e-15)


def test_degree_five_triangle_rule_integrates_reaction_polynomials():
    import math
    for x_power in range(6):
        for y_power in range(6-x_power):
            exact = math.factorial(x_power)*math.factorial(y_power)/math.factorial(x_power+y_power+2)
            integrated = 0.5*np.sum(TRIANGLE_WEIGHTS*TRIANGLE_BARYCENTRIC[:, 1]**x_power*
                                    TRIANGLE_BARYCENTRIC[:, 2]**y_power)
            assert integrated == pytest.approx(exact, rel=2e-14, abs=1e-15)


def test_exact_discrete_tangent_matches_finite_difference_and_reuses_jacobian():
    solver = NRDFEMSolver(12, forcing=30.0, relative_tolerance=1e-12, absolute_tolerance=1e-13)
    rng = np.random.default_rng(72)
    a = 0.15*rng.standard_normal((solver.n, solver.n))
    direction = rng.standard_normal(a.shape)
    state, _ = solver.solve(a)
    tangent, quality = solver.tangent(a, direction, state)
    assert quality["relative_residual"] < 1e-11
    assert quality["forward_solves"] == 0
    assert quality["factorizations"] == 1
    factorization = solver._factorization
    second, second_quality = solver.tangent(a.ravel(), (-2*direction).ravel(), state)
    np.testing.assert_allclose(second, -2*tangent, rtol=2e-13, atol=2e-14)
    assert solver._factorization is factorization
    assert second_quality["factorizations"] == 0
    h = 1e-4
    plus, _ = solver.solve(a+h*direction)
    minus, _ = solver.solve(a-h*direction)
    finite_difference = (plus-minus)/(2*h)
    assert np.linalg.norm(tangent-finite_difference)/np.linalg.norm(tangent) < 2e-8


def test_adjoint_dot_product_and_objective_difference_include_boundary_coefficient():
    solver = NRDFEMSolver(10, forcing=20.0, relative_tolerance=1e-12, absolute_tolerance=1e-13)
    rng = np.random.default_rng(33)
    a = rng.normal(scale=0.1, size=(solver.n, solver.n))
    direction = rng.standard_normal(a.shape)
    state, _ = solver.solve(a)
    objective_gradient = rng.standard_normal(a.shape)
    tangent, _ = solver.tangent(a, direction, state)
    gradient = solver.adjoint(a, state, objective_gradient)
    assert np.sum(gradient*direction) == pytest.approx(np.sum(objective_gradient*tangent), rel=3e-12, abs=1e-13)
    assert np.linalg.norm(gradient.ravel()[solver.boundary]) > 0
    boundary_direction = np.zeros_like(a)
    boundary_direction.ravel()[solver.boundary] = direction.ravel()[solver.boundary]
    h = 1e-4
    plus, _ = solver.solve(a+h*boundary_direction)
    minus, _ = solver.solve(a-h*boundary_direction)
    finite_difference = np.sum(objective_gradient*(plus-minus))/(2*h)
    assert np.sum(gradient*boundary_direction) == pytest.approx(finite_difference, rel=2e-7, abs=1e-9)


def test_zero_source_and_implicit_forward_tangent():
    solver = NRDFEMSolver(6, forcing=0.0)
    a = np.zeros((7, 7))
    state, quality = solver.solve(a)
    np.testing.assert_array_equal(state, 0)
    assert quality["iterations"] == 0
    tangent, quality = solver.tangent(a, np.ones_like(a))
    np.testing.assert_array_equal(tangent, 0)
    assert quality["forward_solves"] == 1
    assert quality["tangent_solves"] == 1


def test_newton_damping_handles_strong_reaction():
    solver = NRDFEMSolver(8, forcing=1e5)
    state, quality = solver.solve(np.full((9, 9), -2.0))
    assert np.isfinite(state).all()
    assert quality["backtracking_steps"] > 0
    assert quality["relative_residual"] < 1e-10


def test_nonconvergence_and_invalid_values_raise_instead_of_returning_labels():
    solver = NRDFEMSolver(8, forcing=100.0, max_iterations=1)
    with pytest.raises(RuntimeError, match="did not converge"):
        solver.solve(np.zeros((9, 9)))
    with pytest.raises(ValueError, match="nonfinite exponential"):
        solver.solve(np.full((9, 9), 1000.0))
    with pytest.raises(ValueError, match="underflowed"):
        solver.solve(np.full((9, 9), -1000.0))
    with pytest.raises(ValueError, match="finite nodal field"):
        solver.solve(np.full((9, 9), np.nan))
    with pytest.raises(ValueError, match="forcing must be finite"):
        solver.solve(np.zeros((9, 9)), forcing=np.nan)
    with pytest.raises(ValueError, match="Dirichlet boundary"):
        solver.tangent(np.zeros((9, 9)), np.ones((9, 9)), np.ones((9, 9)))


@pytest.mark.parametrize("kwargs", [{"cells_per_axis": 1}, {"cells_per_axis": 2.5},
                                    {"max_iterations": 0}, {"relative_tolerance": np.nan},
                                    {"absolute_tolerance": 0}])
def test_invalid_solver_configuration(kwargs):
    with pytest.raises(ValueError):
        NRDFEMSolver(**kwargs)
