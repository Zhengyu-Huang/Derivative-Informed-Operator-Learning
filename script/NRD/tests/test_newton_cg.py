"""Convergence, globalization and endpoint safety for inexact Newton-CG."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.NRD.optimize_risk import NEWTON_CG_DEFAULTS, minimize_newton_cg


class Quadratic:
    def __init__(self, matrix, center):
        self.matrix = np.asarray(matrix, dtype=float)
        self.center = np.asarray(center, dtype=float)
        self.evaluations = 0
        self.products = 0
        self.linearizations = []

    def value_and_grad(self, x):
        self.evaluations += 1
        displacement = x - self.center
        gradient = self.matrix @ displacement
        return 0.5 * float(displacement @ gradient), gradient

    def linearize_hessian(self, x, *, gauss_newton=False):
        self.linearizations.append((x.copy(), gauss_newton))

        def product(direction):
            self.products += 1
            return self.matrix @ direction

        return product


def test_rotated_ill_conditioned_quadratic_converges_with_consistent_counts_and_callbacks():
    rng = np.random.default_rng(7)
    rotation, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    matrix = (rotation * np.geomspace(1, 200, 8)) @ rotation.T
    center = rng.normal(size=8)
    objective = Quadratic(matrix, center)
    initial = rng.normal(size=8)
    original = initial.copy()
    callbacks = []
    result = minimize_newton_cg(objective, initial, maxiter=40, gtol=1e-9,
                                callback=lambda x: callbacks.append(x.copy()), **NEWTON_CG_DEFAULTS)
    assert result.success and result.status == 0
    assert np.linalg.norm(result.jac, np.inf) <= 1e-9
    np.testing.assert_allclose(result.x, center, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(initial, original)
    assert result.fun < 1e-16
    assert result.nfev == result.njev == objective.evaluations
    assert result.nhev == result.cg_iterations == objective.products
    assert result.hessian_linearizations == len(objective.linearizations)
    assert result.nit == result.accepted_steps == len(callbacks) == len(result.history) - 1
    assert np.all(np.diff([entry["objective"] for entry in result.history]) <= 0)
    assert all(entry["gradient_inf"] > 1e-9 for entry in result.history[:-1])
    np.testing.assert_array_equal(callbacks[-1], result.x)
    for index, (_, mode) in enumerate(objective.linearizations):
        assert mode == (index < NEWTON_CG_DEFAULTS["gauss_newton_iterations"])
    for detail in result.iteration_diagnostics:
        assert detail["accepted"]
        assert detail["directional_derivative"] < 0
        assert 1e-8 <= detail["cg_tolerance"] <= 0.5


def test_stationary_initial_point_requires_no_hessian_or_callback():
    objective = Quadratic(np.eye(2), [2., 3.])
    result = minimize_newton_cg(objective, [2., 3.], callback=lambda _x: pytest.fail("No accepted step"))
    assert result.success
    assert result.nit == result.nhev == result.hessian_linearizations == 0
    assert result.nfev == 1
    assert len(result.history) == 1


class DoubleWell:
    def value_and_grad(self, x):
        return 0.25 * float((x[0]**2 - 1)**2), np.array([x[0]**3 - x[0]])

    def linearize_hessian(self, x, *, gauss_newton=False):
        return lambda direction: (3 * x[0]**2 - 1) * direction


def test_negative_curvature_truncates_cg_to_a_descent_step():
    objective = DoubleWell()
    result = minimize_newton_cg(objective, [0.1], gauss_newton_iterations=0, gtol=1e-10)
    assert result.success
    assert result.negative_curvature_events > 0
    assert result.iteration_diagnostics[0]["cg"]["reason"] == "negative_curvature"
    assert result.iteration_diagnostics[0]["directional_derivative"] < 0
    assert result.x[0] == pytest.approx(1.0, abs=1e-10)
    assert result.fun < 1e-20
    assert np.all(np.diff([entry["objective"] for entry in result.history]) <= 0)


def test_finite_but_increasing_newton_trial_is_backtracked():
    result = minimize_newton_cg(DoubleWell(), [0.6], gauss_newton_iterations=0, gtol=1e-9)
    assert result.success
    assert result.rejected_objective_trials > 0
    assert result.failed_trial_evaluations == 0
    assert result.rejected_trials == result.rejected_objective_trials
    assert result.history[1]["step_length"] < 1


@pytest.mark.parametrize("error_type", [RuntimeError, ValueError, FloatingPointError])
def test_failed_trial_pde_backtracks_and_converges(error_type):
    class LogObjective:
        def value_and_grad(self, x):
            if x[0] <= 0:
                raise error_type("Trial PDE unavailable outside positive domain")
            return 0.5 * float(np.log(x[0])**2), np.array([np.log(x[0]) / x[0]])

        def linearize_hessian(self, x, *, gauss_newton=False):
            hessian = (1 if gauss_newton else 1 - np.log(x[0])) / x[0]**2
            return lambda direction: hessian * direction

    result = minimize_newton_cg(LogObjective(), [3.], gtol=1e-10)
    assert result.success
    assert result.failed_trial_evaluations >= 1
    assert result.rejected_trials >= result.failed_trial_evaluations
    assert result.x[0] == pytest.approx(1., abs=1e-10)
    assert result.history[1]["step_length"] == 0.5
    assert error_type.__name__ in result.iteration_diagnostics[0]["last_trial_error"]


def test_line_search_failure_returns_last_accepted_point_not_last_trial():
    class BoundedPDE(Quadratic):
        def value_and_grad(self, x):
            if x[0] > 0.5:
                self.evaluations += 1
                raise RuntimeError("Injected trial PDE failure")
            return super().value_and_grad(x)

    objective = BoundedPDE([[1.]], [1.])
    callbacks = []
    result = minimize_newton_cg(objective, [0.], max_backtracks=3,
                                callback=lambda x: callbacks.append(x.copy()))
    assert not result.success and result.status == 2
    assert result.nit == result.accepted_steps == 1
    np.testing.assert_array_equal(result.x, [0.5])
    np.testing.assert_array_equal(result.jac, [-0.5])
    assert result.fun == 0.125
    assert len(callbacks) == 1
    np.testing.assert_array_equal(callbacks[0], result.x)
    assert result.failed_trial_evaluations == 5
    assert result.nfev == objective.evaluations == 7
    assert result.iteration_diagnostics[-1]["trial_evaluations"] == 4
    assert result.iteration_diagnostics[-1]["accepted"] is False
    assert len(result.history) == 2


def test_nonfinite_trial_outputs_are_rejected_without_accepting_nan():
    class NonfiniteTrial(Quadratic):
        def value_and_grad(self, x):
            if x[0] > 0:
                return np.nan, np.array([np.nan])
            return super().value_and_grad(x)

    result = minimize_newton_cg(NonfiniteTrial([[1.]], [1.]), [0.], max_backtracks=2)
    assert result.status == 2 and not result.success
    assert result.failed_trial_evaluations == 3
    assert result.nit == 0
    np.testing.assert_array_equal(result.x, [0.])
    assert np.isfinite(result.fun) and np.isfinite(result.jac).all()


def test_failed_hessian_product_uses_steepest_descent_fallback():
    class BrokenFirstHessian(Quadratic):
        def linearize_hessian(self, x, *, gauss_newton=False):
            normal = super().linearize_hessian(x, gauss_newton=gauss_newton)
            if len(self.linearizations) == 1:
                def broken(_direction):
                    raise RuntimeError("Injected tangent solve failure")
                return broken
            return normal

    result = minimize_newton_cg(BrokenFirstHessian(np.diag([2., 3.]), [1., 1.]),
                                [0., 0.], gtol=1e-9)
    assert result.success
    assert result.hessian_failures == result.descent_fallbacks == 1
    assert result.iteration_diagnostics[0]["cg"]["reason"] == "hessian_product_failed"
    np.testing.assert_allclose(result.x, [1., 1.], atol=1e-9)


def test_iteration_limit_never_reports_small_function_change_as_success():
    objective = Quadratic(np.diag([1., 5., 20.]), [1., 1., 1.])
    result = minimize_newton_cg(objective, [0., 0., 0.], maxiter=1, max_cg_iterations=1, gtol=1e-12)
    assert not result.success and result.status == 1
    assert result.nit == 1
    assert np.linalg.norm(result.jac, np.inf) > 1e-12


def test_callback_can_stop_after_an_accepted_step_and_cannot_mutate_the_iterate():
    objective = Quadratic(np.diag([1., 5., 20.]), [1., 1., 1.])
    accepted = []

    def stop(x):
        accepted.append(x.copy())
        x[:] = np.nan
        raise StopIteration

    result = minimize_newton_cg(objective, [0., 0., 0.], callback=stop, max_cg_iterations=1)
    assert result.status == 4 and not result.success
    assert result.nit == 1
    np.testing.assert_array_equal(result.x, accepted[0])
    assert np.isfinite(result.x).all()


@pytest.mark.parametrize("settings", [
    {"maxiter": 0}, {"maxiter": True}, {"maxiter": 1.5},
    {"gtol": 0}, {"gtol": np.inf}, {"gtol": np.nan},
    {"gauss_newton_iterations": -1}, {"gauss_newton_iterations": 1.5},
    {"max_cg_iterations": 0}, {"cg_tolerance_min": 0},
    {"cg_tolerance_max": 1}, {"cg_tolerance_min": 0.6, "cg_tolerance_max": 0.5},
    {"armijo": 0}, {"armijo": 1}, {"backtracking": 0}, {"backtracking": 1},
    {"max_backtracks": -1}, {"max_backtracks": True},
    {"min_step": 0}, {"min_step": 1}, {"callback": 5},
])
def test_invalid_settings_rejected_before_any_objective_evaluation(settings):
    objective = Quadratic(np.eye(2), np.zeros(2))
    with pytest.raises(ValueError):
        minimize_newton_cg(objective, [1., 1.], **settings)
    assert objective.evaluations == 0


@pytest.mark.parametrize("initial", [[], [[1., 2.]], [np.inf], [np.nan], 1.0])
def test_invalid_initial_points_rejected(initial):
    objective = Quadratic(np.eye(2), np.zeros(2))
    with pytest.raises(ValueError):
        minimize_newton_cg(objective, initial)
    assert objective.evaluations == 0


def test_tiny_real_nrd_map_converges_with_exact_pde_hessian():
    from script.NRD.data_utility import GaussianFEMPrior, load_config, observation_matrix
    from script.NRD.fem_solver import NRDFEMSolver
    from script.NRD.optimize_risk import MAPObjective

    config = load_config()
    config["pde"]["cells_per_axis"] = 4
    config["inverse"]["parameter_dimension"] = 25
    solver = NRDFEMSolver(4, forcing=20., relative_tolerance=1e-12, absolute_tolerance=1e-13)
    prior = GaussianFEMPrior(solver, config)
    H = observation_matrix(solver.nodes, np.array([[.2, .3], [.4, .7], [.8, .4]]))
    truth = np.random.default_rng(13).normal(scale=.2, size=25)
    truth_state, _ = solver.solve(prior.decode(truth))
    objective = MAPObjective(solver, prior, H, H @ truth_state.ravel(), .05)
    initial = np.zeros(25)
    initial_value = objective.value_and_grad(initial)[0]
    result = minimize_newton_cg(objective, initial, maxiter=40, gtol=1e-7, gauss_newton_iterations=2)
    assert result.success, result.message
    value, gradient = objective.value_and_grad(result.x)
    assert value < initial_value
    assert np.linalg.norm(gradient, np.inf) <= 1e-7
    assert result.fun == pytest.approx(value, rel=1e-12)
    np.testing.assert_allclose(result.jac, gradient, rtol=1e-12, atol=1e-12)
    assert any(not entry["gauss_newton"] for entry in result.iteration_diagnostics)
    assert result.nhev == objective.hessian_products
