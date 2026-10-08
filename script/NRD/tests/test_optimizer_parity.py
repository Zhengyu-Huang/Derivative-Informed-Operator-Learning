"""One Newton-CG budget for PDE, ensemble, and individually optimized members."""
import inspect
from types import SimpleNamespace

import numpy as np

from script.NRD import optimize_risk as opt


# The numerical settings frozen in the completed PDE/ensemble/member runs.
COMMON = {"optimizer": "inexact_Newton_CG", "maxiter": 300, "gtol": 1e-6,
          "strict_gradient_inf_threshold": 1e-5, "gauss_newton_iterations": 5,
          "max_cg_iterations": 100, "cg_tolerance_max": .5, "cg_tolerance_min": 1e-8,
          "armijo": 1e-4, "backtracking": .5, "max_backtracks": 40, "min_step": 1e-14}
CONFIG = {"inverse": {"maxiter": 300}, "seed": 20261004}


def test_standard_settings_remain_identical_to_completed_protocol_dictionaries():
    expected_pde = {**COMMON, "starts": 8, "master_seed": 20261004, "start_stream": 42,
        "initialization": "zero_then_7_fixed_full_Gaussian_prior_draws",
        "selection": "strictly_converged_first_then_lowest_MAP_objective",
        "fallback": "lowest_finite_endpoint_explicitly_marked_unconverged",
        "failure_policy": "record_failed_start_and_continue_without_replacement",
        "hessian": "initial_Gauss_Newton_then_exact_discrete_reduced_Hessian",
        "trial_failure_policy": "reject_trial_and_backtrack_preserving_accepted_iterate"}
    expected_ensemble = {**COMMON, "starts": 8, "ensemble_size": 5,
        "precision": "float64_real_complex128_spectral",
        "objective": "misfit_of_mean_physical_state_plus_whitened_prior",
        "selection": "strictly_converged_first_then_lowest_surrogate_MAP_objective",
        "hessian": "initial_Gauss_Newton_then_exact_autograd_HVP",
        "ensemble_derivative_execution": "serial_members_with_cross_terms"}
    expected_member = {**expected_ensemble, "ensemble_size": 1,
        "objective": "single_member_MAP_misfit_plus_whitened_prior",
        "selection": "strictly_converged_first_then_lowest_single_member_MAP_objective",
        "ensemble_derivative_execution": "single_member"}
    assert opt._settings(CONFIG, None, 1e-6) == expected_pde
    assert opt._surrogate_settings(300, 1e-6) == expected_ensemble
    assert opt._member_settings(300, 1e-6) == expected_member
    for function in (opt.minimize_newton_cg, opt.search, opt.search_members):
        signature = inspect.signature(function)
        assert signature.parameters["maxiter"].default == 300
        assert signature.parameters["gtol"].default == 1e-6


def test_custom_budgets_still_share_the_same_numerical_settings():
    pde = opt._settings(CONFIG, 17, 2e-7)
    ensemble = opt._surrogate_settings(17, 2e-7)
    member = opt._member_settings(17, 2e-7)
    numerical = {key: pde[key] for key in COMMON}
    assert numerical == {key: ensemble[key] for key in COMMON} == {key: member[key] for key in COMMON}
    assert numerical["maxiter"] == 17 and numerical["gtol"] == 2e-7


def test_pde_ensemble_and_member_call_the_same_optimizer_with_identical_arguments(tmp_path, monkeypatch):
    calls = []

    def optimizer(objective, initial, **kwargs):
        callback = kwargs.pop("callback", None)
        calls.append((initial.copy(), kwargs.copy(), callback is not None))
        return SimpleNamespace(x=initial.copy(), success=True, status=0, nit=0, nfev=1,
            message="fixture", history=[], iteration_diagnostics=[], cg_iterations=0,
            nhev=0, failed_trial_evaluations=0, rejected_trials=0, negative_curvature_events=0,
            descent_fallbacks=0, hessian_failures=0)

    class Objective:
        H, y, variance, sigma = np.eye(4), np.zeros(4), 1., 1.
        forward_calls, counters = 0, {}
        solver = SimpleNamespace(counters={"forward_solves": 0})
        prior = SimpleNamespace(decode=lambda xi: xi.reshape(2, 2))
        last_quality = {"converged": True}

        def value_and_grad(self, xi):
            self.last_field = self.last_state = xi.reshape(2, 2)
            self.last_prediction = xi.copy()
            return float(xi @ xi), 2 * xi

    monkeypatch.setattr(opt, "minimize_newton_cg", optimizer)
    initial = np.zeros(4)
    pde_root = tmp_path / "pde"; pde_root.mkdir()
    opt._optimize_start(Objective(), initial, 0, opt._settings(CONFIG, 17, 2e-7), pde_root, False)
    opt._save_start(tmp_path / "ensemble", 0, Objective(), initial, opt._surrogate_settings(17, 2e-7), "fixture")
    opt._save_start(tmp_path / "member", 0, Objective(), initial, opt._member_settings(17, 2e-7), "fixture")
    assert len(calls) == 3
    for actual, kwargs, _ in calls:
        np.testing.assert_array_equal(actual, initial)
        assert kwargs == {"maxiter": 17, "gtol": 2e-7, **opt.NEWTON_CG_DEFAULTS}
    assert [has_callback for _, _, has_callback in calls] == [True, False, False]
