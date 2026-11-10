"""NRD MAP optimization, surrogate search, and frozen-candidate PDE verification.

All optimization implementation lives here. ``reference`` uses eight fixed
starts for the true-PDE MAP baseline. ``search`` optimizes five-member physical
surrogate means without PDE solves, and ``verify`` checks only globally frozen
selected candidates. All current searches use the Gaussian likelihood plus
whitened prior. Historical risk-penalized artifacts remain readable only.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
import numbers
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy import sparse
from scipy.linalg import norm
from scipy.optimize import OptimizeResult
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "script.NRD"

from .data_utility import (
    DEFAULT_CONFIG, SUPPORTED_SCALES, GaussianFEMPrior, _exclusive_lock, atomic_write_json,
    atomic_write_npz, authenticate_dataset, canonical_hash, file_sha256,
    inclusion_truth, l2_norm_squared, load_config, load_npz, make_solver,
    normalize_scale, normalize_scales, observation_matrix, scale_label,
    scaled_triple_count, sensor_coordinates, standard_normal, validate_config,
)
from .generate_data import run_generation


# Newton-CG implementation

NEWTON_CG_DEFAULTS = {
    "gauss_newton_iterations": 5,
    "max_cg_iterations": 100,
    "cg_tolerance_max": 0.5,
    "cg_tolerance_min": 1e-8,
    "armijo": 1e-4,
    "backtracking": 0.5,
    "max_backtracks": 40,
    "min_step": 1e-14,
}

_TRIAL_ERRORS = (RuntimeError, ValueError, FloatingPointError)


def _integer(name, value, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _real(name, value, lower, upper=None):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
            or not np.isfinite(value) or value <= lower or (upper is not None and value >= upper)):
        interval = f"({lower}, {upper})" if upper is not None else f"> {lower}"
        raise ValueError(f"{name} must be a finite real in {interval}")
    return float(value)


def _truncated_cg(gradient, hessp, tolerance, max_iterations):
    """Approximately solve H p = -g, truncating at nonpositive curvature.

At first-iteration negative curvature use the steepest descent direction.
After positive-curvature CG progress retain its accumulated descent step.
The outer routine checks descent again before attempting a line search.
"""
    step = np.zeros_like(gradient)
    residual = -gradient.copy()
    direction = residual.copy()
    residual_squared = float(residual @ residual)
    target = tolerance * float(norm(gradient))
    info = {"iterations": 0, "residual_norm": float(norm(residual)),
            "reason": "iteration_limit", "negative_curvature": False}
    for index in range(min(max_iterations, gradient.size)):
        product = hessp(direction)
        info["iterations"] += 1
        curvature = float(direction @ product)
        if not np.isfinite(curvature):
            info["reason"] = "nonfinite_curvature"
            return step, info
        if curvature <= 0.0:
            info.update(reason="negative_curvature", negative_curvature=True)
            return (-gradient.copy() if index == 0 else step), info
        alpha = residual_squared / curvature
        next_step = step + alpha * direction
        next_residual = residual - alpha * product
        if not np.isfinite(next_step).all() or not np.isfinite(next_residual).all():
            info["reason"] = "nonfinite_iterate"
            return step, info
        step, residual = next_step, next_residual
        info["residual_norm"] = float(norm(residual))
        if info["residual_norm"] <= target:
            info["reason"] = "residual_tolerance"
            return step, info
        next_squared = float(residual @ residual)
        direction = residual + (next_squared / residual_squared) * direction
        residual_squared = next_squared
    return step, info


def minimize_newton_cg(
    objective, initial, *, maxiter=300, gtol=1e-6, callback=None,
    gauss_newton_iterations=5, max_cg_iterations=100,
    cg_tolerance_max=0.5, cg_tolerance_min=1e-8,
    armijo=1e-4, backtracking=0.5, max_backtracks=40, min_step=1e-14,
):
    """Minimize a differentiable PDE objective without box constraints.

    The first ``gauss_newton_iterations`` accepted iterations use a GN
    Hessian, then the exact Hessian.  The relative CG residual tolerance is
    clipped ``sqrt(||g||_2 / ||g_initial||_2)``.  ``max_backtracks`` bounds
    reductions, hence a line search evaluates at most ``max_backtracks+1``
    trial points.  Hessian construction failure returns the last accepted
    point; a failed HVP falls back to steepest descent for that iteration.

    Status codes: 0 gradient converged, 1 iteration limit, 2 line search
    exhausted, 3 invalid Newton system/descent direction, 4 callback stopped.
    Initial objective errors propagate because there is no accepted point.
    ``nfev``/``njev`` count attempted joint objective/gradient evaluations;
    ``nhev`` counts attempted Hessian-vector products.  Callback evaluations
    performed by the caller are not included.  ``history`` starts at the
    initial point and otherwise contains only accepted iterates; unsuccessful
    line searches are retained separately in ``iteration_diagnostics``.
    """
    maxiter = _integer("maxiter", maxiter, 1)
    max_cg_iterations = _integer("max_cg_iterations", max_cg_iterations, 1)
    gauss_newton_iterations = _integer("gauss_newton_iterations", gauss_newton_iterations, 0)
    max_backtracks = _integer("max_backtracks", max_backtracks, 0)
    gtol = _real("gtol", gtol, 0)
    cg_tolerance_min = _real("cg_tolerance_min", cg_tolerance_min, 0, 1)
    cg_tolerance_max = _real("cg_tolerance_max", cg_tolerance_max, 0, 1)
    if cg_tolerance_min > cg_tolerance_max:
        raise ValueError("cg_tolerance_min must be <= cg_tolerance_max")
    armijo = _real("armijo", armijo, 0, 1)
    backtracking = _real("backtracking", backtracking, 0, 1)
    min_step = _real("min_step", min_step, 0, 1)
    if callback is not None and not callable(callback):
        raise ValueError("callback must be callable or None")
    x = np.array(initial, dtype=np.float64, copy=True)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("initial must be a nonempty finite one-dimensional vector")
    if not callable(getattr(objective, "value_and_grad", None)) or not callable(getattr(objective, "linearize_hessian", None)):
        raise ValueError("objective must provide value_and_grad and linearize_hessian")

    counts = {"nfev": 0, "njev": 0, "nhev": 0, "hessian_linearizations": 0,
              "cg_iterations": 0, "failed_trial_evaluations": 0,
              "rejected_objective_trials": 0, "rejected_trials": 0,
              "negative_curvature_events": 0, "descent_fallbacks": 0,
              "hessian_failures": 0}
    history, diagnostics = [], []

    def evaluate(point):
        counts["nfev"] += 1
        counts["njev"] += 1
        value, gradient = objective.value_and_grad(point)
        value = float(value)
        gradient = np.asarray(gradient, dtype=np.float64)
        if gradient.shape != x.shape or not np.isfinite(value) or not np.isfinite(gradient).all():
            raise ValueError("Objective must return a finite scalar and a finite matching gradient")
        return value, gradient.copy()

    value, gradient = evaluate(x)
    initial_gradient_norm = float(norm(gradient))

    def entry(iteration):
        return {"iteration": iteration, "objective": value,
                "gradient_inf": float(norm(gradient, np.inf)),
                "gradient_norm": float(norm(gradient)), "nfev": counts["nfev"],
                "nhev": counts["nhev"]}

    history.append(entry(0))

    def finish(status, message):
        return OptimizeResult(
            x=x.copy(), fun=value, jac=gradient.copy(), success=status == 0,
            status=status, message=message, nit=len(history) - 1,
            accepted_steps=len(history) - 1, history=history,
            iteration_diagnostics=diagnostics, **counts,
        )

    if norm(gradient, np.inf) <= gtol:
        return finish(0, "Gradient infinity norm satisfies gtol.")

    for iteration in range(maxiter):
        use_gauss_newton = iteration < gauss_newton_iterations
        eta = float(np.clip(np.sqrt(float(norm(gradient)) / initial_gradient_norm),
                            cg_tolerance_min, cg_tolerance_max))
        detail = {"iteration": iteration + 1, "gauss_newton": use_gauss_newton,
                  "cg_tolerance": eta, "accepted": False,
                  "trial_evaluations": 0, "failed_trial_evaluations": 0,
                  "rejected_objective_trials": 0}
        counts["hessian_linearizations"] += 1
        try:
            linearization = objective.linearize_hessian(x.copy(), gauss_newton=use_gauss_newton)
            if not callable(linearization):
                raise ValueError("linearize_hessian must return a callable")
        except _TRIAL_ERRORS as error:
            counts["hessian_failures"] += 1
            detail.update(reason="hessian_linearization_failed", error=str(error))
            diagnostics.append(detail)
            return finish(3, f"Hessian linearization failed at the accepted iterate: {error}")

        def hessp(direction):
            counts["nhev"] += 1
            product = np.asarray(linearization(direction), dtype=np.float64)
            if product.shape != x.shape or not np.isfinite(product).all():
                raise ValueError("Hessian-vector product must be finite with the parameter shape")
            return product

        products_before = counts["nhev"]
        try:
            step, cg = _truncated_cg(gradient, hessp, eta, max_cg_iterations)
        except _TRIAL_ERRORS as error:
            counts["hessian_failures"] += 1
            step = -gradient.copy()
            cg = {"iterations": counts["nhev"] - products_before,
                  "reason": "hessian_product_failed", "error": str(error),
                  "negative_curvature": False, "residual_norm": float(norm(gradient))}
            counts["descent_fallbacks"] += 1
        counts["cg_iterations"] += cg["iterations"]
        counts["negative_curvature_events"] += int(cg["negative_curvature"])
        slope = float(gradient @ step)
        if not np.isfinite(step).all() or not np.isfinite(slope) or slope >= 0:
            step = -gradient.copy()
            slope = -float(gradient @ gradient)
            counts["descent_fallbacks"] += 1
            cg["descent_fallback"] = True
        detail.update(cg=cg, directional_derivative=slope)
        if not np.isfinite(slope) or slope >= 0:
            detail["reason"] = "no_finite_descent_direction"
            diagnostics.append(detail)
            return finish(3, "Could not construct a finite descent direction.")

        step_length = 1.0
        for _backtrack in range(max_backtracks + 1):
            if step_length < min_step:
                break
            trial = x + step_length * step
            if np.array_equal(trial, x):
                detail["last_trial_error"] = "Step is below floating-point resolution."
                break
            detail["trial_evaluations"] += 1
            try:
                if not np.isfinite(trial).all():
                    raise FloatingPointError("Nonfinite trial parameter")
                trial_value, trial_gradient = evaluate(trial)
            except _TRIAL_ERRORS as error:
                counts["failed_trial_evaluations"] += 1
                counts["rejected_trials"] += 1
                detail["failed_trial_evaluations"] += 1
                detail["last_trial_error"] = f"{type(error).__name__}: {error}"
                step_length *= backtracking
                continue
            if trial_value <= value + armijo * step_length * slope:
                x, value, gradient = trial, trial_value, trial_gradient
                detail.update(accepted=True, step_length=step_length, reason="armijo")
                break
            counts["rejected_objective_trials"] += 1
            counts["rejected_trials"] += 1
            detail["rejected_objective_trials"] += 1
            step_length *= backtracking
        diagnostics.append(detail)
        if not detail["accepted"]:
            return finish(2, "Armijo line search exhausted; retained the last accepted iterate.")
        accepted_entry = entry(iteration + 1)
        accepted_entry.update(step_length=step_length, gauss_newton=use_gauss_newton,
                              cg_iterations=cg["iterations"], cg_tolerance=eta,
                              cg_reason=cg["reason"],
                              rejected_trials=detail["trial_evaluations"] - 1,
                              failed_trial_evaluations=detail["failed_trial_evaluations"])
        history.append(accepted_entry)
        if callback is not None:
            try:
                callback(x.copy())
            except StopIteration:
                return finish(4, "Callback requested termination at the accepted iterate.")
        if norm(gradient, np.inf) <= gtol:
            return finish(0, "Gradient infinity norm satisfies gtol.")
    return finish(1, "Maximum number of Newton iterations reached.")

# PDE MAP objective and inverse-data authentication

class MAPObjective:
    """J(xi)=||H u(A^-1 L xi)-y||²/(2 sigma²)+||xi||²/2."""

    def __init__(self, solver, prior, H, observations, noise_std):
        self.solver, self.prior = solver, prior
        self.H = sparse.csr_matrix(H, dtype=np.float64)
        if (self.H.shape[0] < 1 or self.H.shape[1] != prior.dimension
                or not np.isfinite(self.H.data).all()):
            raise ValueError("Observation matrix must have finite entries and one column per state node")
        self.y = np.asarray(observations, dtype=np.float64)
        self.sigma = float(noise_std)
        if self.y.shape != (self.H.shape[0],) or not np.isfinite(self.y).all():
            raise ValueError("Invalid observation vector")
        if not np.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("noise_std must be a fixed positive value")
        self.variance = self.sigma * self.sigma
        if (not np.isfinite(self.variance) or self.variance <= 0
                or not np.isfinite(1.0 / self.variance)):
            raise ValueError("Noise variance and precision must be representable finite values")
        self.forward_calls = 0
        # Hessian counters count attempted products and PDE linear solves only;
        # the prior's fixed whitening factorizations are not PDE solves.
        self.hessian_linearizations = 0
        self.hessian_products = 0
        self.hessian_linear_solves = 0
        self._xi = self._result = None

    def value_and_grad(self, xi):
        xi = np.asarray(xi, dtype=np.float64)
        if xi.shape != (self.prior.dimension,) or not np.isfinite(xi).all():
            raise ValueError("Invalid full-dimensional whitened parameter")
        if self._xi is not None and np.array_equal(xi, self._xi):
            return self._result[0], self._result[1].copy()
        field = self.prior.decode(xi)
        self.forward_calls += 1
        state, quality = self.solver.solve(field)
        residual = self.H @ state.reshape(-1) - self.y
        state_gradient = self.H.T @ (residual / self.variance)
        field_gradient = self.solver.adjoint(field, state, state_gradient)
        gradient = self.prior.pullback(field_gradient) + xi
        cost = 0.5 * float(residual @ residual) / self.variance + 0.5 * float(xi @ xi)
        if not np.isfinite(cost) or not np.isfinite(gradient).all():
            raise RuntimeError("Nonfinite MAP objective/gradient")
        self._xi, self._result = xi.copy(), (cost, gradient.copy())
        self.last_state, self.last_field, self.last_quality = state, field, quality
        return cost, gradient

    def linearize_hessian(self, xi, *, gauss_newton=False):
        """Freeze the discrete MAP Hessian at ``xi`` and return ``hessp(v)``.

        With R(a,u)=0, K=R_u, and the positive adjoint
        K^T lambda=H^T(Hu-y)/sigma^2, the reduced field gradient is
        -R_a^T lambda. Each product solves

          K w = -R_a b,
          K^T z = H^T H w/sigma^2 - (D K[b,w])^T lambda,

        where b is the whitened direction decoded into the FE field. The exact
        derivative of -R_a^T lambda includes exp(a)'s second derivative and the
        6*u*w*lambda cubic-reaction contribution to the incremental adjoint.
        Gauss--Newton omits every residual/adjoint-dependent curvature term.

        Setup may evaluate the base forward/gradient if it is not cached. Exact
        setup additionally solves one base adjoint, since solver.adjoint returns
        the field gradient rather than its dual vector. Each product then uses
        two PDE linear solves, zero forward solves, and the captured LU factor.
        Later objective/solver evaluations cannot change this linearization.
        """
        if not isinstance(gauss_newton, (bool, np.bool_)):
            raise ValueError("gauss_newton must be a boolean")
        self.value_and_grad(xi)
        from .fem_solver import TRIANGLE_BARYCENTRIC as basis, TRIANGLE_WEIGHTS as weights

        solver, prior = self.solver, self.prior
        field = self.last_field.reshape(-1).copy()
        state = self.last_state.reshape(-1).copy()
        H, variance = self.H.copy(), self.variance
        factor, exponential = solver._linearization(field, state)
        # Keep references to the current factor and matrix, not to mutable cache
        # attributes which a line-search forward solve will replace.
        jacobian = solver._cached_jacobian.copy()
        exponential = exponential.copy()
        triangles, gradients, areas = solver.triangles, solver.basis_gradients, solver.areas
        interior = solver.interior
        grad_state = np.einsum("ti,tij->tj", state[triangles], gradients)
        coefficient = areas[:, None] * np.einsum("tq,q,qi->ti", exponential, weights, basis)
        self.hessian_linearizations += 1

        def linear_solve(rhs, *, transpose, kind):
            self.hessian_linear_solves += 1
            solver.counters["linear_solves"] += 1
            solver.counters[kind] += 1
            value = np.zeros(solver.ndof, dtype=np.float64)
            value[interior] = factor.solve(rhs[interior], trans="T" if transpose else "N")
            residual = ((jacobian.T if transpose else jacobian) @ value-rhs)[interior]
            norm, rhs_norm = np.linalg.norm(residual), np.linalg.norm(rhs[interior])
            if (not np.isfinite(value).all() or not np.isfinite(norm) or not np.isfinite(rhs_norm)
                    or norm > max(solver.absolute_tolerance, solver.relative_tolerance*rhs_norm)):
                raise RuntimeError("NRD Hessian linear solve failed the requested residual tolerance")
            return value

        if not gauss_newton:
            residual = H @ state-self.y
            dual = linear_solve(H.T @ (residual/variance), transpose=True, kind="adjoint_solves")
            grad_dual = np.einsum("ti,tij->tj", dual[triangles], gradients)
            base_contraction = np.einsum("ti,ti->t", grad_state, grad_dual)
            state_at_quad = np.einsum("qi,ti->tq", basis, state[triangles])
            dual_at_quad = np.einsum("qi,ti->tq", basis, dual[triangles])

        def hessp(direction):
            direction = np.asarray(direction, dtype=np.float64)
            if direction.shape != (prior.dimension,) or not np.isfinite(direction).all():
                raise ValueError("Hessian direction must be a finite full-dimensional whitened vector")
            self.hessian_products += 1
            field_direction = prior.decode(direction).reshape(-1)
            direction_at_quad = np.einsum("qi,ti->tq", basis, field_direction[triangles])
            integrated_direction = areas*np.einsum("tq,tq,q->t", exponential, direction_at_quad, weights)
            tangent_rhs = -solver._scatter(integrated_direction[:, None] *
                                           np.einsum("tij,tj->ti", gradients, grad_state))
            tangent = linear_solve(tangent_rhs, transpose=False, kind="tangent_solves")
            adjoint_rhs = H.T @ ((H @ tangent)/variance)
            if not gauss_newton:
                # (D_a K[b])^T lambda from the exponential diffusivity.
                adjoint_rhs -= solver._scatter(integrated_direction[:, None] *
                                                np.einsum("tij,tj->ti", gradients, grad_dual))
                # (D_u K[w])^T lambda from the cubic reaction, using exactly
                # the residual's existing quadrature, not a new continuous rule.
                tangent_at_quad = np.einsum("qi,ti->tq", basis, tangent[triangles])
                reaction_curvature = 6*state_at_quad*tangent_at_quad*dual_at_quad
                adjoint_rhs -= solver._scatter(areas[:, None] *
                                                np.einsum("tq,q,qi->ti", reaction_curvature, weights, basis))
            incremental_dual = linear_solve(adjoint_rhs, transpose=True, kind="adjoint_solves")
            grad_incremental_dual = np.einsum("ti,tij->tj", incremental_dual[triangles], gradients)
            contraction = np.einsum("ti,ti->t", grad_state, grad_incremental_dual)
            local_gradient = -coefficient*contraction[:, None]
            if not gauss_newton:
                grad_tangent = np.einsum("ti,tij->tj", tangent[triangles], gradients)
                local_gradient -= coefficient*np.einsum("ti,ti->t", grad_tangent, grad_dual)[:, None]
                differentiated_coefficient = areas[:, None] * np.einsum(
                    "tq,tq,q,qi->ti", exponential, direction_at_quad, weights, basis)
                local_gradient -= differentiated_coefficient*base_contraction[:, None]
            result = prior.pullback(solver._scatter(local_gradient)) + direction
            if not np.isfinite(result).all():
                raise RuntimeError("Nonfinite MAP Hessian product")
            return result

        return hessp


def solve_map(objective, *, master_seed, starts=1, maxiter=300, gtol=1e-6):
    for name, value in (("starts", starts), ("maxiter", maxiter)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not np.isfinite(gtol) or gtol <= 0:
        raise ValueError("gtol must be finite and positive")
    standard_normal(master_seed, 42, 0, 0)  # Validate the seed even for the zero-only start.
    strict_threshold = max(10 * gtol, 1e-5)
    candidates, records = [], []
    for index in range(starts):
        initial = (np.zeros(objective.prior.dimension) if index == 0 else
                   standard_normal(master_seed, 42, index, objective.prior.dimension))
        before = objective.forward_calls
        result = minimize_newton_cg(objective, initial, maxiter=maxiter, gtol=gtol)
        value, gradient = objective.value_and_grad(result.x)
        grad_inf = float(np.linalg.norm(gradient, np.inf))
        strict = bool(result.success and grad_inf <= strict_threshold)
        records.append({"start": index, "objective": value, "gradient_inf": grad_inf,
                        "optimizer_success": bool(result.success), "strictly_converged": strict,
                        "message": str(result.message), "iterations": int(result.nit),
                        "forward_calls": objective.forward_calls - before})
        candidates.append(result.x.copy())
    converged = [i for i, record in enumerate(records) if record["strictly_converged"]]
    selection = min(converged or range(starts), key=lambda i: records[i]["objective"])
    selected = candidates[selection]
    objective.value_and_grad(selected)
    return selected, {"selected_start": selection, "converged": bool(converged),
                      "global_optimum_certified": False, "starts": records,
                      "total_forward_calls": objective.forward_calls,
                      "optimization_settings": {
                          "optimizer": "inexact_Newton_CG", "starts": int(starts),
                          "master_seed": int(master_seed), "start_stream": 42,
                          "initialization": "zero_then_keyed_standard_normal",
                          "maxiter": int(maxiter), "gtol": float(gtol),
                          **NEWTON_CG_DEFAULTS,
                          "strict_gradient_inf_threshold": float(strict_threshold),
                          "failure_policy": "abort_without_selecting_a_candidate"}}


def reference_config_path(data_dir, explicit=None):
    """Keep inverse generation tied to this cohort's saved physical settings."""
    if explicit is not None:
        return Path(explicit)
    root = Path(data_dir)
    for name in ("config.input.json", "triples_config.input.json"):
        saved = root / name
        if saved.is_file():
            return saved
    return Path(__file__).with_name("configs") / "nrd_triples.json"


def load_inverse_data(data_dir):
    """Authenticate the inverse archive and its mathematical protocol before solving."""
    root = Path(data_dir)
    config_path, protocol_path = root / "config.input.json", root / "protocol.json"
    config = load_config(config_path)
    envelope = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol = envelope.get("protocol")
    if not isinstance(protocol, dict) or envelope.get("protocol_hash") != canonical_hash(protocol):
        raise ValueError("Invalid frozen generation protocol hash")
    if protocol.get("config") != config:
        raise ValueError("Inverse protocol and resolved configuration differ")
    path = root / "inverse.npz"
    commit = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    expected = {"protocol_hash": envelope["protocol_hash"], "stage": "inverse",
                "start": 0, "stop": 1, "file": "inverse.npz"}
    if any(commit.get(key) != value for key, value in expected.items()):
        raise ValueError("Inverse commit does not match its frozen protocol and single inverse trial")
    if commit.get("sha256") != file_sha256(path):
        raise ValueError("Inverse data hash mismatch")
    dataset = load_npz(path)
    declared_arrays = commit.get("arrays")
    if not isinstance(declared_arrays, dict) or set(declared_arrays) != set(dataset):
        raise ValueError("Inverse array schema does not match its commit")
    for name, value in dataset.items():
        schema = declared_arrays[name]
        if (not isinstance(schema, dict) or schema.get("shape") != list(value.shape)
                or schema.get("dtype") != str(value.dtype)):
            raise ValueError(f"Inverse array schema differs: {name}")
        if not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
            raise ValueError(f"Inverse array must contain finite numeric values: {name}")
    n = config["pde"]["cells_per_axis"] + 1
    points = sensor_coordinates(config)
    m = len(points)
    shapes = {"log_diffusivity": (n, n), "state": (n, n),
              "observation_coordinates": (m, 2), "observations": (m,),
              "clean_observations": (m,), "noise": (m,), "noise_std": ()}
    if any(name not in dataset or dataset[name].shape != shape for name, shape in shapes.items()):
        raise ValueError("Inverse data shapes do not match the configured field and observations")
    if any(dataset[name].dtype != np.dtype(np.float64) for name in shapes):
        raise ValueError("Inverse scientific arrays must use the configured float64 representation")
    if not np.array_equal(dataset["observation_coordinates"], points):
        raise ValueError("Inverse observation coordinates differ from the frozen configuration")
    sigma = float(dataset["noise_std"])
    expected_sigma = config["observation"]["noise_fraction"] * np.max(np.abs(dataset["clean_observations"]))
    if sigma <= 0 or not np.isclose(sigma, expected_sigma, rtol=1e-12, atol=0):
        raise ValueError("Inverse noise_std is not the configured fixed noise scale")
    state = dataset["state"]
    if np.any(state[[0, -1], :]) or np.any(state[:, [0, -1]]):
        raise ValueError("Inverse reference state violates its zero Dirichlet boundary")
    H = observation_matrix(np.linspace(0., 1., n), points)
    if not np.allclose(H @ state.ravel(), dataset["clean_observations"], rtol=1e-12, atol=1e-14):
        raise ValueError("Clean inverse observations do not match the stored reference state")
    if not np.array_equal(dataset["observations"], dataset["clean_observations"] + dataset["noise"]):
        raise ValueError("Noisy inverse observations do not equal clean observations plus noise")
    return config, dataset, {"inverse_data_sha256": commit["sha256"],
                             "config_sha256": file_sha256(config_path),
                             "generation_protocol_hash": envelope["protocol_hash"],
                             "generation_protocol_sha256": file_sha256(protocol_path)}


def _inverse_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--starts", type=int, default=1,
                        help="One zero start by default; use --starts 8 for the planned comparison")
    parser.add_argument("--maxiter", type=int, help="Defaults to inverse.maxiter in the frozen config")
    parser.add_argument("--gtol", type=float, default=1e-6)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        raise FileExistsError("Use a new output directory to preserve previous inverse results")
    config, dataset, provenance = load_inverse_data(args.data_dir)
    solver = make_solver(config)
    prior = GaussianFEMPrior(solver, config)
    H = observation_matrix(solver.nodes, dataset["observation_coordinates"])
    objective = MAPObjective(solver, prior, H, dataset["observations"], dataset["noise_std"].item())
    maxiter = config["inverse"]["maxiter"] if args.maxiter is None else args.maxiter
    xi, report = solve_map(objective, master_seed=config["seed"], starts=args.starts,
                           maxiter=maxiter, gtol=args.gtol)
    report.update(provenance)
    report["reference_solver"] = solver.metadata()
    report["reference_code_sha256"] = {
        name: file_sha256(Path(__file__).with_name(name))
        for name in ("optimize_risk.py", "data_utility.py", "fem_solver.py")}
    report["reference_versions"] = {"python": platform.python_version(),
                                    "numpy": np.__version__, "scipy": scipy.__version__}
    report["planned_comparison_starts"] = config["inverse"]["planned_comparison_starts"]
    report["matches_planned_start_count"] = args.starts == report["planned_comparison_starts"]
    atomic_write_npz(args.output_dir / "map.npz", xi=xi, log_diffusivity=objective.last_field,
                     state=objective.last_state)
    atomic_write_json(args.output_dir / "report.json", report)
    print(json.dumps(report, indent=2))

# Read-only authentication of completed PDE references

def same_problem_config(a, b):
    """Compare all configuration fields except two historical optimizer labels."""
    def normalized(config):
        config = deepcopy(config)
        inverse = config.get("inverse")
        if isinstance(inverse, dict):
            inverse.pop("optimizer", None)
            inverse.pop("optimizer_provenance", None)
        return config

    return normalized(a) == normalized(b)


def _completed_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read completed-result metadata: {path.name}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Completed-result metadata must be an object: {path.name}")
    return value


def _archive(path, digest):
    try:
        if not isinstance(digest, str) or file_sha256(path) != digest:
            raise ValueError(f"Completed-result checksum mismatch: {path.name}")
        arrays = load_npz(path)
    except (OSError, ValueError, EOFError) as error:
        raise ValueError(f"Invalid completed-result archive: {path.name}") from error
    if any(not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all()
           for value in arrays.values()):
        raise ValueError(f"Completed-result arrays must be finite numeric values: {path.name}")
    return arrays


def _equal_arrays(actual, expected, label):
    if (actual.keys() != expected.keys()
            or any(actual[key].dtype != expected[key].dtype
                   or not np.array_equal(actual[key], expected[key]) for key in expected)):
        raise ValueError(f"Completed-result arrays differ from {label}")


def _number_matches(actual, expected, label):
    if (isinstance(actual, bool) or not isinstance(actual, (int, float))
            or not np.isfinite(actual) or not np.isclose(actual, expected, rtol=1e-11, atol=1e-12)):
        raise ValueError(f"Completed-result {label} differs from its scientific arrays")


def _read_completed(root, report, config, settings, data, initial_points, solver, provenance):
    if report.get("completed_starts") != 8:
        raise ValueError("Completed result must contain eight terminal starts")
    envelope = _completed_json(root / "protocol.json")
    protocol = envelope.get("protocol")
    digest = envelope.get("protocol_hash")
    if not isinstance(protocol, dict) or digest != canonical_hash(protocol):
        raise ValueError("Completed-result protocol hash mismatch")
    if (protocol.get("schema_version") != 1 or protocol.get("kind") != "PDE_MAP_fixed_8starts"
            or report.get("kind") != protocol["kind"] or report.get("protocol_hash") != digest):
        raise ValueError("Completed-result identity does not match its protocol")
    frozen_config = protocol.get("config")
    if not isinstance(frozen_config, dict) or not same_problem_config(frozen_config, config):
        raise ValueError("Completed-result mathematical configuration differs")
    if (settings.get("optimizer") != "inexact_Newton_CG"
            or protocol.get("optimization_settings") != settings
            or report.get("optimization_settings") != settings):
        raise ValueError("Completed-result Newton-CG settings differ")
    if protocol.get("solver") != solver.metadata():
        raise ValueError("Completed-result solver metadata differs")
    if protocol.get("inverse_data") != provenance:
        raise ValueError("Completed-result inverse-data provenance differs")
    truth = protocol.get("truth_settings")
    if not isinstance(truth, dict) or any(config["inverse"]["truth"].get(key) != value for key, value in truth.items()):
        raise ValueError("Completed-result fixed truth differs")

    inputs = report.get("inputs")
    if not isinstance(inputs, dict) or set(inputs) != {"observations", "initial_points"}:
        raise ValueError("Completed result is missing frozen input metadata")
    for name, expected in (("observations", data), ("initial_points", initial_points)):
        commit = _completed_json(root / f"{name}.json")
        if (commit != inputs[name] or commit.get("protocol_hash") != digest
                or commit.get("file") != f"{name}.npz"):
            raise ValueError(f"Completed-result {name} commit differs")
        arrays = _archive(root / f"{name}.npz", commit.get("sha256"))
        _equal_arrays(arrays, expected, f"frozen {name}")

    n = len(solver.nodes)
    dimension = n * n
    points = data["observation_coordinates"]
    H = observation_matrix(solver.nodes, points)
    sigma = float(data["noise_std"])
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Completed-result noise scale must be positive")
    prior = GaussianFEMPrior(solver, config)
    shapes = {"xi": (dimension,), "log_diffusivity": (n, n), "state": (n, n),
              "predicted_observations": (len(points),), "observation_residual": (len(points),),
              "gradient_xi": (dimension,), "initial_xi": (dimension,),
              "initial_log_diffusivity": (n, n), "initial_state": (n, n)}
    records, endpoints = [], {}
    for index in range(8):
        record = _completed_json(root / "starts" / f"start_{index:02d}.json")
        if record.get("protocol_hash") != digest or record.get("id") != index:
            raise ValueError(f"Completed start {index} identity differs")
        status = record.get("status")
        if status not in {"failed", "converged", "not_converged"}:
            raise ValueError(f"Completed start {index} has invalid terminal status")
        if status == "failed":
            if record.get("strictly_converged") is not False or record.get("optimizer_success") is not False:
                raise ValueError(f"Failed start {index} cannot be marked converged")
            records.append(record)
            continue
        filename = f"starts/start_{index:02d}.npz"
        if record.get("file") != filename:
            raise ValueError(f"Completed start {index} archive path differs")
        arrays = _archive(root / filename, record.get("sha256"))
        if (set(arrays) != set(shapes)
                or any(arrays[key].shape != shape or arrays[key].dtype != np.float64
                       for key, shape in shapes.items())):
            raise ValueError(f"Completed start {index} scientific array schema differs")
        if (not np.array_equal(arrays["initial_xi"], initial_points["xi"][index])
                or not np.array_equal(arrays["initial_log_diffusivity"], initial_points["log_diffusivity"][index])):
            raise ValueError(f"Completed start {index} differs from its fixed initial point")
        if not np.allclose(arrays["log_diffusivity"], prior.decode(arrays["xi"]), rtol=1e-11, atol=1e-12):
            raise ValueError(f"Completed start {index} field differs from its whitened coordinates")
        for key in ("state", "initial_state"):
            if np.any(arrays[key][[0, -1], :]) or np.any(arrays[key][:, [0, -1]]):
                raise ValueError(f"Completed start {index} violates the state boundary condition")
        predicted = H @ arrays["state"].ravel()
        residual = predicted - data["observations"]
        if (not np.allclose(arrays["predicted_observations"], predicted, rtol=1e-12, atol=1e-14)
                or not np.allclose(arrays["observation_residual"], residual, rtol=1e-12, atol=1e-14)):
            raise ValueError(f"Completed start {index} observation residual differs")
        misfit = 0.5 * float(residual @ residual) / sigma**2
        penalty = 0.5 * float(arrays["xi"] @ arrays["xi"])
        gradient_inf = float(np.linalg.norm(arrays["gradient_xi"], np.inf))
        initial_residual = H @ arrays["initial_state"].ravel() - data["observations"]
        initial_cost = 0.5 * float(initial_residual @ initial_residual) / sigma**2
        initial_cost += 0.5 * float(arrays["initial_xi"] @ arrays["initial_xi"])
        for name, expected in (("objective", misfit + penalty), ("misfit", misfit), ("prior", penalty),
                               ("gradient_inf", gradient_inf), ("initial_objective", initial_cost)):
            _number_matches(record.get(name), expected, f"start {index} {name}")
        if not isinstance(record.get("optimizer_success"), bool):
            raise ValueError(f"Completed start {index} optimizer success flag is invalid")
        strict = record["optimizer_success"] and gradient_inf <= settings["strict_gradient_inf_threshold"]
        if record.get("strictly_converged") is not strict or (status == "converged") != strict:
            raise ValueError(f"Completed start {index} convergence metadata differs")
        records.append(record)
        endpoints[index] = arrays
    if report.get("starts") != records:
        raise ValueError("Completed report differs from its per-start commits")

    finite = [record for record in records if record["status"] != "failed"]
    strict = [record for record in finite if record["strictly_converged"]]
    selected = min(strict or finite, key=lambda record: record["objective"]) if finite else None
    minimum = min(finite, key=lambda record: record["objective"]) if finite else None
    expected_summary = {
        "failed_starts": 8 - len(finite), "converged_starts": len(strict),
        "selected_start": selected["id"] if selected else None,
        "min_objective_start": minimum["id"] if minimum else None,
        "converged": bool(strict), "global_optimum_certified": False,
        "status": "completed" if finite else "no_finite_candidate",
        "map_file": "map.npz" if selected else None,
    }
    if any(report.get(key) != value for key, value in expected_summary.items()):
        raise ValueError("Completed report selection or convergence summary differs")
    if selected:
        _number_matches(report.get("selected_objective"), selected["objective"], "selected objective")
        _number_matches(report.get("minimum_endpoint_objective"), minimum["objective"], "minimum endpoint objective")
        mapped = _archive(root / "map.npz", report.get("map_sha256"))
        expected_map = {key: endpoints[selected["id"]][key] for key in
                        ("xi", "log_diffusivity", "state", "predicted_observations", "observation_residual", "gradient_xi")}
        expected_map["selected_start"] = np.array(selected["id"])
        _equal_arrays(mapped, expected_map, "the selected endpoint")
    elif report.get("selected_objective") is not None or report.get("minimum_endpoint_objective") is not None:
        raise ValueError("A result without finite endpoints cannot have a selected objective")
    result = deepcopy(report)
    result.update(reused_completed_result=True, new_starts=0,
                  new_optimization_forward_calls=0, new_observation_forward_calls=0)
    return result


def read_completed_result(root, config, settings, data, initial_points, solver, provenance):
    """Authenticate eight terminal starts and return a read-only reuse report.

    A missing report or an explicitly incomplete report returns ``None``.
    A purportedly complete but incompatible/corrupt result raises ``ValueError``.
    The returned report keeps the historical protocol hash and provenance;
    only this invocation's new-work counters are reset in its in-memory copy.
    """
    root = Path(root)
    if not (root / "report.json").exists():
        return None
    report = _completed_json(root / "report.json")
    if report.get("status") == "incomplete":
        return None
    if report.get("status") not in {"completed", "no_finite_candidate"}:
        raise ValueError("Completed report has an invalid status")
    try:
        return _read_completed(root, report, config, settings, data, initial_points, solver, provenance)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("Completed-result metadata or arrays are malformed") from error

# Eight-start PDE reference

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data/NRD/data/m3_t2p5e-3"
OUTPUT_NAME = "optimize_risk_newton_cg_8starts"
N_STARTS = 8
START_STREAM = 42

# These physical values define the inverse example, independently of prior draws.
TRUTH_SETTINGS = {
    "kind": "low_annulus_high_square",
    "center": [0.8, 0.2],
    "radii": [0.5, 0.6],
    "square": [0.6, 0.8, 0.2, 0.4],
    "annulus_value": -4.0,
    "square_value": 2.0,
    "background": -2.0,
}


def configure_inverse(config):
    """Resolve the fixed truth before either generation or protocol freezing."""
    config = deepcopy(config)
    config["inverse"]["truth"].update(deepcopy(TRUTH_SETTINGS))
    config["inverse"]["planned_comparison_starts"] = N_STARTS
    return validate_config(config)


def build_initial_points(prior, seed):
    """Zero field followed by seven fixed prior samples, with no resampling."""
    xi = np.zeros((N_STARTS, prior.dimension), dtype=np.float64)
    for index in range(1, N_STARTS):
        xi[index] = standard_normal(seed, START_STREAM, index, prior.dimension)
    fields = np.stack([prior.decode(point) for point in xi])
    return {"ids": np.arange(N_STARTS), "xi": xi, "log_diffusivity": fields}


def _optimizer_settings(maxiter, gtol):
    """One numerical optimizer configuration for PDE, ensemble, and member MAP."""
    if isinstance(maxiter, bool) or not isinstance(maxiter, int) or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")
    if not np.isfinite(gtol) or gtol <= 0:
        raise ValueError("gtol must be finite and positive")
    return {"optimizer": "inexact_Newton_CG", "maxiter": maxiter, "gtol": float(gtol),
            "strict_gradient_inf_threshold": max(10 * float(gtol), 1e-5), **NEWTON_CG_DEFAULTS}


def _settings(config, maxiter, gtol):
    maxiter = config["inverse"]["maxiter"] if maxiter is None else maxiter
    settings = _optimizer_settings(maxiter, gtol)
    settings.update({
        "starts": N_STARTS, "master_seed": config["seed"], "start_stream": START_STREAM,
        "initialization": "zero_then_7_fixed_full_Gaussian_prior_draws",
        "selection": "strictly_converged_first_then_lowest_MAP_objective",
        "fallback": "lowest_finite_endpoint_explicitly_marked_unconverged",
        "failure_policy": "record_failed_start_and_continue_without_replacement",
    })
    settings["hessian"] = "initial_Gauss_Newton_then_exact_discrete_reduced_Hessian"
    settings["trial_failure_policy"] = "reject_trial_and_backtrack_preserving_accepted_iterate"
    return settings


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _freeze_arrays(root, name, arrays, protocol_hash):
    path = root / (name + ".npz")
    commit_path = path.with_suffix(".json")
    if commit_path.exists():
        commit = _read_json(commit_path)
        if (commit.get("protocol_hash") != protocol_hash or commit.get("file") != path.name
                or not path.is_file() or commit.get("sha256") != file_sha256(path)):
            raise ValueError(f"Frozen {name} checksum or protocol mismatch")
        saved = load_npz(path)
        if saved.keys() != arrays.keys() or any(not np.array_equal(saved[k], arrays[k]) for k in arrays):
            raise ValueError(f"Frozen {name} differs from the deterministic protocol")
        return commit
    atomic_write_npz(path, **arrays)
    commit = {"protocol_hash": protocol_hash, "file": path.name, "sha256": file_sha256(path)}
    atomic_write_json(commit_path, commit)
    return commit


def _load_start(root, index, protocol_hash, dimension, n):
    path = root / "starts" / f"start_{index:02d}.json"
    if not path.exists():
        return None
    record = _read_json(path)
    if record.get("protocol_hash") != protocol_hash or record.get("id") != index:
        raise ValueError(f"Start {index} protocol mismatch")
    if record.get("status") == "failed":
        return record
    archive = path.with_suffix(".npz")
    if (record.get("file") != archive.relative_to(root).as_posix()
            or not archive.is_file() or record.get("sha256") != file_sha256(archive)):
        raise ValueError(f"Start {index} checksum mismatch")
    arrays = load_npz(archive)
    if (arrays["xi"].shape != (dimension,) or arrays["state"].shape != (n, n)
            or any(not np.isfinite(a).all() for a in arrays.values())):
        raise ValueError(f"Start {index} has invalid scientific arrays")
    return record


def _append_event(root, **values):
    with (root / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time_utc": datetime.now(timezone.utc).isoformat(), **values},
                                allow_nan=False) + "\n")


def _optimize_start(objective, initial, index, settings, root, progress):
    history = []
    started = time.perf_counter()
    counters_before = objective.solver.counters.copy()

    def capture(xi, iteration):
        value, gradient = objective.value_and_grad(xi)
        residual = objective.H @ objective.last_state.ravel() - objective.y
        entry = {"iteration": iteration, "objective": value,
                 "misfit": 0.5 * float(residual @ residual) / objective.variance,
                 "prior": 0.5 * float(xi @ xi),
                 "gradient_inf": float(np.linalg.norm(gradient, np.inf)),
                 "forward_calls": objective.forward_calls,
                 "wall_seconds": time.perf_counter() - started}
        history.append(entry)
        _append_event(root, event="iteration", start=index, **entry)
        if progress and (iteration == 0 or iteration % 5 == 0):
            print(f"Start {index + 1}/{N_STARTS}, iteration {iteration}: "
                  f"J={value:.8g}, |grad|inf={entry['gradient_inf']:.3g}", flush=True)

    capture(initial, 0)
    initial_state = objective.last_state.copy()
    result = minimize_newton_cg(
        objective, initial.copy(), maxiter=settings["maxiter"], gtol=settings["gtol"],
        callback=lambda xi: capture(xi, len(history)),
        **{key: settings[key] for key in NEWTON_CG_DEFAULTS})
    value, gradient = objective.value_and_grad(result.x)
    residual = objective.H @ objective.last_state.ravel() - objective.y
    gradient_inf = float(np.linalg.norm(gradient, np.inf))
    strict = bool(result.success and gradient_inf <= settings["strict_gradient_inf_threshold"])
    arrays = {"xi": result.x, "log_diffusivity": objective.last_field,
              "state": objective.last_state, "predicted_observations": residual + objective.y,
              "observation_residual": residual, "gradient_xi": gradient,
              "initial_xi": initial, "initial_log_diffusivity": objective.prior.decode(initial),
              "initial_state": initial_state}
    record = {"id": index, "status": "converged" if strict else "not_converged",
              "objective": value, "initial_objective": history[0]["objective"],
              "misfit": 0.5 * float(residual @ residual) / objective.variance,
              "prior": 0.5 * float(result.x @ result.x),
              "gradient_inf": gradient_inf, "strictly_converged": strict,
              "optimizer_success": bool(result.success), "optimizer_status": int(result.status),
              "message": str(result.message), "iterations": int(result.nit),
              "optimizer_function_evaluations": int(result.nfev),
              "forward_calls": objective.forward_calls,
              "noise_whitened_residual_rms": float(np.linalg.norm(residual) / objective.sigma / np.sqrt(len(residual))),
              "pde_quality": objective.last_quality, "history": history,
              "solver_counters": {key: value - counters_before[key]
                                  for key, value in objective.solver.counters.items()},
              "wall_seconds": time.perf_counter() - started}
    record["optimizer_history"] = result.history
    record["iteration_diagnostics"] = result.iteration_diagnostics
    record["cg_iterations"] = int(result.cg_iterations)
    record["hessian_products"] = int(result.nhev)
    record["failed_trial_evaluations"] = int(result.failed_trial_evaluations)
    record["rejected_trials"] = int(result.rejected_trials)
    record["negative_curvature_events"] = int(result.negative_curvature_events)
    record["descent_fallbacks"] = int(result.descent_fallbacks)
    record["hessian_failures"] = int(result.hessian_failures)
    return arrays, record


def _summary(root, records, protocol_hash, settings, inputs, generation, new_starts, new_calls):
    finite = [r for r in records if r["status"] != "failed" and np.isfinite(r["objective"])]
    strict = [r for r in finite if r["strictly_converged"]]
    selected = min(strict or finite, key=lambda r: r["objective"]) if finite else None
    minimum = min(finite, key=lambda r: r["objective"]) if finite else None
    report = {
        "protocol_hash": protocol_hash, "kind": "PDE_MAP_fixed_8starts",
        "status": "completed" if len(records) == N_STARTS else "incomplete",
        "completed_starts": len(records), "failed_starts": sum(r["status"] == "failed" for r in records),
        "converged_starts": len(strict), "selected_start": selected["id"] if selected else None,
        "selected_objective": selected["objective"] if selected else None,
        "min_objective_start": minimum["id"] if minimum else None,
        "minimum_endpoint_objective": minimum["objective"] if minimum else None,
        "converged": bool(selected and selected["strictly_converged"]),
        "global_optimum_certified": False, "optimization_settings": settings,
        "inputs": inputs, "starts": records, "new_starts": new_starts,
        "new_optimization_forward_calls": new_calls,
        "completed_attempt_forward_calls": sum(r["forward_calls"] for r in records),
        "completed_attempt_solver_counters": {
            key: sum(r.get("solver_counters", {}).get(key, 0) for r in records)
            for key in ("forward_solves", "tangent_solves", "adjoint_solves",
                        "linear_solves", "factorizations", "newton_iterations")},
        "completed_attempt_hessian_products": sum(r.get("hessian_products", 0) for r in records),
        "recovered_trial_failures": sum(r.get("failed_trial_evaluations", 0) for r in records),
        "new_observation_forward_calls": generation["new_forward_solves"],
        "cost_note": "Committed attempt counts are exact. events.jsonl preserves accepted-iteration snapshots; an interrupted line search may have unrecorded calls after its last snapshot.",
        "map_file": "map.npz" if selected else None,
    }
    if selected:
        arrays = load_npz(root / selected["file"])
        atomic_write_npz(root / "map.npz", selected_start=np.array(selected["id"]),
                         **{key: arrays[key] for key in ("xi", "log_diffusivity", "state",
                                                        "predicted_observations", "observation_residual", "gradient_xi")})
        report["map_sha256"] = file_sha256(root / "map.npz")
    elif len(records) == N_STARTS:
        report["status"] = "no_finite_candidate"
    atomic_write_json(root / "report.json", report)
    return report


def run_optimization(config, data_dir=DEFAULT_DATA_DIR, output_dir=None, *,
                     maxiter=None, gtol=1e-6, max_new_starts=None, progress=True):
    """Generate/reuse one noisy observation set and solve all eight fixed starts."""
    config = configure_inverse(config)
    settings = _settings(config, maxiter, gtol)
    if max_new_starts is not None and (isinstance(max_new_starts, bool)
            or not isinstance(max_new_starts, int) or max_new_starts < 0):
        raise ValueError("max_new_starts must be a nonnegative integer")
    data_dir = Path(data_dir).resolve()
    root = Path(output_dir).resolve() if output_dir is not None else data_dir / OUTPUT_NAME
    if root == data_dir or root in data_dir.parents:
        raise ValueError("Optimization output must be separate from the inverse data root")
    # Committed observations are authenticated as originally produced, without
    # regenerating them when only optimizer description metadata has changed.
    generation = ({"new_forward_solves": 0} if (data_dir / "inverse.json").exists() else
                  run_generation(config, data_dir, stages=["inverse"]))
    frozen_config, data, provenance = load_inverse_data(data_dir)
    if not same_problem_config(frozen_config, config):
        raise ValueError("Inverse observations do not match the resolved experiment")
    solver = make_solver(config)
    prior = GaussianFEMPrior(solver, config)
    if not np.array_equal(data["log_diffusivity"], inclusion_truth(solver.nodes, config)):
        raise ValueError("Inverse truth differs from the fixed annulus/square/background")
    initial_points = build_initial_points(prior, config["seed"])
    H = observation_matrix(solver.nodes, data["observation_coordinates"])
    completed = read_completed_result(root, config, settings, data, initial_points, solver, provenance)
    if completed is not None:
        if progress:
            print("Reusing authenticated completed Newton-CG results; no new PDE solves.", flush=True)
        return completed
    protocol = {
        "schema_version": 1, "kind": "PDE_MAP_fixed_8starts", "config": config,
        "truth_settings": TRUTH_SETTINGS, "optimization_settings": settings,
        "inverse_data": provenance, "solver": solver.metadata(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in
                        ("optimize_risk.py", "data_utility.py", "fem_solver.py")},
    }
    protocol_hash = canonical_hash(protocol)
    if root.exists() and not (root / "protocol.json").exists():
        if any(p.name != ".generation.lock" for p in root.iterdir()):
            raise ValueError("Nonempty optimization output has no matching protocol")
    with _exclusive_lock(root):
        protocol_path = root / "protocol.json"
        envelope = {"protocol_hash": protocol_hash, "protocol": protocol}
        if protocol_path.exists():
            if _read_json(protocol_path) != envelope:
                raise ValueError("Optimization protocol mismatch; use a new output directory")
        else:
            atomic_write_json(protocol_path, envelope)
        inputs = {"observations": _freeze_arrays(root, "observations", data, protocol_hash),
                  "initial_points": _freeze_arrays(root, "initial_points", initial_points, protocol_hash)}
        records = []
        existing = [_load_start(root, i, protocol_hash, prior.dimension, len(solver.nodes)) for i in range(N_STARTS)]
        new_starts = new_calls = 0
        for index, saved in enumerate(existing):
            if saved is not None:
                records.append(saved)
                continue
            if max_new_starts is not None and new_starts >= max_new_starts:
                continue
            objective = MAPObjective(solver, prior, H, data["observations"], float(data["noise_std"]))
            counters_before = solver.counters.copy()
            _append_event(root, event="start", start=index, protocol_hash=protocol_hash)
            path = root / "starts" / f"start_{index:02d}.npz"
            try:
                arrays, record = _optimize_start(objective, initial_points["xi"][index],
                                                 index, settings, root, progress)
                for key, field in (("parameter", "log_diffusivity"), ("state", "state")):
                    denominator = l2_norm_squared(data[field], solver)
                    record[f"relative_{key}_l2_error_to_truth"] = float(np.sqrt(
                        l2_norm_squared(arrays[field] - data[field], solver) / denominator))
                atomic_write_npz(path, **arrays)
                record.update(file=path.relative_to(root).as_posix(), sha256=file_sha256(path))
            except (RuntimeError, ValueError, FloatingPointError) as error:
                record = {"id": index, "status": "failed", "strictly_converged": False,
                          "optimizer_success": False, "forward_calls": objective.forward_calls,
                          "hessian_products": objective.hessian_products,
                          "hessian_linearizations": objective.hessian_linearizations,
                          "solver_counters": {key: value - counters_before[key]
                                              for key, value in solver.counters.items()},
                          "error": type(error).__name__, "message": str(error)}
            record["protocol_hash"] = protocol_hash
            atomic_write_json(path.with_suffix(".json"), record)
            records.append(record)
            new_starts += 1
            new_calls += record["forward_calls"]
            _append_event(root, event="finished", start=index, status=record["status"],
                          forward_calls=record["forward_calls"])
            if progress:
                print(f"Start {index + 1}/{N_STARTS}: {record['status']}; "
                      f"J={record.get('objective')}, {record['message']}", flush=True)
            _summary(root, records, protocol_hash, settings, inputs, generation, new_starts, new_calls)
        return _summary(root, records, protocol_hash, settings, inputs, generation, new_starts, new_calls)

# Surrogate ensemble search and frozen-candidate verification

DEFAULT_DATA = DEFAULT_DATA_DIR
DEFAULT_OUTPUT = DEFAULT_DATA / "optimization_map_x0.25_x0.5_x1_x2_8starts"
LEGACY_DEFAULT_OUTPUT = DEFAULT_DATA / "optimization_map_8starts"
SEEDS = tuple(range(20260920, 20260925))
SCALES = (0.25, 0.5, 1, 2)
LEGACY_FULL_SCALES = (1, 2, 4, 8)
ARMS = ("output", "diol")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _cohort(scales, arms, *, formal):
    """Canonical immutable scope; a formal comparison always includes both arms."""
    scales = normalize_scales(scales)
    _require(len(set(arms)) == len(arms) and set(arms) <= set(ARMS) and bool(arms), "Invalid arms")
    _require(not formal or set(arms) == set(ARMS), "Formal search requires both output and diol arms")
    selected = {"scales": [scale for scale in SUPPORTED_SCALES if scale in scales],
                "arms": [arm for arm in ARMS if arm in arms]}
    groups = [f"x{scale_label(scale)}/{arm}" for scale in selected["scales"] for arm in selected["arms"]]
    return selected, groups


def _group_identity(group):
    """Parse only canonical artifact paths, including the half-budget cohort."""
    scale_path, arm = group.split("/")
    _require(scale_path.startswith("x") and arm in ARMS, "Invalid ensemble group")
    scale = normalize_scale(float(scale_path[1:]))
    _require(scale_path == f"x{scale_label(scale)}", "Noncanonical ensemble scale path")
    return scale, arm


def _default_output(data_dir, scales):
    """Separate current cohorts while preserving the historical full path."""
    scales = tuple(sorted(normalize_scales(scales)))
    suffix = "" if scales == LEGACY_FULL_SCALES else "_" + "_".join(f"x{scale_label(scale)}" for scale in scales)
    return Path(data_dir).resolve() / f"optimization_map{suffix}_8starts"


def _check_formal_budget(training, scale, arm):
    """Bind formal cohorts to their actual equal-forward-label sample counts."""
    base = training.get("training_config", {}).get("base_diol_triples")
    _require(isinstance(base, int) and not isinstance(base, bool) and base == 1024,
             "Formal training requires base_diol_triples=1024")
    triples = scaled_triple_count(base, scale)
    expected = {"training_samples": triples * (3 if arm == "output" else 1),
                "training_forward_labels": 3 * triples}
    for key, count in expected.items():
        value = training.get(key)
        _require(isinstance(value, int) and not isinstance(value, bool) and value == count,
                 f"Formal {arm} x{scale_label(scale)} requires {key}={count}")


def _check_frozen_cohort(protocol, frozen):
    groups = protocol["expected_groups"]
    _require(len(groups) == len(set(groups)) and set(frozen["groups"]) == set(groups),
             "Not all planned ensemble groups were frozen")
    _require(frozen.get("formal_experiment") is protocol.get("formal_experiment"), "Frozen experiment status differs")
    selected = protocol.get("selected_cohort")
    if selected is not None:
        canonical, expected = _cohort(selected["scales"], selected["arms"], formal=protocol["formal_experiment"])
        _require(selected == canonical and groups == expected and frozen.get("selected_cohort") == selected,
                 "Frozen groups differ from the selected cohort")
    elif protocol.get("formal_experiment"):
        # Legacy formal runs froze all four scales. Keep their original hashes.
        _require(set(groups) == {f"x{scale}/{arm}" for scale in LEGACY_FULL_SCALES for arm in ARMS},
                 "Legacy formal freeze must contain all eight ensemble groups")
    _require(set(protocol["members"]) == set(groups), "Checkpoint inventory differs from the frozen cohort")
    for group, members in protocol["members"].items():
        scale, arm = _group_identity(group)
        _require([member["seed"] for member in members] == list(SEEDS), "Every frozen ensemble must contain the five fixed seeds")
        for member in members:
            training = member["protocol"]
            _require(normalize_scale(training.get("scale")) == scale and training.get("arm") == arm
                     and training.get("seed") == member["seed"], "Frozen checkpoint belongs to another ensemble")
            _require(not protocol["formal_experiment"] or training.get("epochs") == 500,
                     "Formal frozen members must have 500 training epochs")
            if protocol["formal_experiment"]:
                _check_formal_budget(training, scale, arm)


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _authenticate(path, digest):
    path = Path(path)
    _require(path.is_file() and file_sha256(path) == digest, f"SHA256 mismatch: {path}")
    return path


def _relative_path(root, filename):
    path = (root / filename).resolve()
    _require(path.is_relative_to(root), "Artifact path escapes the result directory")
    return path


def _risk_multiplier(value):
    _require(not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, np.integer))
             and value in (0, 3), "risk must be 0 or 3")
    return int(value)


def _protocol_risk(protocol):
    """Missing risk in a historical MAP protocol means the unchanged risk=0."""
    risk = _risk_multiplier(protocol.get("risk", 0))
    declared = protocol.get("optimization_settings", {}).get("risk", 0)
    _require(_risk_multiplier(declared) == risk, "Frozen risk settings are inconsistent")
    return risk


def _require_standard_map(protocol):
    _require(_protocol_risk(protocol) == 0,
             "Historical risk-3 results are read-only; standard MAP cannot resume or verify them")


def _member_misfit_spread(misfits):
    """Authenticate historical risk-penalty statistics; not an active objective."""
    values = np.asarray(misfits, dtype=np.float64)
    _require(values.shape == (5,) and np.isfinite(values).all() and np.all(values >= 0),
             "Risk requires five finite nonnegative member misfits")
    # Translation before averaging keeps identical floating-point values
    # exactly equal to zero, including non-binary-representable common values.
    shifted = values - values[0]
    centered = shifted - shifted.mean()
    spread = float(np.linalg.norm(centered) / 2.)
    _require(np.isfinite(spread), "Nonfinite member-misfit sample standard deviation")
    coefficients = centered / (4. * spread) if spread > 0 else np.zeros(5)
    return spread, coefficients


class SurrogateMAPObjective:
    """MAP for mean physical state; apply FE whitening analytically.

    Models are evaluated serially, including second derivatives, so graphs for
    all ensemble members are never held simultaneously. The fixed linear map
    B=A^-1 L is applied by prior.decode; B^T is prior.pullback. No autograd graph
    is expected to pass through SciPy. Exact curvature includes cross-member
    Gauss--Newton terms from the mean observation map.
    """

    def __init__(self, models, prior, observation_matrix, y, noise_std, device="cpu"):
        self.models, self.prior = tuple(models), prior
        _require(bool(self.models), "At least one surrogate model is required")
        self.device = torch.device(device)
        self.H = sparse.csr_matrix(observation_matrix, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.sigma = float(noise_std)
        self.variance = self.sigma * self.sigma
        _require(self.H.shape[1] == prior.dimension and self.H.shape[0] > 0
                 and np.isfinite(self.H.data).all(), "Invalid observation matrix")
        _require(self.y.shape == (self.H.shape[0],) and np.isfinite(self.y).all(), "Invalid observations")
        _require(np.isfinite(self.sigma) and self.sigma > 0 and np.isfinite(self.variance)
                 and self.variance > 0 and np.isfinite(1 / self.variance), "Invalid noise variance")
        self.H_tensor = torch.as_tensor(self.H.toarray(), dtype=torch.float64, device=self.device)
        self.y_tensor = torch.as_tensor(self.y, dtype=torch.float64, device=self.device)
        for model in self.models:
            model.to(self.device).eval()
            for tensor in list(model.parameters()) + list(model.buffers()):
                _require((not tensor.is_floating_point() or tensor.dtype == torch.float64)
                         and (not tensor.is_complex() or tensor.dtype == torch.complex128),
                         "Surrogate MAP requires float64 real and complex128 spectral tensors")
            model.requires_grad_(False)
        self.counters = {"objective_gradient_evaluations": 0, "member_forward_calls": 0,
                         "member_jvp_calls": 0, "member_vjp_calls": 0, "hessian_products": 0}
        self._xi = self._result = None

    def _point(self, xi):
        xi = np.asarray(xi, dtype=np.float64)
        _require(xi.shape == (self.prior.dimension,) and np.isfinite(xi).all(), "Invalid whitened parameter")
        field = self.prior.decode(xi)
        return xi, np.asarray(field, dtype=np.float64)

    def _tensor(self, field, *, requires_grad=False):
        return torch.tensor(field[None], dtype=torch.float64, device=self.device, requires_grad=requires_grad)

    def _forward(self, model, field):
        self.counters["member_forward_calls"] += 1
        output = model(field)
        if output.shape != field.shape or output.dtype != torch.float64 or not torch.isfinite(output).all():
            raise FloatingPointError("Surrogate returned a nonfinite, incorrectly shaped, or non-float64 state")
        return output

    def _observations(self, model, field):
        return self.H_tensor @ self._forward(model, field).reshape(-1)

    @staticmethod
    def _grad(outputs, inputs, **kwargs):
        if not outputs.requires_grad:
            return torch.zeros_like(inputs)
        result = torch.autograd.grad(outputs, inputs, allow_unused=True, **kwargs)[0]
        return torch.zeros_like(inputs) if result is None else result

    def value_and_grad(self, xi):
        xi, field = self._point(xi)
        if self._xi is not None and np.array_equal(xi, self._xi):
            return self._result[0], self._result[1].copy()
        self.counters["objective_gradient_evaluations"] += 1
        count = len(self.models)
        with torch.no_grad():
            tensor = self._tensor(field)
            mean_state = torch.zeros_like(tensor)
            for model in self.models:
                mean_state.add_(self._forward(model, tensor), alpha=1 / count)
            prediction = self.H_tensor @ mean_state.reshape(-1)
            residual = prediction - self.y_tensor
            value = 0.5 * float(residual @ residual) / self.variance + 0.5 * float(xi @ xi)
        field_gradient = torch.zeros_like(tensor)
        for model in self.models:
            variable = self._tensor(field, requires_grad=True)
            observation = self._observations(model, variable)
            field_gradient += self._grad(observation, variable, grad_outputs=residual / (count * self.variance))
            self.counters["member_vjp_calls"] += 1
        gradient = self.prior.pullback(field_gradient.detach().cpu().numpy()[0]) + xi
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise FloatingPointError("Nonfinite surrogate MAP objective or gradient")
        self._xi, self._result = xi.copy(), (value, gradient.copy())
        self.last_field = field.copy()
        self.last_state = mean_state.detach().cpu().numpy()[0].copy()
        self.last_prediction = prediction.detach().cpu().numpy().copy()
        return value, gradient.copy()

    def linearize_hessian(self, xi, *, gauss_newton=False):
        _require(isinstance(gauss_newton, (bool, np.bool_)), "gauss_newton must be boolean")
        self.value_and_grad(xi)
        field = self.last_field.copy()
        residual = torch.tensor(self.last_prediction - self.y, dtype=torch.float64, device=self.device)
        count = len(self.models)

        def product(direction):
            direction, field_direction = self._point(direction)
            self.counters["hessian_products"] += 1
            tangent = self._tensor(field_direction)
            mean_jvp = torch.zeros_like(self.y_tensor)
            # First form the mean Jv. Squaring each member's J independently
            # would omit ensemble cross terms and define the wrong Hessian.
            for model in self.models:
                variable = self._tensor(field, requires_grad=True)
                _, jvp = torch.autograd.functional.jvp(
                    lambda value: self._observations(model, value), variable, tangent,
                    create_graph=False, strict=False)
                mean_jvp.add_(jvp.detach(), alpha=1 / count)
                self.counters["member_jvp_calls"] += 1
            accumulated = torch.zeros_like(tangent)
            for model in self.models:
                variable = self._tensor(field, requires_grad=True)
                observation = self._observations(model, variable)
                if not gauss_newton:
                    weighted_gradient = self._grad(observation, variable,
                        grad_outputs=residual / (count * self.variance), create_graph=True, retain_graph=True)
                    accumulated += self._grad(weighted_gradient, variable,
                        grad_outputs=tangent, retain_graph=True)
                accumulated += self._grad(observation, variable,
                    grad_outputs=mean_jvp / (count * self.variance))
                self.counters["member_vjp_calls"] += 1
            value = self.prior.pullback(accumulated.detach().cpu().numpy()[0]) + direction
            if not np.isfinite(value).all():
                raise FloatingPointError("Nonfinite surrogate MAP Hessian product")
            return value

        return product


def _reference(data_dir, reference_dir):
    config, data, provenance = load_inverse_data(data_dir)
    solver = make_solver(config)
    prior = GaussianFEMPrior(solver, config)
    initial = build_initial_points(prior, config["seed"])
    envelope = _json(reference_dir / "protocol.json")
    settings = envelope["protocol"]["optimization_settings"]
    report = read_completed_result(reference_dir, config, settings, data, initial, solver, provenance)
    _require(report is not None and report["selected_start"] is not None, "A complete authenticated PDE MAP reference is required")
    pde_map = load_npz(reference_dir / report["map_file"])
    H = observation_matrix(solver.nodes, data["observation_coordinates"])
    identity = {"data_dir": str(data_dir), "reference_dir": str(reference_dir), **provenance,
        "pde_report_sha256": file_sha256(reference_dir / "report.json"),
        "pde_protocol_sha256": file_sha256(reference_dir / "protocol.json"),
        "pde_map_sha256": report["map_sha256"],
        "initial_points_sha256": report["inputs"]["initial_points"]["sha256"]}
    return config, data, solver, prior, initial, H, pde_map, identity


def _training_inventory(training_dir, groups, data_dir, smoke):
    # The original source fingerprint remains the scientific dataset identity
    # after materialization, so historical completed checkpoints remain valid.
    _, _, fingerprint = authenticate_dataset(data_dir)
    inventory = {}
    for group in groups:
        scale, arm = _group_identity(group)
        members = []
        for seed in SEEDS:
            root = training_dir / f"x{scale_label(scale)}" / arm / f"seed{seed}"
            metrics, envelope = _json(root / "metrics.json"), _json(root / "protocol.json")
            protocol = envelope["protocol"]
            digest = canonical_hash(protocol)
            _require(envelope.get("protocol_hash") == digest == metrics.get("protocol_hash"), f"Training protocol mismatch: {root}")
            _require(normalize_scale(protocol.get("scale")) == scale and protocol.get("arm") == arm
                     and protocol.get("seed") == seed, f"Wrong member identity: {root}")
            epochs = protocol.get("epochs")
            _require(metrics.get("status") == "complete" and metrics.get("epochs") == epochs
                     and metrics.get("completed_epochs") == epochs and isinstance(epochs, int) and epochs > 0,
                     f"Member training is incomplete: {root}")
            _require(smoke or epochs == 500, f"Formal search requires 500 training epochs: {root}")
            if not smoke:
                _check_formal_budget(protocol, scale, arm)
            _require(protocol.get("dataset_fingerprint") == fingerprint, f"Member trained on different data: {root}")
            _require(metrics.get("best_checkpoint") == "best.pt", f"Unexpected checkpoint name: {root}")
            checkpoint = _authenticate(root / "best.pt", metrics.get("best_checkpoint_sha256"))
            members.append({"seed": seed, "file": str(checkpoint), "sha256": metrics["best_checkpoint_sha256"],
                            "protocol_hash": digest, "protocol": protocol,
                            "metrics_file": str(root / "metrics.json"), "metrics_sha256": file_sha256(root / "metrics.json")})
        inventory[group] = members
    return inventory, fingerprint


def _load_models(members, device):
    from .train_utility import load_checkpoint
    models = []
    for member in members:
        path = _authenticate(member["file"], member["sha256"])
        model, checkpoint = load_checkpoint(path, device=device, dtype=torch.float64)
        _require(checkpoint.get("kind") == "NRD_FNO2d" and checkpoint.get("schema_version") == 1
                 and checkpoint.get("protocol_hash") == member["protocol_hash"]
                 and checkpoint.get("protocol") == member["protocol"], "Checkpoint identity differs from completed training")
        _require(isinstance(checkpoint.get("epoch"), int) and 1 <= checkpoint["epoch"] <= member["protocol"]["epochs"],
                 "Best checkpoint epoch is outside its completed training run")
        models.append(model)
    return models


def _source_hashes():
    paths = {name: Path(__file__).with_name(name) for name in
             ("optimize_risk.py", "data_utility.py", "fem_solver.py", "train_utility.py")}
    paths["src/fno2d.py"] = PROJECT_ROOT / "src/fno2d.py"
    return {name: file_sha256(path) for name, path in paths.items()}


def _surrogate_settings(maxiter, gtol):
    settings = _optimizer_settings(maxiter, gtol)
    settings.update({
            "starts": 8, "ensemble_size": 5, "precision": "float64_real_complex128_spectral",
            "objective": "misfit_of_mean_physical_state_plus_whitened_prior",
            "selection": "strictly_converged_first_then_lowest_surrogate_MAP_objective",
            "hessian": "initial_Gauss_Newton_then_exact_autograd_HVP",
            "ensemble_derivative_execution": "serial_members_with_cross_terms"})
    return settings


def _save_start(root, index, objective, initial, settings, protocol_hash):
    _require_standard_map({"risk": settings.get("risk", 0), "optimization_settings": settings})
    started = time.perf_counter()
    try:
        result = minimize_newton_cg(objective, initial.copy(), maxiter=settings["maxiter"], gtol=settings["gtol"],
                                   **{key: settings[key] for key in NEWTON_CG_DEFAULTS})
        value, gradient = objective.value_and_grad(result.x)
        residual = objective.last_prediction - objective.y
        norm = float(np.linalg.norm(gradient, np.inf))
        strict = bool(result.success and norm <= settings["strict_gradient_inf_threshold"])
        filename = f"starts/start_{index:02d}.npz"
        atomic_write_npz(root / filename, xi=result.x, log_diffusivity=objective.last_field,
            surrogate_state=objective.last_state, predicted_observations=objective.last_prediction,
            observation_residual=residual, gradient_xi=gradient, initial_xi=initial)
        record = {"id": index, "status": "converged" if strict else "not_converged",
            "strictly_converged": strict, "optimizer_success": bool(result.success),
            "objective": value, "misfit": 0.5 * float(residual @ residual) / objective.variance,
            "prior": 0.5 * float(result.x @ result.x), "gradient_inf": norm,
            "iterations": int(result.nit), "message": str(result.message),
            "hessian_products": int(result.nhev), "cg_iterations": int(result.cg_iterations),
            "failed_trial_evaluations": int(result.failed_trial_evaluations),
            "negative_curvature_events": int(result.negative_curvature_events),
            "hessian_failures": int(result.hessian_failures), "descent_fallbacks": int(result.descent_fallbacks),
            "optimizer_history": result.history, "iteration_diagnostics": result.iteration_diagnostics,
            "file": filename, "sha256": file_sha256(root / filename)}
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, ValueError, FloatingPointError) as error:
        record = {"id": index, "status": "failed", "strictly_converged": False,
                  "optimizer_success": False, "error": type(error).__name__, "message": str(error)}
    record.update(protocol_hash=protocol_hash, counters=dict(objective.counters), wall_seconds=time.perf_counter() - started)
    atomic_write_json(root / "starts" / f"start_{index:02d}.json", record)
    return record


def _read_start(root, index, protocol_hash, initial, prior, H, data, settings):
    path = root / "starts" / f"start_{index:02d}.json"
    if not path.exists():
        return None
    record = _json(path)
    _require(record.get("id") == index and record.get("protocol_hash") == protocol_hash
             and record.get("status") in {"failed", "converged", "not_converged"}, "Invalid saved start identity")
    if record["status"] == "failed":
        _require(record.get("strictly_converged") is False and record.get("optimizer_success") is False,
                 "Failed start cannot be converged")
        return record
    _require(record.get("file") == f"starts/start_{index:02d}.npz", "Unexpected start archive path")
    arrays = load_npz(_authenticate(root / record["file"], record["sha256"]))
    n = prior.shape[0]
    shapes = {"xi": (prior.dimension,), "log_diffusivity": (n, n), "surrogate_state": (n, n),
              "predicted_observations": data["observations"].shape, "observation_residual": data["observations"].shape,
              "gradient_xi": (prior.dimension,), "initial_xi": (prior.dimension,)}
    risk = _risk_multiplier(settings.get("risk", 0))
    if risk:
        shapes["member_predicted_observations"] = (5, len(data["observations"]))
    _require(set(arrays) == set(shapes) and all(arrays[key].shape == shape and arrays[key].dtype == np.float64
             and np.isfinite(arrays[key]).all() for key, shape in shapes.items()), "Invalid saved surrogate arrays")
    _require(np.array_equal(arrays["initial_xi"], initial), "Saved start differs from the fixed reference initial point")
    _require(np.allclose(arrays["log_diffusivity"], prior.decode(arrays["xi"]), rtol=1e-11, atol=1e-12), "Whitened parameter/field mismatch")
    prediction = H @ arrays["surrogate_state"].ravel()
    residual = prediction - data["observations"]
    sigma = float(data["noise_std"])
    misfit, penalty = 0.5 * float(residual @ residual) / sigma**2, 0.5 * float(arrays["xi"] @ arrays["xi"])
    _require(np.allclose(prediction, arrays["predicted_observations"], rtol=1e-11, atol=1e-12)
             and np.allclose(residual, arrays["observation_residual"], rtol=1e-11, atol=1e-12), "Saved observation mismatch")
    risk_penalty = 0.
    if risk:
        member_predictions = arrays["member_predicted_observations"]
        member_misfits = .5 * np.square(member_predictions - data["observations"]).sum(axis=1) / sigma**2
        spread, _ = _member_misfit_spread(member_misfits)
        risk_penalty = risk * spread
        _require(record.get("risk") == risk
                 and np.allclose(member_predictions.mean(axis=0), prediction, rtol=1e-11, atol=1e-12)
                 and np.allclose(record.get("member_misfits"), member_misfits, rtol=1e-11, atol=1e-12),
                 "Saved member misfits differ from the frozen risk inputs")
        for key, expected in (("member_misfit_std", spread), ("risk_penalty", risk_penalty), ("map_objective", misfit + penalty)):
            _require(np.isclose(record.get(key), expected, rtol=1e-11, atol=1e-12), f"Saved {key} disagrees with arrays")
    for key, expected in (("objective", misfit + penalty + risk_penalty), ("misfit", misfit), ("prior", penalty),
                          ("gradient_inf", np.linalg.norm(arrays["gradient_xi"], np.inf))):
        _require(np.isclose(record[key], expected, rtol=1e-11, atol=1e-12), f"Saved {key} disagrees with arrays")
    _require(isinstance(record.get("optimizer_success"), bool), "Invalid optimizer success flag")
    strict = record["optimizer_success"] and record["gradient_inf"] <= settings["strict_gradient_inf_threshold"]
    _require(record.get("strictly_converged") is strict and (record["status"] == "converged") == strict,
             "Saved convergence metadata disagrees with its gradient")
    return record


def _group_report(root, records, protocol_hash, group, settings):
    finite = [record for record in records if record["status"] != "failed"]
    strict = [record for record in finite if record["strictly_converged"]]
    selected = min(strict or finite, key=lambda record: record["objective"]) if finite else None
    report = {"kind": "surrogate_MAP_fixed_8starts", "group": group, "protocol_hash": protocol_hash,
              "status": "complete" if len(records) == 8 else "partial", "starts": records,
              "completed_starts": len(records), "converged_starts": len(strict), "failed_starts": len(records) - len(finite),
              "selected_start": selected["id"] if selected else None,
              "selected_objective": selected["objective"] if selected else None,
              "converged": bool(strict), "global_optimum_certified": False, "optimization_settings": settings}
    report["cost_note"] = "Per-start counters cover committed attempts; interrupted uncommitted searches are not included."
    if selected:
        arrays = load_npz(root / selected["file"])
        atomic_write_npz(root / "map.npz", selected_start=np.asarray(selected["id"], dtype=np.int64),
                         **{key: value for key, value in arrays.items() if key != "initial_xi"})
        report.update(map_file="map.npz", map_sha256=file_sha256(root / "map.npz"))
    atomic_write_json(root / "report.json", report)
    return report


def _freeze(root, protocol, protocol_hash, initial, prior, H, data):
    entries = {}
    for group in protocol["expected_groups"]:
        directory = root / group
        path = directory / "report.json"
        if not path.exists() or _json(path).get("completed_starts") != 8:
            return None
        report = _json(path)
        records = [_read_start(directory, index, protocol_hash, initial["xi"][index], prior, H, data,
                               protocol["optimization_settings"]) for index in range(8)]
        _require(all(record is not None for record in records) and report["starts"] == records,
                 "Group report differs from terminal start records")
        finite = [record for record in records if record["status"] != "failed"]
        strict = [record for record in finite if record["strictly_converged"]]
        selected = min(strict or finite, key=lambda record: record["objective"]) if finite else None
        _require(report.get("selected_start") == (selected["id"] if selected else None)
                 and report.get("selected_objective") == (selected["objective"] if selected else None)
                 and report.get("converged") == bool(strict), "Group selection differs from frozen surrogate-only rule")
        files = {f"{group}/report.json": file_sha256(path)}
        for record in report["starts"]:
            filename = f"{group}/starts/start_{record['id']:02d}.json"
            files[filename] = file_sha256(root / filename)
            if record["status"] != "failed":
                files[f"{group}/{record['file']}"] = record["sha256"]
        if report.get("map_file"):
            _require(report["map_file"] == "map.npz" and selected is not None, "Invalid selected map path")
            saved_map = load_npz(_authenticate(directory / "map.npz", report["map_sha256"]))
            endpoint = load_npz(directory / selected["file"])
            expected_map = {key: value for key, value in endpoint.items() if key != "initial_xi"}
            expected_map["selected_start"] = np.asarray(selected["id"], dtype=np.int64)
            _require(set(saved_map) == set(expected_map) and all(np.array_equal(saved_map[key], value)
                     for key, value in expected_map.items()), "Selected map differs from its endpoint")
            files[f"{group}/{report['map_file']}"] = report["map_sha256"]
        entries[group] = {"selected_start": report["selected_start"], "selected_objective": report["selected_objective"],
                          "converged": report["converged"], "files": files,
                          "map_file": f"{group}/map.npz" if report.get("map_file") else None}
    frozen = {"schema_version": 1, "kind": "all_surrogate_candidates_frozen", "protocol_hash": protocol_hash,
              "formal_experiment": protocol["formal_experiment"], "groups": entries,
              "pde_evaluations_during_search": 0, "selection_uses_true_PDE": False}
    if "selected_cohort" in protocol:
        frozen["selected_cohort"] = protocol["selected_cohort"]
    if "risk" in protocol:
        frozen["risk"] = _protocol_risk(protocol)
    atomic_write_json(root / "all_candidates_frozen.json", {"freeze": frozen, "freeze_hash": canonical_hash(frozen)})
    return frozen


def _read_freeze(root):
    envelope, freeze_envelope = _json(root / "protocol.json"), _json(root / "all_candidates_frozen.json")
    protocol, frozen = envelope["protocol"], freeze_envelope["freeze"]
    digest = canonical_hash(protocol)
    _require(envelope.get("protocol_hash") == digest == frozen.get("protocol_hash")
             and freeze_envelope.get("freeze_hash") == canonical_hash(frozen), "Invalid frozen protocol or candidate manifest")
    _check_frozen_cohort(protocol, frozen)
    _require(_risk_multiplier(frozen.get("risk", 0)) == _protocol_risk(protocol),
             "Frozen candidate risk differs from its search protocol")
    for entry in frozen["groups"].values():
        for filename, fingerprint in entry["files"].items():
            _authenticate(_relative_path(root, filename), fingerprint)
    for members in protocol["members"].values():
        for member in members:
            _authenticate(member["file"], member["sha256"])
            _authenticate(member["metrics_file"], member["metrics_sha256"])
    return protocol, frozen, freeze_envelope["freeze_hash"]


def read_frozen_candidates(output_dir=DEFAULT_OUTPUT):
    """Authenticate all frozen search artifacts without running models or PDEs."""
    return _read_freeze(Path(output_dir).resolve())


def read_true_validation(output_dir=DEFAULT_OUTPUT):
    """Authenticate a finished true-PDE verification for evaluation/plotting."""
    root = Path(output_dir).resolve()
    protocol, frozen, freeze_hash = _read_freeze(root)
    validation = root / "true_validation"
    envelope, report = _json(validation / "protocol.json"), _json(validation / "report.json")
    check_protocol = envelope["protocol"]
    _require(_risk_multiplier(check_protocol.get("risk", 0)) == _protocol_risk(protocol),
             "True validation risk differs from the frozen search")
    digest = canonical_hash(check_protocol)
    _require(envelope.get("protocol_hash") == digest == report.get("protocol_hash")
             and check_protocol.get("freeze_hash") == freeze_hash == report.get("freeze_hash")
             and check_protocol.get("reference") == protocol["reference"], "True validation is not bound to the frozen candidates")
    _require(report.get("status") == "complete" and report.get("selection_changed") is False
             and set(report["groups"]) == set(frozen["groups"]), "True validation is incomplete or changed selections")
    for group, record in report["groups"].items():
        directory = validation / group
        _require(_json(directory / "metrics.json") == record and record.get("protocol_hash") == digest
                 and record.get("selected_start") == frozen["groups"][group]["selected_start"]
                 and record.get("selection_changed") is False, "True validation record differs from its frozen selection")
        _require(record.get("status") in {"verified", "PDE_verification_failed", "no_finite_surrogate_candidate"},
                 "Unknown true validation status")
        if record["status"] == "verified":
            _require(record.get("file") == "pde_check.npz", "Unexpected PDE validation archive")
            checked = load_npz(_authenticate(directory / record["file"], record["sha256"]))
            candidate = load_npz(_relative_path(root, frozen["groups"][group]["map_file"]))
            _require(np.array_equal(checked["xi"], candidate["xi"])
                     and np.array_equal(checked["log_diffusivity"], candidate["log_diffusivity"]),
                     "PDE verification evaluated a different candidate")
    return report


def search(data_dir=DEFAULT_DATA, output_dir=None, *, training_dir=None, reference_dir=None,
           scales=SCALES, arms=ARMS, device="cpu", maxiter=300, gtol=1e-6, allow_incomplete_training=False,
           max_new_starts=None, progress=True):
    smoke = bool(allow_incomplete_training)
    selected_cohort, expected = _cohort(scales, arms, formal=not smoke)
    data_dir = Path(data_dir).resolve()
    root = Path(output_dir).resolve() if output_dir is not None else _default_output(data_dir, selected_cohort["scales"])
    training_dir = Path(training_dir).resolve() if training_dir else data_dir / "training"
    reference_dir = Path(reference_dir).resolve() if reference_dir else data_dir / "optimize_risk_newton_cg_8starts"
    _require(root != data_dir and root not in data_dir.parents and root != reference_dir,
             "Search output must be separate from inverse/reference inputs")
    if (root / "protocol.json").exists():
        _require_standard_map(_json(root / "protocol.json")["protocol"])
    if max_new_starts is not None:
        _require(isinstance(max_new_starts, int) and not isinstance(max_new_starts, bool) and max_new_starts >= 0,
                 "max_new_starts must be nonnegative integer")
    _require(not smoke or (output_dir is not None and root not in
             {DEFAULT_OUTPUT.resolve(), LEGACY_DEFAULT_OUTPUT.resolve()}),
             "Smoke searches require a separate explicit output directory")
    config, data, solver, prior, initial, H, _, identity = _reference(data_dir, reference_dir)
    members, fingerprint = _training_inventory(training_dir, expected, data_dir, smoke)
    settings = _surrogate_settings(maxiter, gtol)
    protocol = {"schema_version": 1, "kind": "NRD_surrogate_MAP_ensembles", "config": config,
                "formal_experiment": not smoke, "selected_cohort": selected_cohort, "risk": 0,
                "expected_groups": expected, "members": members,
                "dataset_fingerprint": fingerprint, "reference": identity, "optimization_settings": settings,
                "device": str(torch.device(device)), "source_sha256": _source_hashes(),
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__}}
    digest = canonical_hash(protocol)
    if root.exists() and not (root / "protocol.json").exists():
        _require(not any(root.iterdir()), "Nonempty output has no surrogate protocol")
    new_starts = 0
    with _exclusive_lock(root):
        if (root / "all_candidates_frozen.json").exists():
            saved, _, _ = _read_freeze(root)
            _require_standard_map(saved)
            for key in ("config", "formal_experiment", "expected_groups", "members", "dataset_fingerprint", "reference", "optimization_settings"):
                _require(saved.get(key) == protocol[key], f"Completed search {key} differs from the requested cohort")
            # A complete historical run is read-only: today's device/source
            # versions must not be substituted into its frozen provenance.
            return {"status": "frozen", "new_starts": 0, "output_dir": str(root), "pde_forward_solves": 0,
                    "formal_experiment": saved["formal_experiment"], "selected_cohort": selected_cohort, "risk": 0}
        envelope = {"protocol": protocol, "protocol_hash": digest}
        if (root / "protocol.json").exists():
            _require(_json(root / "protocol.json") == envelope, "Search protocol changed; use a new output directory")
        else:
            atomic_write_json(root / "protocol.json", envelope)
        for group in expected:
            directory = root / group
            records = [_read_start(directory, index, digest, initial["xi"][index], prior, H, data, settings) for index in range(8)]
            pending = [index for index, record in enumerate(records) if record is None]
            if max_new_starts is not None:
                pending = pending[:max(0, max_new_starts - new_starts)]
            if pending:
                models = _load_models(members[group], device)
                try:
                    for index in pending:
                        objective = SurrogateMAPObjective(models, prior, H, data["observations"], float(data["noise_std"]), device)
                        records[index] = _save_start(directory, index, objective, initial["xi"][index], settings, digest)
                        new_starts += 1
                        _group_report(directory, [record for record in records if record is not None], digest, group, settings)
                        if progress:
                            print(f"Surrogate MAP {group} start {index}: {records[index]['status']}, J={records[index].get('objective')}", flush=True)
                        del objective
                finally:
                    del models
                    gc.collect()
                    if torch.device(device).type == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
            elif all(record is not None for record in records):
                _group_report(directory, records, digest, group, settings)
        _require(solver.counters["forward_solves"] == 0, "Search unexpectedly used the PDE solver")
        frozen = _freeze(root, protocol, digest, initial, prior, H, data)
    return {"status": "frozen" if frozen else "partial", "new_starts": new_starts,
            "output_dir": str(root), "pde_forward_solves": 0, "formal_experiment": not smoke,
            "selected_cohort": selected_cohort, "risk": 0}


def _relative_error(value, reference, solver=None):
    if solver is None:
        numerator, denominator = float(np.linalg.norm(value - reference)), float(np.linalg.norm(reference))
    else:
        numerator = np.sqrt(l2_norm_squared(value - reference, solver))
        denominator = np.sqrt(l2_norm_squared(reference, solver))
    return float(numerator / denominator) if denominator > 0 else None


def verify(output_dir=None, *, progress=True):
    root = Path(output_dir).resolve() if output_dir is not None else _default_output(DEFAULT_DATA, SCALES)
    protocol, frozen, freeze_hash = _read_freeze(root)
    _require_standard_map(protocol)
    reference = protocol["reference"]
    config, data, solver, prior, _, H, pde_map, identity = _reference(Path(reference["data_dir"]), Path(reference["reference_dir"]))
    _require(identity == reference, "Reference observations, initial points, or PDE MAP changed after search")
    validation = root / "true_validation"
    if (validation / "report.json").exists():
        return read_true_validation(root)
    validation_protocol = {"freeze_hash": freeze_hash, "reference": identity, "source_sha256": _source_hashes(),
                           "selection_is_immutable": True, "formal_experiment": protocol["formal_experiment"], "risk": 0}
    validation_digest = canonical_hash(validation_protocol)
    records = {}
    with _exclusive_lock(root):
        path = validation / "protocol.json"
        envelope = {"protocol": validation_protocol, "protocol_hash": validation_digest}
        if path.exists():
            _require(_json(path) == envelope, "True validation protocol changed; preserve the previous verification")
        else:
            atomic_write_json(path, envelope)
        for group, selected in frozen["groups"].items():
            directory = validation / group
            commit_path = directory / "metrics.json"
            if commit_path.exists():
                record = _json(commit_path)
                _require(record.get("protocol_hash") == validation_digest and record.get("group") == group,
                         "Invalid existing true validation record")
                if record.get("file"):
                    _authenticate(directory / record["file"], record["sha256"])
                records[group] = record
                continue
            record = {"group": group, "protocol_hash": validation_digest, "risk": 0,
                      "selected_start": selected["selected_start"], "selection_changed": False}
            if selected["map_file"] is None:
                record.update(status="no_finite_surrogate_candidate", forward_solves=0)
            else:
                candidate = load_npz(_relative_path(root, selected["map_file"]))
                _require(np.allclose(candidate["log_diffusivity"], prior.decode(candidate["xi"]),
                                    rtol=1e-11, atol=1e-12), "Frozen candidate field differs from xi")
                objective = MAPObjective(solver, prior, H, data["observations"], float(data["noise_std"]))
                before = solver.counters.copy()
                try:
                    value, gradient = objective.value_and_grad(candidate["xi"])
                    residual = H @ objective.last_state.ravel() - data["observations"]
                    prediction = residual + data["observations"]
                    penalty = 0.5 * float(candidate["xi"] @ candidate["xi"])
                    reference_residual = H @ pde_map["state"].ravel() - data["observations"]
                    reference_value = 0.5 * float(reference_residual @ reference_residual) / objective.variance + 0.5 * float(pde_map["xi"] @ pde_map["xi"])
                    record.update(status="verified", true_objective=value, true_misfit=value - penalty, prior=penalty,
                        surrogate_objective=selected["selected_objective"], true_objective_minus_PDE_MAP=value - reference_value,
                        true_gradient_inf=float(np.linalg.norm(gradient, np.inf)),
                        noise_whitened_residual_rms=float(np.linalg.norm(residual) / objective.sigma / np.sqrt(len(residual))),
                        relative_parameter_l2_to_PDE_MAP=_relative_error(candidate["log_diffusivity"], pde_map["log_diffusivity"], solver),
                        relative_parameter_l2_to_truth=_relative_error(candidate["log_diffusivity"], data["log_diffusivity"], solver),
                        relative_state_l2_to_truth=_relative_error(objective.last_state, data["state"], solver),
                        relative_surrogate_state_l2_error=_relative_error(candidate["surrogate_state"], objective.last_state, solver),
                        relative_surrogate_sensor_error=_relative_error(candidate["predicted_observations"], prediction),
                        relative_sensor_error_to_clean_truth=_relative_error(prediction, data["clean_observations"]),
                        relative_gradient_xi_error=_relative_error(candidate["gradient_xi"], gradient),
                        pde_quality=objective.last_quality)
                    atomic_write_npz(directory / "pde_check.npz", xi=candidate["xi"], log_diffusivity=objective.last_field,
                                     state=objective.last_state, predicted_observations=prediction,
                                     observation_residual=residual, gradient_xi=gradient)
                    record.update(file="pde_check.npz", sha256=file_sha256(directory / "pde_check.npz"))
                except (RuntimeError, ValueError, FloatingPointError) as error:
                    record.update(status="PDE_verification_failed", error=type(error).__name__, message=str(error))
                record["forward_solves"] = objective.forward_calls
                record["solver_counters"] = {key: value - before[key] for key, value in solver.counters.items()}
            atomic_write_json(commit_path, record)
            records[group] = record
            if progress:
                print(f"True PDE validation {group}: {record['status']}", flush=True)
        report = {"protocol_hash": validation_digest, "freeze_hash": freeze_hash,
                  "formal_experiment": protocol["formal_experiment"], "groups": records, "risk": 0,
                  "status": "complete", "selection_changed": False,
                  "verified_groups": sum(record["status"] == "verified" for record in records.values()),
                  "total_forward_solves": sum(record["forward_solves"] for record in records.values()),
                  "cost_note": "Counts cover committed per-group verifications; a process interruption before commit may cause extra work on retry."}
        atomic_write_json(validation / "report.json", report)
    return report


MEMBER_SCALES = (1,)
DEFAULT_MEMBER_OUTPUT = DEFAULT_DATA / "optimization_map_members_x1_8starts"


def _member_output(data_dir, scales):
    cohort = "_".join(f"x{scale_label(scale)}" for scale in sorted(normalize_scales(scales)))
    return Path(data_dir).resolve() / f"optimization_map_members_{cohort}_8starts"


def _member_settings(maxiter, gtol):
    settings = _surrogate_settings(maxiter, gtol)
    settings.update(ensemble_size=1, objective="single_member_MAP_misfit_plus_whitened_prior",
                    selection="strictly_converged_first_then_lowest_single_member_MAP_objective",
                    ensemble_derivative_execution="single_member")
    return settings


def _member_ensemble_reference(ensemble_dir, expected_groups, reference, members, fingerprint):
    """Authenticate the existing mean-prediction MAP comparison, without work."""
    root = Path(ensemble_dir).resolve()
    protocol, frozen, digest = read_frozen_candidates(root)
    validation = read_true_validation(root)
    _require(_protocol_risk(protocol) == 0, "Memberwise comparison requires the original risk-0 ensemble reference")
    _require(protocol["reference"] == reference and protocol["dataset_fingerprint"] == fingerprint,
             "Ensemble comparison uses different observations, initial points, PDE reference, or training data")
    groups = {}
    for group in expected_groups:
        _require(group in frozen["groups"] and protocol["members"].get(group) == members[group],
                 "Ensemble comparison does not use these five frozen checkpoints")
        record = validation["groups"][group]
        _require(record["status"] == "verified", "The ensemble comparison must have a completed true-PDE verification")
        groups[group] = {key: record[key] for key in
                         ("true_objective", "true_objective_minus_PDE_MAP", "relative_parameter_l2_to_PDE_MAP")}
        _require(all(np.isfinite(value) for value in groups[group].values()), "Invalid ensemble comparison metrics")
    return {"directory": str(root), "protocol_sha256": file_sha256(root / "protocol.json"),
            "freeze_sha256": file_sha256(root / "all_candidates_frozen.json"), "freeze_hash": digest,
            "validation_protocol_sha256": file_sha256(root / "true_validation/protocol.json"),
            "validation_report_sha256": file_sha256(root / "true_validation/report.json"), "groups": groups}


def _member_write_once_json(path, value):
    if path.exists():
        _require(_json(path) == value, f"Conflicting committed member artifact: {path}")
    else:
        atomic_write_json(path, value)


def _member_collect_candidates(root, protocol, digest, initial, prior, H, data):
    """Require all eight terminal starts for every one of the five members."""
    groups = {}
    for group in protocol["expected_groups"]:
        selected_members = []
        for training in protocol["members"][group]:
            seed = training["seed"]
            prefix = f"{group}/seed{seed}"
            directory = root / prefix
            path = directory / "report.json"
            records = [_read_start(directory, index, digest, initial["xi"][index], prior, H, data,
                                   protocol["optimization_settings"]) for index in range(8)]
            if not path.exists() or any(record is None for record in records):
                return None
            report = _json(path)
            _require(report.get("protocol_hash") == digest and report.get("group") == prefix
                     and report.get("completed_starts") == 8 and report.get("starts") == records,
                     "Member report differs from its eight terminal starts")
            finite = [record for record in records if record["status"] != "failed"]
            strict = [record for record in finite if record["strictly_converged"]]
            selected = min(strict or finite, key=lambda record: record["objective"]) if finite else None
            _require(report.get("selected_start") == (selected["id"] if selected else None)
                     and report.get("selected_objective") == (selected["objective"] if selected else None)
                     and report.get("converged") == bool(strict), "Member selection differs from its frozen surrogate-only rule")
            files = {f"{prefix}/report.json": file_sha256(path)}
            for record in records:
                relative = f"{prefix}/starts/start_{record['id']:02d}.json"
                files[relative] = file_sha256(root / relative)
                if record["status"] != "failed":
                    files[f"{prefix}/{record['file']}"] = record["sha256"]
            map_file = None
            if selected:
                _require(report.get("map_file") == "map.npz", "Invalid member MAP path")
                saved = load_npz(_authenticate(directory / "map.npz", report.get("map_sha256")))
                endpoint = load_npz(directory / selected["file"])
                expected = {key: value for key, value in endpoint.items() if key != "initial_xi"}
                expected["selected_start"] = np.asarray(selected["id"], dtype=np.int64)
                _equal_arrays(saved, expected, "the selected single-member endpoint")
                map_file = f"{prefix}/map.npz"
                files[map_file] = report["map_sha256"]
            else:
                _require(report.get("map_file") is None, "A failed member cannot supply a MAP")
            selected_members.append({"seed": seed, "selected_start": report["selected_start"],
                                     "selected_objective": report["selected_objective"], "converged": bool(strict),
                                     "completed_starts": 8, "failed_starts": 8 - len(finite),
                                     "map_file": map_file, "files": files})
        groups[group] = {"members": selected_members}
    return {"schema_version": 1, "kind": "all_single_member_candidates_frozen", "protocol_hash": digest,
            "risk": 0, "groups": groups, "pde_evaluations_during_search": 0,
            "selection_uses_true_PDE": False, "formal_experiment": protocol["formal_experiment"]}


def _member_mean_arrays(root, members, prior):
    _require(len(members) == 5 and [member["seed"] for member in members] == list(SEEDS),
             "A member mean requires the five fixed seeds in order")
    if any(member["map_file"] is None for member in members):
        return None
    maps = [load_npz(_relative_path(root, member["map_file"])) for member in members]
    selected_xi = np.stack([value["xi"] for value in maps])
    selected_fields = np.stack([value["log_diffusivity"] for value in maps])
    xi, field = selected_xi.mean(axis=0), selected_fields.mean(axis=0)
    _require(np.allclose(prior.decode(xi), field, rtol=1e-11, atol=1e-12),
             "Whitening of the mean xi differs from the arithmetic mean log-diffusivity")
    return {"xi": xi, "log_diffusivity": field, "selected_xi": selected_xi,
            "selected_log_diffusivity": selected_fields, "seeds": np.asarray(SEEDS, dtype=np.int64),
            "selected_starts": np.asarray([member["selected_start"] for member in members], dtype=np.int64)}


def _member_finish_means(root, protocol, candidates, candidate_hash, prior):
    """Called only after the global candidate manifest has been committed."""
    envelope = _json(root / "all_member_candidates_frozen.json")
    _require(envelope == {"freeze": candidates, "freeze_hash": candidate_hash},
             "All member candidates must be frozen before forming any mean")
    groups = {}
    for group, entry in candidates["groups"].items():
        members = entry["members"]
        arrays = _member_mean_arrays(root, members, prior)
        result = {"members": members, "all_members_converged": all(member["converged"] for member in members),
                  "status": "complete_five_member_mean" if arrays is not None else "no_complete_five_member_mean",
                  "mean_map_file": None, "mean_map_sha256": None}
        if arrays is not None:
            relative = f"{group}/mean_map.npz"
            path = root / relative
            if path.exists():
                _equal_arrays(load_npz(path), arrays, "the arithmetic mean of the five frozen selected parameters")
            else:
                atomic_write_npz(path, **arrays)
            commit = {"protocol_hash": candidates["protocol_hash"], "candidate_freeze_hash": candidate_hash,
                      "group": group, "file": relative, "sha256": file_sha256(path), "members": members,
                      "member_count": 5, "aggregation": "arithmetic_mean_of_selected_log_diffusivity_and_xi",
                      "all_members_converged": result["all_members_converged"]}
            commit_relative = f"{group}/mean_map.json"
            _member_write_once_json(root / commit_relative, commit)
            result.update(mean_map_file=relative, mean_map_sha256=commit["sha256"],
                          mean_commit_file=commit_relative, mean_commit_sha256=file_sha256(root / commit_relative))
        groups[group] = result
    frozen = {"schema_version": 1, "kind": "all_member_parameter_means_frozen", "risk": 0,
              "protocol_hash": candidates["protocol_hash"], "candidate_freeze_hash": candidate_hash,
              "formal_experiment": protocol["formal_experiment"], "groups": groups,
              "mean_reoptimized": False, "selection_uses_true_PDE": False}
    _member_write_once_json(root / "all_member_means_frozen.json", {"freeze": frozen, "freeze_hash": canonical_hash(frozen)})
    return frozen


def _member_read_protocol(root):
    envelope = _json(root / "protocol.json")
    protocol, digest = envelope["protocol"], envelope["protocol_hash"]
    _require(digest == canonical_hash(protocol) and protocol.get("kind") == "NRD_memberwise_MAP"
             and protocol.get("risk") == 0, "Invalid memberwise optimization protocol")
    cohort, expected = _cohort(protocol["selected_cohort"]["scales"], protocol["selected_cohort"]["arms"],
                               formal=protocol["formal_experiment"])
    _require(cohort == protocol["selected_cohort"] and expected == protocol["expected_groups"]
             and set(protocol["members"]) == set(expected), "Invalid memberwise cohort")
    for group, members in protocol["members"].items():
        _require([member["seed"] for member in members] == list(SEEDS), "Memberwise optimization requires all five fixed seeds")
        for member in members:
            _authenticate(member["file"], member["sha256"])
            _authenticate(member["metrics_file"], member["metrics_sha256"])
    identity = protocol["reference"]
    context = _reference(Path(identity["data_dir"]), Path(identity["reference_dir"]))
    _require(context[-1] == identity and context[0] == protocol["config"], "Memberwise PDE inputs changed")
    baseline = _member_ensemble_reference(protocol["ensemble_reference"]["directory"], expected, identity,
                                          protocol["members"], protocol["dataset_fingerprint"])
    _require(baseline == protocol["ensemble_reference"], "Memberwise ensemble comparison changed")
    return protocol, digest, context


def read_frozen_member_candidates(output_dir=DEFAULT_MEMBER_OUTPUT):
    """Authenticate all 80 terminal starts and both means without model/PDE calls."""
    root = Path(output_dir).resolve()
    _require((root / "all_member_candidates_frozen.json").is_file()
             and (root / "all_member_means_frozen.json").is_file(),
             "All member candidates and means must be globally frozen before verification")
    protocol, digest, context = _member_read_protocol(root)
    _, data, _, prior, initial, H, _, _ = context
    candidate_envelope = _json(root / "all_member_candidates_frozen.json")
    candidates, candidate_hash = candidate_envelope["freeze"], candidate_envelope["freeze_hash"]
    _require(candidate_hash == canonical_hash(candidates)
             and candidates == _member_collect_candidates(root, protocol, digest, initial, prior, H, data),
             "Member candidate freeze differs from the terminal records")
    envelope = _json(root / "all_member_means_frozen.json")
    frozen, freeze_hash = envelope["freeze"], envelope["freeze_hash"]
    _require(freeze_hash == canonical_hash(frozen) and frozen.get("protocol_hash") == digest
             and frozen.get("candidate_freeze_hash") == candidate_hash and frozen.get("risk") == 0
             and frozen.get("mean_reoptimized") is False and frozen.get("selection_uses_true_PDE") is False
             and set(frozen["groups"]) == set(candidates["groups"]), "Invalid member parameter-mean freeze")
    for group, entry in frozen["groups"].items():
        members = candidates["groups"][group]["members"]
        _require(entry["members"] == members and entry["all_members_converged"] == all(member["converged"] for member in members),
                 "Mean member identity or convergence differs from selected endpoints")
        expected = _member_mean_arrays(root, members, prior)
        if expected is None:
            _require(entry["status"] == "no_complete_five_member_mean" and entry["mean_map_file"] is None
                     and entry["mean_map_sha256"] is None, "A missing member cannot produce a five-member mean")
            continue
        _require(entry["status"] == "complete_five_member_mean" and entry["mean_map_file"] == f"{group}/mean_map.npz"
                 and entry["mean_commit_file"] == f"{group}/mean_map.json", "Invalid member mean path")
        path = _authenticate(_relative_path(root, entry["mean_map_file"]), entry["mean_map_sha256"])
        _equal_arrays(load_npz(path), expected, "the arithmetic mean of five selected parameter fields")
        commit = _json(_authenticate(_relative_path(root, entry["mean_commit_file"]), entry["mean_commit_sha256"]))
        _require(commit["protocol_hash"] == digest and commit["candidate_freeze_hash"] == candidate_hash
                 and commit["file"] == entry["mean_map_file"] and commit["sha256"] == entry["mean_map_sha256"]
                 and commit["members"] == members and commit["member_count"] == 5,
                 "Mean commit differs from globally frozen member selections")
    return protocol, frozen, freeze_hash


def search_members(data_dir=DEFAULT_DATA, output_dir=None, *, training_dir=None, reference_dir=None,
                   ensemble_dir=None, scales=MEMBER_SCALES, arms=ARMS, device="cpu", maxiter=300,
                   gtol=1e-6, max_new_starts=None, allow_incomplete_training=False, progress=True):
    """Independently optimize each network, then average five selected fields."""
    smoke = bool(allow_incomplete_training)
    cohort, groups = _cohort(scales, arms, formal=not smoke)
    data_dir = Path(data_dir).resolve()
    root = Path(output_dir).resolve() if output_dir is not None else _member_output(data_dir, cohort["scales"])
    training_dir = Path(training_dir).resolve() if training_dir else data_dir / "training"
    reference_dir = Path(reference_dir).resolve() if reference_dir else data_dir / OUTPUT_NAME
    ensemble_dir = Path(ensemble_dir).resolve() if ensemble_dir else _default_output(data_dir, cohort["scales"])
    _require(root not in {data_dir, reference_dir, ensemble_dir, training_dir}
             and root not in data_dir.parents, "Memberwise output must be separate from all inputs")
    _require(not smoke or (output_dir is not None and root != DEFAULT_MEMBER_OUTPUT.resolve()),
             "Smoke member searches require a separate explicit output directory")
    if max_new_starts is not None:
        _require(isinstance(max_new_starts, int) and not isinstance(max_new_starts, bool) and max_new_starts >= 0,
                 "max_new_starts must be a nonnegative integer")
    settings = _member_settings(maxiter, gtol)
    config, data, solver, prior, initial, H, _, identity = _reference(data_dir, reference_dir)
    members, fingerprint = _training_inventory(training_dir, groups, data_dir, smoke)
    baseline = _member_ensemble_reference(ensemble_dir, groups, identity, members, fingerprint)
    protocol = {"schema_version": 1, "kind": "NRD_memberwise_MAP", "risk": 0, "config": config,
                "formal_experiment": not smoke, "selected_cohort": cohort, "expected_groups": groups,
                "members": members, "dataset_fingerprint": fingerprint, "reference": identity,
                "ensemble_reference": baseline, "optimization_settings": settings,
                "aggregation": "after_all_requested_member_starts_freeze_average_five_selected_log_diffusivity_fields_and_xi",
                "device": str(torch.device(device)), "source_sha256": _source_hashes(),
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__}}
    digest = canonical_hash(protocol)
    if (root / "all_member_means_frozen.json").exists():
        saved, frozen, _ = read_frozen_member_candidates(root)
        for key in ("kind", "risk", "config", "formal_experiment", "selected_cohort", "expected_groups", "members",
                    "dataset_fingerprint", "reference", "ensemble_reference", "optimization_settings", "aggregation"):
            _require(saved.get(key) == protocol[key], f"Completed member search {key} differs from this request")
        return {"status": "frozen", "output_dir": str(root), "new_starts": 0,
                "completed_starts": 40 * len(groups), "total_starts": 40 * len(groups), "pde_forward_solves": 0}
    if root.exists() and not (root / "protocol.json").exists():
        _require(not any(root.iterdir()), "Nonempty memberwise output has no protocol")
    new_starts = 0
    with _exclusive_lock(root):
        _member_write_once_json(root / "protocol.json", {"protocol": protocol, "protocol_hash": digest})
        all_records = {}
        for group in groups:
            for member in members[group]:
                prefix = f"{group}/seed{member['seed']}"
                all_records[prefix] = [_read_start(root / prefix, index, digest, initial["xi"][index], prior, H, data, settings)
                                       for index in range(8)]
        def status(state, **current):
            complete = sum(record is not None for records in all_records.values() for record in records)
            atomic_write_json(root / "status.json", {"status": state, "protocol_hash": digest,
                              "completed_starts": complete, "total_starts": 40 * len(groups), "new_starts": new_starts,
                              "members_total": 5 * len(groups), "current": current,
                              "pde_forward_solves_during_search": 0})
            return complete
        status("searching")
        for group in groups:
            for member in members[group]:
                prefix = f"{group}/seed{member['seed']}"
                records = all_records[prefix]
                committed = [record for record in records if record is not None]
                report_path = root / prefix / "report.json"
                saved_report = _json(report_path) if report_path.exists() else None
                if saved_report is not None:
                    _require(saved_report.get("protocol_hash") == digest and saved_report.get("group") == prefix,
                             "Member progress report belongs to a different protocol")
                    _require(all(isinstance(record.get("id"), int) and 0 <= record["id"] < 8
                                 and records[record["id"]] == record for record in saved_report.get("starts", [])),
                             "Member progress report conflicts with committed starts")
                    if saved_report.get("status") == "complete":
                        _require(len(committed) == 8 and saved_report.get("starts") == committed,
                                 "Completed member report has missing or changed starts")
                if committed and (saved_report is None or saved_report.get("starts") != committed):
                    _require(not (root / "all_member_candidates_frozen.json").exists(),
                             "A frozen member report cannot be reconstructed")
                    _group_report(root / prefix, committed, digest, prefix, settings)
                pending = [index for index, record in enumerate(records) if record is None]
                if max_new_starts is not None:
                    pending = pending[:max(0, max_new_starts - new_starts)]
                if not pending:
                    continue
                models = _load_models([member], device)
                _require(len(models) == 1, "Memberwise MAP must use exactly one physical network")
                try:
                    for index in pending:
                        status("searching", group=group, seed=member["seed"], start=index)
                        objective = SurrogateMAPObjective(models, prior, H, data["observations"], float(data["noise_std"]), device)
                        records[index] = _save_start(root / prefix, index, objective, initial["xi"][index], settings, digest)
                        new_starts += 1
                        _group_report(root / prefix, [record for record in records if record is not None], digest, prefix, settings)
                        completed = status("searching", group=group, seed=member["seed"], start=index)
                        if progress:
                            print(f"Member MAP {completed}/{40*len(groups)}: {prefix} start {index}, "
                                  f"{records[index]['status']}, J={records[index].get('objective')}", flush=True)
                        del objective
                finally:
                    del models
                    gc.collect()
                    if torch.device(device).type == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
        _require(solver.counters["forward_solves"] == 0, "Member search unexpectedly used the PDE solver")
        candidates = _member_collect_candidates(root, protocol, digest, initial, prior, H, data)
        frozen = None
        if candidates is not None:
            candidate_hash = canonical_hash(candidates)
            _member_write_once_json(root / "all_member_candidates_frozen.json", {"freeze": candidates, "freeze_hash": candidate_hash})
            frozen = _member_finish_means(root, protocol, candidates, candidate_hash, prior)
        complete = status("frozen" if frozen is not None else "partial")
    return {"status": "frozen" if frozen is not None else "partial", "output_dir": str(root),
            "new_starts": new_starts, "completed_starts": complete, "total_starts": 40 * len(groups),
            "pde_forward_solves": 0}


def _member_parameter_errors(root, selected, pde_map, solver):
    members = []
    for member in selected["members"]:
        entry = {key: member[key] for key in ("seed", "selected_start", "selected_objective", "converged", "map_file")}
        entry["relative_parameter_l2_to_PDE_MAP"] = (None if member["map_file"] is None else
            _relative_error(load_npz(root / member["map_file"])["log_diffusivity"], pde_map["log_diffusivity"], solver))
        members.append(entry)
    return members


def _member_error_statistics(members):
    _require(len(members) == 5 and [member["seed"] for member in members] == list(SEEDS),
             "Member error statistics require the five fixed seeds")
    errors = [member["relative_parameter_l2_to_PDE_MAP"] for member in members]
    _require(all(value is None or (isinstance(value, (float, int)) and np.isfinite(value) and value >= 0)
                 for value in errors), "Invalid per-member relative parameter error")
    available = sum(value is not None for value in errors)
    complete = available == 5
    mean = variance = std = None
    if complete:
        values = np.asarray(errors, dtype=np.float64)
        shifted = values - values[0]
        mean = float(values[0] + shifted.mean())
        centered = shifted - shifted.mean()
        variance = float(centered @ centered / 4.)
        std = float(np.sqrt(variance))
    return {"member_relative_l2_errors": errors, "member_relative_l2_error_mean": mean,
            "member_relative_l2_error_variance": variance, "member_relative_l2_error_std": std,
            "member_error_statistics": {"count": 5, "ddof": 1, "units": "relative_fraction",
                                        "complete": complete, "available_members": available}}


def read_member_true_validation(output_dir=DEFAULT_MEMBER_OUTPUT):
    """Read only authenticated PDE evaluations at immutable parameter means."""
    root = Path(output_dir).resolve()
    protocol, frozen, freeze_hash = read_frozen_member_candidates(root)
    directory = root / "true_validation"
    envelope, report = _json(directory / "protocol.json"), _json(directory / "report.json")
    validation, digest = envelope["protocol"], envelope["protocol_hash"]
    _require(digest == canonical_hash(validation) == report.get("protocol_hash")
             and validation.get("freeze_hash") == freeze_hash == report.get("freeze_hash")
             and validation.get("reference") == protocol["reference"]
             and validation.get("ensemble_reference") == protocol["ensemble_reference"], "Invalid member-mean PDE verification binding")
    _require(report.get("status") == "complete" and report.get("selection_changed") is False
             and report.get("mean_reoptimized") is False and set(report["groups"]) == set(frozen["groups"]),
             "Incomplete member-mean verification")
    reference = protocol["reference"]
    _, data, solver, prior, _, H, pde_map, identity = _reference(Path(reference["data_dir"]), Path(reference["reference_dir"]))
    _require(identity == reference, "Member verification PDE reference changed")
    reference_residual = H @ pde_map["state"].ravel() - data["observations"]
    reference_value = .5 * float(reference_residual @ reference_residual) / float(data["noise_std"])**2 + .5 * float(pde_map["xi"] @ pde_map["xi"])
    _number_matches(report.get("reference_true_objective"), reference_value, "PDE reference objective")
    for group, record in report["groups"].items():
        selected = frozen["groups"][group]
        _require(_json(directory / group / "metrics.json") == record and record.get("protocol_hash") == digest
                 and record.get("group") == group and record.get("mean_map_sha256") == selected["mean_map_sha256"]
                 and record.get("selection_changed") is False
                 and record.get("ensemble_reference") == protocol["ensemble_reference"]["groups"][group],
                 "Member verification differs from its frozen mean or comparison")
        _require(record.get("status") in {"verified", "PDE_verification_failed", "no_complete_five_member_mean"},
                 "Unknown member verification status")
        members = _member_parameter_errors(root, selected, pde_map, solver)
        moments = _member_error_statistics(members)
        _require(record.get("members") == members and all(record.get(key) == value for key, value in moments.items()),
                 "Member error statistics differ from the five selected parameter fields")
        _require((selected["mean_map_file"] is None) == (record["status"] == "no_complete_five_member_mean"),
                 "Missing member mean and verification status disagree")
        if record["status"] == "verified":
            checked = load_npz(_authenticate(directory / group / "pde_check.npz", record["sha256"]))
            mean = load_npz(root / selected["mean_map_file"])
            _require(np.array_equal(checked["xi"], mean["xi"])
                     and np.allclose(checked["log_diffusivity"], mean["log_diffusivity"], rtol=1e-11, atol=1e-12),
                     "PDE verification evaluated a different parameter mean")
            shapes = {"xi": (prior.dimension,), "log_diffusivity": prior.shape, "state": prior.shape,
                      "predicted_observations": data["observations"].shape, "observation_residual": data["observations"].shape,
                      "gradient_xi": (prior.dimension,)}
            _require(set(checked) == set(shapes) and all(checked[key].shape == shape
                     and checked[key].dtype == np.float64 and np.isfinite(checked[key]).all()
                     for key, shape in shapes.items()), "Invalid mean-field PDE verification arrays")
            prediction = H @ checked["state"].ravel()
            residual = prediction - data["observations"]
            value = .5 * float(residual @ residual) / float(data["noise_std"])**2 + .5 * float(mean["xi"] @ mean["xi"])
            _require(np.allclose(checked["predicted_observations"], prediction, rtol=1e-11, atol=1e-12)
                     and np.allclose(checked["observation_residual"], residual, rtol=1e-11, atol=1e-12),
                     "Mean-field verification observations differ from its state")
            for key, expected in (("true_objective", value), ("true_objective_minus_PDE_MAP", value - reference_value),
                                  ("relative_parameter_l2_to_PDE_MAP", _relative_error(mean["log_diffusivity"], pde_map["log_diffusivity"], solver))):
                _number_matches(record.get(key), expected, f"member-mean {key}")
    _require(report.get("verified_groups") == sum(record["status"] == "verified" for record in report["groups"].values())
             and report.get("total_forward_solves") == sum(record["forward_solves"] for record in report["groups"].values()),
             "Member verification summary differs from its committed groups")
    return report


def verify_members(output_dir=DEFAULT_MEMBER_OUTPUT, *, progress=True):
    """Evaluate each complete five-member parameter mean exactly once with PDE."""
    root = Path(output_dir).resolve()
    protocol, frozen, freeze_hash = read_frozen_member_candidates(root)
    directory = root / "true_validation"
    if (directory / "report.json").exists():
        return read_member_true_validation(root)
    reference = protocol["reference"]
    config, data, solver, prior, _, H, pde_map, identity = _reference(Path(reference["data_dir"]), Path(reference["reference_dir"]))
    _require(identity == reference, "PDE reference changed after all member means were frozen")
    validation = {"kind": "PDE_at_frozen_member_parameter_means", "freeze_hash": freeze_hash,
                  "reference": reference, "ensemble_reference": protocol["ensemble_reference"],
                  "selection_is_immutable": True, "mean_reoptimized": False, "source_sha256": _source_hashes()}
    digest = canonical_hash(validation)
    reference_residual = H @ pde_map["state"].ravel() - data["observations"]
    reference_value = .5 * float(reference_residual @ reference_residual) / float(data["noise_std"])**2 + .5 * float(pde_map["xi"] @ pde_map["xi"])
    records = {}
    with _exclusive_lock(root):
        _member_write_once_json(directory / "protocol.json", {"protocol": validation, "protocol_hash": digest})
        for group, selected in frozen["groups"].items():
            target = directory / group
            commit_path = target / "metrics.json"
            if commit_path.exists():
                record = _json(commit_path)
                _require(record.get("protocol_hash") == digest and record.get("group") == group
                         and record.get("mean_map_sha256") == selected["mean_map_sha256"], "Conflicting member PDE verification")
                if record.get("file"):
                    _authenticate(target / record["file"], record["sha256"])
                records[group] = record
                continue
            members = _member_parameter_errors(root, selected, pde_map, solver)
            record = {"protocol_hash": digest, "group": group, "mean_map_sha256": selected["mean_map_sha256"],
                      "selection_changed": False, "mean_reoptimized": False, "members": members,
                      "all_members_converged": selected["all_members_converged"],
                      "ensemble_reference": protocol["ensemble_reference"]["groups"][group]}
            record.update(_member_error_statistics(members))
            if selected["mean_map_file"] is None:
                record.update(status="no_complete_five_member_mean", forward_solves=0)
            else:
                mean = load_npz(root / selected["mean_map_file"])
                _require(np.allclose(prior.decode(mean["xi"]), mean["log_diffusivity"], rtol=1e-11, atol=1e-12),
                         "Mean field differs from the mean whitened coordinates")
                record["relative_parameter_l2_to_PDE_MAP"] = _relative_error(
                    mean["log_diffusivity"], pde_map["log_diffusivity"], solver)
                objective = MAPObjective(solver, prior, H, data["observations"], float(data["noise_std"]))
                before = solver.counters.copy()
                try:
                    value, gradient = objective.value_and_grad(mean["xi"])
                    prediction = H @ objective.last_state.ravel()
                    record.update(status="verified", true_objective=value, true_objective_minus_PDE_MAP=value - reference_value,
                                  relative_parameter_l2_to_PDE_MAP=_relative_error(mean["log_diffusivity"], pde_map["log_diffusivity"], solver),
                                  true_gradient_inf=float(np.linalg.norm(gradient, np.inf)), pde_quality=objective.last_quality)
                    atomic_write_npz(target / "pde_check.npz", xi=mean["xi"], log_diffusivity=objective.last_field,
                                     state=objective.last_state, predicted_observations=prediction,
                                     observation_residual=prediction - data["observations"], gradient_xi=gradient)
                    record.update(file="pde_check.npz", sha256=file_sha256(target / "pde_check.npz"))
                except (RuntimeError, ValueError, FloatingPointError) as error:
                    record.update(status="PDE_verification_failed", error=type(error).__name__, message=str(error))
                record["forward_solves"] = objective.forward_calls
                record["solver_counters"] = {key: value - before[key] for key, value in solver.counters.items()}
            atomic_write_json(commit_path, record)
            records[group] = record
            atomic_write_json(root / "status.json", {"status": "verifying_means", "verified_groups": len(records),
                              "groups_total": len(frozen["groups"]), "completed_starts": 40 * len(frozen["groups"]),
                              "total_starts": 40 * len(frozen["groups"]), "current": {"group": group}})
            if progress:
                print(f"Member mean PDE {len(records)}/{len(frozen['groups'])}: {group}, {record['status']}", flush=True)
        report = {"kind": "memberwise_MAP_parameter_mean_PDE_verification", "status": "complete",
                  "protocol_hash": digest, "freeze_hash": freeze_hash, "groups": records,
                  "selection_changed": False, "mean_reoptimized": False, "reference_true_objective": reference_value,
                  "primary_comparison": "mean_and_sample_variance_ddof1_of_five_selected_member_parameter_relative_FE_L2_errors_to_PDE_MAP",
                  "mean_field_metrics": "auxiliary_evaluation_of_the_arithmetic_parameter_mean_not_the_mean_member_error",
                  "verified_groups": sum(record["status"] == "verified" for record in records.values()),
                  "total_forward_solves": sum(record["forward_solves"] for record in records.values()),
                  "cost_note": "Only committed PDE(mean parameter) evaluations; no member PDE solves or mean reoptimization. Interrupted uncommitted work may repeat."}
        atomic_write_json(directory / "report.json", report)
        atomic_write_json(root / "status.json", {"status": "complete", "completed_starts": 40 * len(frozen["groups"]),
                          "total_starts": 40 * len(frozen["groups"]), "verified_groups": report["verified_groups"],
                          "groups_total": len(frozen["groups"]), "total_forward_solves": report["total_forward_solves"]})
    return report


def run_members(data_dir=DEFAULT_DATA, output_dir=None, **kwargs):
    """Search, globally freeze all member selections/means, then verify means."""
    result = search_members(data_dir, output_dir, **kwargs)
    if result["status"] != "frozen":
        return {"status": "partial", "search": result, "verification": None}
    validation = verify_members(result["output_dir"], progress=kwargs.get("progress", True))
    return {"status": "complete", "search": result, "verification": validation}


DEFAULT_MEMBER_PREDICTIONS = DEFAULT_DATA / "member_predictions_at_ensemble_map_x0.25_x0.5_x1_x2"


def _member_prediction_inputs(result_dirs):
    """Authenticate old selections and their saved PDE states; never solve a PDE."""
    roots = sorted({str(Path(path).resolve()) for path in result_dirs})
    _require(bool(roots) and len(roots) == len(result_dirs), "Provide distinct completed ensemble result directories")
    groups, contexts, references = {}, {}, {}
    common_reference = common_fingerprint = None
    formal = True
    for name in roots:
        root = Path(name)
        protocol, frozen, freeze_hash = read_frozen_candidates(root)
        validation = read_true_validation(root)
        _require(_protocol_risk(protocol) == 0, "Member predictions require a frozen risk-0 ensemble MAP")
        reference = protocol["reference"]
        if common_reference is None:
            common_reference, common_fingerprint = reference, protocol["dataset_fingerprint"]
        _require(reference == common_reference and protocol["dataset_fingerprint"] == common_fingerprint,
                 "Prediction cohorts have different PDE references or training data")
        identity_hash = canonical_hash(reference)
        if identity_hash not in references:
            context = _reference(Path(reference["data_dir"]), Path(reference["reference_dir"]))
            _require(context[-1] == reference, "Prediction inputs differ from the frozen PDE reference")
            references[identity_hash] = context
        config, data, solver, prior, _, H, _, _ = references[identity_hash]
        formal = formal and protocol["formal_experiment"]
        for group, selected in frozen["groups"].items():
            _group_identity(group)
            _require(group not in groups, "A prediction group appears in more than one result directory")
            checked = validation["groups"][group]
            _require(selected["map_file"] is not None and checked["status"] == "verified",
                     "Every prediction input needs a finite frozen MAP and its completed PDE verification")
            candidate_path = _relative_path(root, selected["map_file"])
            check_path = _relative_path(root / "true_validation" / group, checked["file"])
            candidate, pde = load_npz(candidate_path), load_npz(check_path)
            shape = candidate["log_diffusivity"].shape
            _require(len(shape) == 2 and shape[0] == shape[1]
                     and pde["state"].shape == candidate["surrogate_state"].shape == shape
                     and H.shape == (len(data["observations"]), int(np.prod(shape)))
                     and pde["predicted_observations"].shape == candidate["predicted_observations"].shape == data["observations"].shape
                     and data["observation_coordinates"].shape == (H.shape[0], 2), "Invalid frozen prediction input shapes")
            _require(np.array_equal(candidate["xi"], pde["xi"])
                     and np.array_equal(candidate["log_diffusivity"], pde["log_diffusivity"])
                     and np.allclose(candidate["log_diffusivity"], prior.decode(candidate["xi"]), rtol=1e-11, atol=1e-12),
                     "Member prediction and saved PDE inputs differ")
            members = protocol["members"][group]
            _require([member["seed"] for member in members] == list(SEEDS), "Member predictions require the five fixed seeds")
            groups[group] = {"source_root": str(root), "source_protocol_hash": canonical_hash(protocol),
                "source_protocol_sha256": file_sha256(root / "protocol.json"),
                "source_freeze_sha256": file_sha256(root / "all_candidates_frozen.json"), "freeze_hash": freeze_hash,
                "source_validation_protocol_sha256": file_sha256(root / "true_validation/protocol.json"),
                "source_validation_report_sha256": file_sha256(root / "true_validation/report.json"),
                "source_validation_metrics_sha256": file_sha256(root / "true_validation" / group / "metrics.json"),
                "selected_start": selected["selected_start"], "selected_map_file": str(candidate_path),
                "selected_map_sha256": file_sha256(candidate_path), "pde_file": str(check_path),
                "pde_sha256": checked["sha256"], "members": members}
            contexts[group] = (candidate, pde, data, solver, sparse.csr_matrix(H))
    specification = {"source_roots": roots, "groups": groups, "reference": common_reference,
        "dataset_fingerprint": common_fingerprint, "formal_experiment": formal,
        "observation_noise_std": float(next(iter(contexts.values()))[2]["noise_std"]),
        "input_kind": "selected_ensemble_MAP_same_input", "member_count": 5, "ddof": 1,
        "standard_error_of_mean": False, "state_metric": "consistent_P1_FE_L2",
        "spread_definition": "pointwise_sample_std_then_FE_L2_norm_divided_by_saved_same_input_PDE_state_norm",
        "observation_spread_definition": "sample_std_of_H_times_each_member_state_not_H_times_state_std",
        "uncertainty_scope": "trained_network_disagreement_at_one_fixed_input_not_posterior_variance",
        "inference_dtype": "float64", "mean_replay_rtol": 1e-10, "mean_replay_atol": 1e-12}
    return specification, contexts


def _prediction_moments(values):
    # Translation before centering gives exactly zero for identical members,
    # even when their common value is not exactly representable in binary.
    shifted = values - values[0]
    mean_shift = shifted.mean(axis=0)
    mean = values[0] + mean_shift
    variance = np.square(shifted - mean_shift).sum(axis=0) / 4.
    return mean, variance, np.sqrt(variance)


def _member_prediction_arrays(states, context):
    candidate, pde, data, _, H = context
    observations = np.asarray(H @ states.reshape(5, -1).T).T
    mean, variance, std = _prediction_moments(states)
    observation_mean, observation_variance, observation_std = _prediction_moments(observations)
    return {"xi": candidate["xi"].copy(), "log_diffusivity": candidate["log_diffusivity"].copy(),
        "seeds": np.asarray(SEEDS, dtype=np.int64), "member_states": states,
        "member_observations": observations, "mean_state": mean, "mean_observations": observation_mean,
        "state_sample_variance": variance, "state_sample_std": std,
        "observation_sample_variance": observation_variance, "observation_sample_std": observation_std,
        "observation_coordinates": np.asarray(data["observation_coordinates"], dtype=np.float64).copy(),
        "observed_data": np.asarray(data["observations"], dtype=np.float64).copy(),
        "pde_state": pde["state"].copy(), "pde_observations": pde["predicted_observations"].copy()}


def _member_prediction_record(group, arrays, context, digest, arrays_sha256):
    """Validate shapes, fixed inputs, moments, and scientific metrics from arrays."""
    candidate, pde, data, solver, H = context
    shape = candidate["log_diffusivity"].shape
    states = arrays.get("member_states")
    _require(isinstance(states, np.ndarray) and states.shape == (5, *shape), "Invalid member state shape")
    expected = _member_prediction_arrays(states, context)
    _require(set(arrays) == set(expected), "Unexpected member prediction archive fields")
    for key, value in arrays.items():
        target = expected[key]
        dtype = np.dtype(np.int64 if key == "seeds" else np.float64)
        _require(value.shape == target.shape and value.dtype == target.dtype == dtype
                 and np.isfinite(value).all(), f"Invalid member prediction array: {key}")
        _require(np.array_equal(value, target), f"Member prediction array differs from its inputs or moments: {key}")
    for key in ("member_states", "pde_state"):
        value = arrays[key]
        _require(np.all(value[..., 0, :] == 0) and np.all(value[..., -1, :] == 0)
                 and np.all(value[..., :, 0] == 0) and np.all(value[..., :, -1] == 0), "Nonzero state boundary")
    _require(np.allclose(H @ pde["state"].ravel(), pde["predicted_observations"], rtol=1e-11, atol=1e-12),
             "Saved PDE observations differ from the saved same-input PDE state")
    for key, original in (("mean_state", candidate["surrogate_state"]),
                          ("mean_observations", candidate["predicted_observations"])):
        _require(np.allclose(arrays[key], original, rtol=1e-10, atol=1e-12),
                 f"Recomputed {key} differs from the frozen ensemble prediction")
    mean, mean_observations = arrays["mean_state"], arrays["mean_observations"]
    sigma = float(data["noise_std"])
    _require(np.isfinite(sigma) and sigma > 0 and l2_norm_squared(mean, solver) > 0
             and l2_norm_squared(pde["state"], solver) > 0 and np.linalg.norm(pde["predicted_observations"]) > 0,
             "Prediction-relative metrics require positive reference norms and noise")
    members = [{"seed": seed,
        "state_relative_l2_to_mean": _relative_error(states[index], mean, solver),
        "state_relative_l2_to_PDE_at_input": _relative_error(states[index], pde["state"], solver),
        "observation_relative_l2_to_PDE_at_input": _relative_error(arrays["member_observations"][index], pde["predicted_observations"]),
        "data_misfit": .5 * float(np.square((arrays["member_observations"][index] - data["observations"]) / sigma).sum())}
        for index, seed in enumerate(SEEDS)]
    scale, arm = _group_identity(group)
    result = {"protocol_hash": digest, "group": group, "scale": scale, "arm": arm,
        "status": "complete", "selected_start": int(candidate["selected_start"]),
        "noise_std": sigma, "member_count": 5, "ddof": 1, "members": members,
        "arrays_file": f"{group}/predictions.npz", "arrays_sha256": arrays_sha256,
        "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in arrays.items()},
        "member_forward_calls": 5, "gradient_calls": 0, "optimization_calls": 0, "pde_forward_solves": 0,
        "state_prediction_std_relative_l2": float(np.sqrt(l2_norm_squared(arrays["state_sample_std"], solver)
                                                        / l2_norm_squared(pde["state"], solver))),
        "observation_prediction_std_relative_l2": float(np.linalg.norm(arrays["observation_sample_std"])
                                                       / np.linalg.norm(pde["predicted_observations"])),
        "mean_state_relative_l2_to_PDE_at_input": _relative_error(mean, pde["state"], solver),
        "mean_observation_relative_l2_to_PDE_at_input": _relative_error(mean_observations, pde["predicted_observations"]),
        "mean_state_replay_max_absolute_difference": float(np.max(np.abs(mean - candidate["surrogate_state"]))),
        "mean_observation_replay_max_absolute_difference": float(np.max(np.abs(mean_observations - candidate["predicted_observations"])))}
    _require(all(np.isfinite(value) for member in members for key, value in member.items() if key != "seed")
             and all(np.isfinite(value) for value in result.values() if isinstance(value, float)),
             "Nonfinite member prediction metric")
    return result


def _read_member_prediction_group(root, group, context, digest):
    record_path = root / group / "metrics.json"
    record = _json(record_path)
    _require(record.get("arrays_file") == f"{group}/predictions.npz", "Invalid member prediction array path")
    arrays = load_npz(_authenticate(root / record["arrays_file"], record.get("arrays_sha256")))
    expected = _member_prediction_record(group, arrays, context, digest, record["arrays_sha256"])
    _require(record == expected, "Member prediction metrics differ from their scientific arrays")
    return {**record, "metrics_file": f"{group}/metrics.json", "metrics_sha256": file_sha256(record_path)}


def _member_prediction_report(protocol, digest, groups):
    report = {"schema_version": 1, "kind": "NRD_member_predictions_at_frozen_ensemble_MAP",
        "status": "complete", "protocol_hash": digest, "groups": groups,
        "formal_experiment": protocol["specification"]["formal_experiment"],
        "completed_groups": len(groups), "member_forward_calls": 5 * len(groups),
        "gradient_calls": 0, "optimization_calls": 0, "pde_forward_solves": 0,
        "cost_note": "Counts describe committed outputs. Reuse performs no network forwards; interrupted uncommitted work may repeat."}
    return {**report, "report_hash": canonical_hash(report)}


def read_member_predictions(output_dir):
    """Authenticate saved member predictions and statistics without model/PDE calls."""
    root = Path(output_dir).resolve()
    envelope = _json(root / "protocol.json")
    protocol, digest = envelope["protocol"], envelope["protocol_hash"]
    _require(digest == canonical_hash(protocol)
             and protocol.get("kind") == "NRD_member_predictions_at_frozen_ensemble_MAP"
             and protocol.get("schema_version") == 1, "Invalid member prediction protocol")
    specification, contexts = _member_prediction_inputs(protocol["specification"]["source_roots"])
    _require(specification == protocol["specification"], "Frozen member prediction inputs changed")
    groups = {group: _read_member_prediction_group(root, group, context, digest)
              for group, context in contexts.items()}
    report = _json(root / "report.json")
    _require(report == _member_prediction_report(protocol, digest, groups), "Member prediction report differs from its committed groups")
    return protocol, report


def export_member_predictions(result_dirs, output_dir, *, device="cpu", progress=True):
    """Run five physical networks at each frozen ensemble MAP, without optimization."""
    specification, contexts = _member_prediction_inputs(result_dirs)
    root, device = Path(output_dir).resolve(), torch.device(device)
    protected = [Path(path) for path in specification["source_roots"]]
    protected.extend(Path(path) for source in specification["groups"].values()
                     for member in source["members"] for path in (member["file"], member["metrics_file"]))
    protected.extend(Path(specification["reference"][key]) for key in ("data_dir", "reference_dir"))
    _require(all(root != path and not path.is_relative_to(root) for path in protected),
             "Prediction output cannot contain or replace existing scientific inputs")
    input_directories = [*map(Path, specification["source_roots"]), Path(specification["reference"]["reference_dir"])]
    input_directories.extend(Path(member["file"]).parent for source in specification["groups"].values()
                             for member in source["members"])
    _require(all(not root.is_relative_to(path) for path in input_directories),
             "Prediction output must be separate from frozen result and checkpoint directories")
    if (root / "report.json").exists():
        protocol, report = read_member_predictions(root)
        _require(protocol["specification"] == specification, "Completed prediction export uses different inputs")
        return report
    _require(device.type != "cuda" or torch.cuda.is_available(), "CUDA is unavailable")
    protocol = {"schema_version": 1, "kind": "NRD_member_predictions_at_frozen_ensemble_MAP",
        "specification": specification, "device": str(device), "source_sha256": _source_hashes(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__}}
    digest = canonical_hash(protocol)
    if root.exists() and not (root / "protocol.json").exists():
        _require(not any(root.iterdir()), "Nonempty prediction output has no protocol")
    with _exclusive_lock(root):
        _member_write_once_json(root / "protocol.json", {"protocol": protocol, "protocol_hash": digest})
        groups = {}
        for group, context in contexts.items():
            directory = root / group
            if (directory / "metrics.json").exists():
                groups[group] = _read_member_prediction_group(root, group, context, digest)
                continue
            target = directory / "predictions.npz"
            _require(not target.exists(), "Uncommitted prediction archive exists; preserve it instead of overwriting")
            field = context[0]["log_diffusivity"]
            predictions = []
            for member in specification["groups"][group]["members"]:
                models = _load_models([member], device)
                _require(len(models) == 1, "Expected exactly one member model")
                model = models[0].eval().requires_grad_(False)
                try:
                    with torch.no_grad():
                        state = model(torch.tensor(field[None], dtype=torch.float64, device=device))
                    _require(state.shape == (1, *field.shape) and state.dtype == torch.float64
                             and bool(torch.isfinite(state).all()), "Invalid physical member prediction")
                    predictions.append(state.detach().cpu().numpy()[0].copy())
                finally:
                    del model, models
            arrays = _member_prediction_arrays(np.stack(predictions), context)
            # Check the old frozen mean before committing any new arrays.
            _member_prediction_record(group, arrays, context, digest, "pending")
            atomic_write_npz(target, **arrays)
            record = _member_prediction_record(group, arrays, context, digest, file_sha256(target))
            atomic_write_json(directory / "metrics.json", record)
            groups[group] = _read_member_prediction_group(root, group, context, digest)
            if progress:
                print(f"Member predictions {len(groups)}/{len(contexts)}: {group}, five physical states saved", flush=True)
        report = _member_prediction_report(protocol, digest, groups)
        atomic_write_json(root / "report.json", report)
    return report


def build_parser():
    """NACA-style separate search and verification, with a PDE reference command."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    predictions = commands.add_parser("predict-members", help="Save five predictions at each already frozen ensemble MAP input")
    predictions.add_argument("--results-dirs", dest="result_dirs", nargs="+", type=Path, required=True)
    predictions.add_argument("--output-root", "--output-dir", dest="output_dir", type=Path, default=DEFAULT_MEMBER_PREDICTIONS)
    predictions.add_argument("--device", default="cpu")
    predictions.add_argument("--dry-run", action="store_true")
    predictions.add_argument("--quiet", action="store_true")
    reference = commands.add_parser("reference", help="Compute or authenticate the fixed eight-start PDE MAP baseline")
    reference.add_argument("--config", type=Path,
                           help="Default: saved inverse/triple configuration, or nrd_triples.json for a fresh root")
    reference.add_argument("--data-dir", "--data-root", dest="data_dir", type=Path, default=DEFAULT_DATA_DIR)
    reference.add_argument("--output-root", "--output-dir", dest="output_dir", type=Path,
                           help="Default: DATA_DIR/optimize_risk_newton_cg_8starts")
    reference.add_argument("--maxiter", type=int, help="Per-start iteration limit; defaults to frozen configuration")
    reference.add_argument("--gtol", type=float, default=1e-6)
    reference.add_argument("--max-new-starts", type=int)
    search_parser = commands.add_parser("search", help="Freeze surrogate-only eight-start MAP searches")
    search_parser.add_argument("--data-dir", "--data-root", dest="data_dir", type=Path, default=DEFAULT_DATA)
    search_parser.add_argument("--output-root", "--output-dir", dest="output_dir", type=Path,
                               help="Default: selected cohort's optimization_map directory under DATA_DIR")
    search_parser.add_argument("--training-root", "--training-dir", dest="training_dir", type=Path)
    search_parser.add_argument("--reference-dir", type=Path)
    search_parser.add_argument("--scales", type=lambda value: normalize_scale(float(value)), nargs="+", default=list(SCALES),
                               help="Default cohort: 0.25 0.5 1 2; explicit historical 4/8 scales remain supported")
    search_parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS),
                               help="Formal searches require both output and diol")
    search_parser.add_argument("--device", default="cpu")
    search_parser.add_argument("--maxiter", type=int, default=300)
    search_parser.add_argument("--gtol", type=float, default=1e-6)
    search_parser.add_argument("--max-new-starts", type=int)
    search_parser.add_argument("--allow-incomplete-training", action="store_true",
                               help="Smoke only: completed shorter training, in a separate output directory")
    verify_parser = commands.add_parser("verify", help="Evaluate only globally frozen candidates with the real PDE")
    verify_parser.add_argument("--output-root", "--output-dir", dest="output_dir", type=Path,
                               help="Default: the four-scale standard MAP output directory")
    for command in (reference, search_parser, verify_parser):
        command.add_argument("--dry-run", action="store_true", help="Show the plan without loading models or solving a PDE")
        command.add_argument("--quiet", action="store_true", help="Omit progress messages")
    for name in ("search-members", "verify-members", "run-members"):
        command = commands.add_parser(name, help={
            "search-members": "Independently optimize five networks, then freeze their parameter means",
            "verify-members": "Verify only frozen five-member parameter means with the true PDE",
            "run-members": "Member searches, global freeze, then mean-field PDE verification"}[name])
        command.add_argument("--output-root", "--output-dir", dest="output_dir", type=Path,
                             default=DEFAULT_MEMBER_OUTPUT if name == "verify-members" else None)
        command.add_argument("--dry-run", action="store_true")
        command.add_argument("--quiet", action="store_true")
        if name != "verify-members":
            command.add_argument("--data-dir", "--data-root", dest="data_dir", type=Path, default=DEFAULT_DATA)
            command.add_argument("--training-root", "--training-dir", dest="training_dir", type=Path)
            command.add_argument("--reference-dir", type=Path)
            command.add_argument("--ensemble-dir", type=Path, help="Completed original risk-0 ensemble MAP comparison")
            command.add_argument("--scales", type=lambda value: normalize_scale(float(value)), nargs="+", default=list(MEMBER_SCALES))
            command.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
            command.add_argument("--device", default="cpu")
            command.add_argument("--maxiter", type=int, default=300)
            command.add_argument("--gtol", type=float, default=1e-6)
            command.add_argument("--max-new-starts", type=int)
            command.add_argument("--allow-incomplete-training", action="store_true", help="Smoke fixtures only, in a separate directory")
    return parser


def main(argv=None):
    args = vars(build_parser().parse_args(argv))
    command, dry_run = args.pop("command"), args.pop("dry_run")
    args["progress"] = not args.pop("quiet")
    if command == "predict-members":
        if dry_run:
            specification, contexts = _member_prediction_inputs(args["result_dirs"])
            result = {"command": command, "planning_only": True, "inputs_authenticated": True,
                      "groups": list(contexts), "planned_member_forward_calls": 5 * len(contexts),
                      "input_kind": specification["input_kind"], "optimization_calls": 0,
                      "pde_forward_solves": 0, "models_loaded": False,
                      "output_dir": str(args["output_dir"].resolve())}
        else:
            result = export_member_predictions(**args)
    elif command in ("search-members", "verify-members", "run-members"):
        if dry_run:
            if command == "verify-members":
                protocol, frozen, digest = read_frozen_member_candidates(args["output_dir"])
                result = {"command": command, "planning_only": True, "global_freeze_valid": True,
                          "freeze_hash": digest, "groups": list(frozen["groups"]),
                          "planned_mean_field_PDE_calls": sum(entry["mean_map_file"] is not None for entry in frozen["groups"].values()),
                          "pde_forward_solves": 0, "models_loaded": False}
            else:
                cohort, groups = _cohort(args["scales"], args["arms"], formal=not args["allow_incomplete_training"])
                result = {"command": command, "planning_only": True, "inputs_authenticated": False,
                          "selected_cohort": cohort, "groups": groups, "seeds": list(SEEDS),
                          "models_per_group": 5, "networks_per_objective": 1, "starts_per_member": 8,
                          "total_starts": 40 * len(groups), "risk": 0,
                          "primary_statistics": "mean and sample variance (ddof=1) of five selected parameter errors to PDE-MAP",
                          "aggregation": "select each member MAP before arithmetic mean of five log-diffusivity fields",
                          "verification_requires_global_freeze": True,
                          "planned_mean_field_PDE_calls": len(groups) if command == "run-members" else 0,
                          "optimization_settings": _member_settings(args["maxiter"], args["gtol"]),
                          "output_dir": str(Path(args["output_dir"] or _member_output(args["data_dir"], cohort["scales"])).resolve()),
                          "pde_forward_solves": 0, "models_loaded": False}
        elif command == "verify-members":
            result = verify_members(**args)
        else:
            result = (search_members if command == "search-members" else run_members)(**args)
    elif command == "reference":
        config = load_config(reference_config_path(args["data_dir"], args.pop("config")))
        if dry_run:
            settings = _settings(configure_inverse(config), args["maxiter"], args["gtol"])
            result = {"command": command, "planning_only": True, "starts": N_STARTS,
                      "objective": "Gaussian likelihood misfit plus whitened Gaussian prior",
                      "optimization_settings": settings,
                      "output_dir": str(Path(args["output_dir"] or Path(args["data_dir"]) / OUTPUT_NAME).resolve()),
                      "pde_forward_solves": 0, "models_loaded": False}
        else:
            result = run_optimization(config, **args)
    elif command == "search":
        if dry_run:
            cohort, groups = _cohort(args["scales"], args["arms"], formal=not args["allow_incomplete_training"])
            settings = _surrogate_settings(args["maxiter"], args["gtol"])
            result = {"command": command, "planning_only": True, "inputs_authenticated": False,
                      "selected_cohort": cohort, "groups": groups, "starts_per_group": 8,
                      "total_starts": 8 * len(groups), "ensemble_size": 5,
                      "optimization_settings": settings,
                      "output_dir": str(Path(args["output_dir"] or _default_output(args["data_dir"], cohort["scales"])).resolve()),
                      "training_dir": str(Path(args["training_dir"] or Path(args["data_dir"]) / "training").resolve()),
                      "pde_forward_solves": 0, "models_loaded": False}
        else:
            result = search(**args)
    else:
        if dry_run:
            output = args["output_dir"] or _default_output(DEFAULT_DATA, SCALES)
            protocol, frozen, digest = read_frozen_candidates(output)
            _require_standard_map(protocol)
            result = {"command": command, "planning_only": True, "global_freeze_valid": True,
                      "freeze_hash": digest, "groups": list(frozen["groups"]),
                      "formal_experiment": protocol["formal_experiment"],
                      "output_dir": str(Path(output).resolve()),
                      "pde_forward_solves": 0, "models_loaded": False}
        else:
            result = verify(**args)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
