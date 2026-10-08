"""Triangular P1 FEM for -div(exp(a) grad(u)) + u**3 = f, zero Dirichlet u.

Fields use x-major C order. P1 interpolation precedes exponentiation. The same
positive degree-five quadrature defines residuals and exact discrete derivatives.
The v2 reference mesh has 64 cells per axis: 65 by 65 parameter and state nodes.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


# Weights sum to one; physical integration multiplies by triangle area.
TRIANGLE_BARYCENTRIC = np.array([
    [1/3, 1/3, 1/3],
    [0.059715871789770, 0.470142064105115, 0.470142064105115],
    [0.470142064105115, 0.059715871789770, 0.470142064105115],
    [0.470142064105115, 0.470142064105115, 0.059715871789770],
    [0.797426985353087, 0.101286507323456, 0.101286507323456],
    [0.101286507323456, 0.797426985353087, 0.101286507323456],
    [0.101286507323456, 0.101286507323456, 0.797426985353087],
], dtype=np.float64)
TRIANGLE_WEIGHTS = np.array([0.225] + [0.132394152788506]*3 +
                            [0.125939180544827]*3, dtype=np.float64)
SOURCE_CENTERS = ((0.2, 0.1), (0.9, 0.3), (0.1, 0.5), (0.7, 0.8))
SOURCE_SIGMA = 0.1


def four_gaussian_forcing(x, y):
    """Four bumps reconstructed from Figure 3, not a published exact formula.

    Each bump has covariance 0.1**2 I and normalized amplitude 1/(2*pi*0.1**2).
    The figure-reconstructed centers are explicitly recorded in metadata.
    """
    value = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)), dtype=np.float64)
    for center_x, center_y in SOURCE_CENTERS:
        value += np.exp(-((x-center_x)**2 + (y-center_y)**2) / (2*SOURCE_SIGMA**2))
    return value / (2*np.pi*SOURCE_SIGMA**2)


class NRDFEMSolver:
    """Damped Newton and implicit derivatives in nodal coordinates.

    ``adjoint`` consumes a Euclidean state gradient and returns a Euclidean
    gradient for all nodal log coefficients, including boundary coefficients.
    A mass-weighted objective must supply its mass-weighted state derivative.
    """

    def __init__(self, cells_per_axis: int = 64, forcing: Callable | float | None = None,
                 relative_tolerance: float = 1e-10, absolute_tolerance: float = 1e-12,
                 max_iterations: int = 50):
        if isinstance(cells_per_axis, bool) or not isinstance(cells_per_axis, (int, np.integer)) or cells_per_axis < 2:
            raise ValueError("cells_per_axis must be an integer >= 2")
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        for name, value in (("relative_tolerance", relative_tolerance), ("absolute_tolerance", absolute_tolerance)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.cells_per_axis = int(cells_per_axis)
        self.nodes = np.linspace(0.0, 1.0, self.cells_per_axis+1)
        self.n = len(self.nodes)
        self.ndof = self.n**2
        self.coordinates = np.stack(np.meshgrid(self.nodes, self.nodes, indexing="ij"), axis=-1).reshape(-1, 2)
        lower = (np.arange(self.cells_per_axis)[:, None]*self.n + np.arange(self.cells_per_axis)[None, :]).ravel()
        self.triangles = np.stack((np.stack((lower, lower+self.n, lower+self.n+1), axis=1),
                                   np.stack((lower, lower+self.n+1, lower+1), axis=1)), axis=1).reshape(-1, 3)
        vertices = self.coordinates[self.triangles]
        jacobians = np.stack((vertices[:, 1]-vertices[:, 0], vertices[:, 2]-vertices[:, 0]), axis=-1)
        self.areas = np.linalg.det(jacobians)/2
        self.basis_gradients = np.einsum("ij,tjk->tik", np.array([[-1., -1.], [1., 0.], [0., 1.]]), np.linalg.inv(jacobians))
        self.quadrature_coordinates = np.einsum("qi,tij->tqj", TRIANGLE_BARYCENTRIC, vertices)
        self._gradient_gram = np.einsum("tik,tjk->tij", self.basis_gradients, self.basis_gradients)
        self._rows = np.repeat(self.triangles, 3, axis=1).ravel()
        self._columns = np.tile(self.triangles, (1, 3)).ravel()
        grid_index = np.arange(self.ndof).reshape(self.n, self.n)
        self.interior = grid_index[1:-1, 1:-1].ravel()
        self.boundary = np.ones(self.ndof, dtype=bool)
        self.boundary[self.interior] = False
        self.mass_matrix = self._assemble(self.areas[:, None, None]*(np.ones((3, 3))+np.eye(3))/12)
        self.stiffness_matrix = self._assemble(self.areas[:, None, None]*self._gradient_gram)
        self.forcing = four_gaussian_forcing if forcing is None else forcing
        self.relative_tolerance = float(relative_tolerance)
        self.absolute_tolerance = float(absolute_tolerance)
        self.max_iterations = int(max_iterations)
        self.counters = {key: 0 for key in ("forward_solves", "tangent_solves", "adjoint_solves", "linear_solves", "factorizations", "newton_iterations")}
        self._cached_a = self._cached_state = self._cached_diffusion = self._cached_exp = None
        self._cached_jacobian = None
        self._factorization = None

    def metadata(self) -> dict:
        return {"backend": "scipy_p1_nonlinear_reaction_diffusion", "cells_per_axis": self.cells_per_axis,
                "nodes_per_axis": self.n, "triangle_diagonal": "(i,j)-(i+1,j+1)",
                "array_axes": ["x", "y"], "flatten_order": "C", "dtype": "float64",
                "coefficient": "exp(P1_interpolant_of_nodal_a)", "reaction": "u^3",
                "quadrature": "positive_Dunavant_degree5_7point",
                "nonlinear_solver": "Newton_with_residual_Armijo_backtracking", "linear_solver": "scipy_splu",
                "relative_tolerance": self.relative_tolerance, "absolute_tolerance": self.absolute_tolerance,
                "max_iterations": self.max_iterations,
                "forcing": {"kind": "four_gaussians_figure3_reconstruction_not_published_exact_formula",
                            "centers": [list(center) for center in SOURCE_CENTERS], "sigma": SOURCE_SIGMA,
                            "amplitude_each": float(1/(2*np.pi*SOURCE_SIGMA**2))}
                           if self.forcing is four_gaussian_forcing else "user_supplied"}

    def _field(self, value, name: str) -> np.ndarray:
        out = np.asarray(value, dtype=np.float64)
        if out.shape not in ((self.n, self.n), (self.ndof,)) or not np.isfinite(out).all():
            raise ValueError(f"{name} must be a finite nodal field of shape {(self.n, self.n)} or {(self.ndof,)}")
        return out.reshape(-1)

    def _state(self, value) -> np.ndarray:
        out = self._field(value, "state")
        if np.any(out[self.boundary] != 0):
            raise ValueError("state must be exactly zero on the Dirichlet boundary")
        return out

    def _assemble(self, local) -> sparse.csr_matrix:
        return sparse.coo_matrix((np.asarray(local).ravel(), (self._rows, self._columns)), shape=(self.ndof, self.ndof)).tocsr()

    def _scatter(self, local) -> np.ndarray:
        return np.bincount(self.triangles.ravel(), weights=np.asarray(local).ravel(), minlength=self.ndof)

    def _diffusion(self, a):
        aq = np.einsum("qi,ti->tq", TRIANGLE_BARYCENTRIC, a[self.triangles])
        try:
            with np.errstate(over="raise", invalid="raise"):
                exp_a = np.exp(aq)
        except FloatingPointError as error:
            raise ValueError("The interpolated log coefficient has nonfinite exponential") from error
        if np.any(exp_a <= 0):
            raise ValueError("The diffusion coefficient underflowed to zero")
        integrated = self.areas * (exp_a @ TRIANGLE_WEIGHTS)
        diffusion = self._assemble(integrated[:, None, None]*self._gradient_gram)
        if not np.isfinite(diffusion.data).all():
            raise ValueError("The diffusion stiffness overflowed")
        return diffusion, exp_a

    def _load(self, forcing) -> np.ndarray:
        points = self.quadrature_coordinates
        values = forcing(points[..., 0], points[..., 1]) if callable(forcing) else forcing
        try:
            values = np.broadcast_to(np.asarray(values, dtype=np.float64), points.shape[:2])
        except ValueError as error:
            raise ValueError("forcing must broadcast to triangle quadrature points") from error
        if not np.isfinite(values).all():
            raise ValueError("forcing must be finite at every quadrature point")
        return self._scatter(self.areas[:, None] * np.einsum("tq,q,qi->ti", values, TRIANGLE_WEIGHTS, TRIANGLE_BARYCENTRIC))

    def _reaction(self, state, *, jacobian=False):
        uq = np.einsum("qi,ti->tq", TRIANGLE_BARYCENTRIC, state[self.triangles])
        with np.errstate(over="ignore", invalid="ignore"):
            residual = self._scatter(self.areas[:, None]*np.einsum("tq,q,qi->ti", uq**3, TRIANGLE_WEIGHTS, TRIANGLE_BARYCENTRIC))
            if not jacobian:
                return residual
            local = self.areas[:, None, None]*np.einsum("tq,q,qi,qj->tij", 3*uq**2, TRIANGLE_WEIGHTS,
                                                         TRIANGLE_BARYCENTRIC, TRIANGLE_BARYCENTRIC)
        return residual, self._assemble(local)

    def _factorize(self, matrix):
        self.counters["factorizations"] += 1
        try:
            return splu(matrix[self.interior][:, self.interior].tocsc())
        except RuntimeError as error:
            raise RuntimeError("NRD Jacobian factorization failed") from error

    def solve(self, a, forcing=None):
        started = time.perf_counter()
        before = self.counters.copy()
        self.counters["forward_solves"] += 1
        a = self._field(a, "a")
        self._factorization = None
        self._cached_a = self._cached_state = None
        diffusion, exp_a = self._diffusion(a)
        load = self._load(self.forcing if forcing is None else forcing)
        rhs_norm = np.linalg.norm(load[self.interior])
        if not np.isfinite(rhs_norm):
            raise ValueError("The forcing load norm must be finite")
        tolerance = max(self.absolute_tolerance, self.relative_tolerance*rhs_norm)
        state = np.zeros(self.ndof, dtype=np.float64)
        iterations = backtracks = 0
        residual = -load[self.interior]
        norm = np.linalg.norm(residual)
        while norm > tolerance:
            if iterations >= self.max_iterations:
                raise RuntimeError(f"NRD Newton did not converge after {iterations} iterations: residual={norm:.6e}")
            _, reaction_jacobian = self._reaction(state, jacobian=True)
            factorization = self._factorize(diffusion + reaction_jacobian)
            self.counters["linear_solves"] += 1
            step = factorization.solve(-residual)
            if not np.isfinite(step).all():
                raise RuntimeError("NRD Newton produced a nonfinite step")
            damping = 1.0
            for trial in range(31):
                candidate = state.copy()
                candidate[self.interior] += damping*step
                candidate_residual = (diffusion @ candidate + self._reaction(candidate) - load)[self.interior]
                candidate_norm = np.linalg.norm(candidate_residual)
                if np.isfinite(candidate_norm) and (candidate_norm <= (1-1e-4*damping)*norm or candidate_norm <= tolerance):
                    break
                damping *= 0.5
            else:
                raise RuntimeError("NRD Newton line search failed to decrease the residual")
            state, residual, norm = candidate, candidate_residual, candidate_norm
            iterations += 1
            backtracks += trial
            self.counters["newton_iterations"] += 1
        self._cached_a, self._cached_state = a.copy(), state.copy()
        self._cached_diffusion, self._cached_exp = diffusion, exp_a
        quality = {key: self.counters[key]-before[key] for key in self.counters}
        quality.update(absolute_residual=float(norm), relative_residual=float(norm/max(rhs_norm, np.finfo(float).tiny)),
                       iterations=iterations, backtracking_steps=backtracks, converged=True,
                       used_fallback=False, solver="damped_Newton_scipy_splu", wall_seconds=time.perf_counter()-started)
        return state.reshape(self.n, self.n), quality

    def _linearization(self, a, state):
        matches = (self._cached_a is not None and np.array_equal(a, self._cached_a) and np.array_equal(state, self._cached_state))
        if not matches:
            self._cached_diffusion, self._cached_exp = self._diffusion(a)
            self._cached_a, self._cached_state = a.copy(), state.copy()
            self._factorization = None
        if self._factorization is None:
            _, reaction_jacobian = self._reaction(state, jacobian=True)
            self._cached_jacobian = self._cached_diffusion + reaction_jacobian
            if not np.isfinite(self._cached_jacobian.data).all():
                raise ValueError("The state linearization has a nonfinite Jacobian")
            self._factorization = self._factorize(self._cached_jacobian)
        return self._factorization, self._cached_exp

    def tangent(self, a, direction, state=None):
        started = time.perf_counter()
        before = self.counters.copy()
        a, direction = self._field(a, "a"), self._field(direction, "direction")
        if state is None:
            state, _ = self.solve(a)
        state = self._state(state)
        factorization, exp_a = self._linearization(a, state)
        vq = np.einsum("qi,ti->tq", TRIANGLE_BARYCENTRIC, direction[self.triangles])
        factor = self.areas*np.einsum("tq,tq,q->t", exp_a, vq, TRIANGLE_WEIGHTS)
        grad_u = np.einsum("ti,tij->tj", state[self.triangles], self.basis_gradients)
        rhs = -self._scatter(factor[:, None]*np.einsum("tij,tj->ti", self.basis_gradients, grad_u))
        value = np.zeros(self.ndof)
        value[self.interior] = factorization.solve(rhs[self.interior])
        self.counters["tangent_solves"] += 1
        self.counters["linear_solves"] += 1
        if not np.isfinite(value).all():
            raise RuntimeError("NRD tangent solve produced nonfinite values")
        residual = (self._cached_jacobian @ value - rhs)[self.interior]
        norm = np.linalg.norm(residual)
        rhs_norm = np.linalg.norm(rhs[self.interior])
        if not np.isfinite(norm) or not np.isfinite(rhs_norm) or norm > max(self.absolute_tolerance, self.relative_tolerance*rhs_norm):
            raise RuntimeError("NRD tangent residual failed the requested tolerance")
        quality = {key: self.counters[key]-before[key] for key in self.counters}
        quality.update(absolute_residual=float(norm), relative_residual=float(norm/max(rhs_norm, np.finfo(float).tiny)),
                       iterations=1, used_fallback=False, solver="scipy_splu_exact_discrete_tangent", wall_seconds=time.perf_counter()-started)
        return value.reshape(self.n, self.n), quality

    def adjoint(self, a, state, state_gradient):
        a, state = self._field(a, "a"), self._state(state)
        state_gradient = self._field(state_gradient, "state_gradient")
        factorization, exp_a = self._linearization(a, state)
        dual = np.zeros(self.ndof)
        dual[self.interior] = factorization.solve(state_gradient[self.interior], trans="T")
        self.counters["adjoint_solves"] += 1
        self.counters["linear_solves"] += 1
        residual = (self._cached_jacobian.T @ dual-state_gradient)[self.interior]
        norm, rhs_norm = np.linalg.norm(residual), np.linalg.norm(state_gradient[self.interior])
        if not np.isfinite(norm) or not np.isfinite(rhs_norm) or norm > max(self.absolute_tolerance, self.relative_tolerance*rhs_norm):
            raise RuntimeError("NRD adjoint residual failed the requested tolerance")
        grad_u = np.einsum("ti,tij->tj", state[self.triangles], self.basis_gradients)
        grad_dual = np.einsum("ti,tij->tj", dual[self.triangles], self.basis_gradients)
        contraction = np.einsum("ti,ti->t", grad_u, grad_dual)
        coefficient = np.einsum("tq,q,qi->ti", exp_a, TRIANGLE_WEIGHTS, TRIANGLE_BARYCENTRIC)
        result = -self._scatter(self.areas[:, None]*contraction[:, None]*coefficient)
        if not np.isfinite(result).all():
            raise RuntimeError("NRD adjoint produced nonfinite values")
        return result.reshape(self.n, self.n)
