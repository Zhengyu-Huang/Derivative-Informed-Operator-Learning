"""Discrete NACA shape transport fitted to authenticated training geometries.

At fixed surface x coordinates, Hicks--Henne deformation and canonical-grid
interpolation are affine in the physical amplitudes. Recovering that map from
the stored training endpoints preserves the actual mesh interpolation. The
Gaussian-to-amplitude probit map and its directional derivative are analytic.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr

ENDPOINTS = ("center", "minus", "plus")
GEOMETRY_ATOL = 2e-8
MAX_CONDITION = 1e8


def evaluate_transport(latent, *, baseline, basis, bound):
    latent = np.asarray(latent, dtype=np.float64)
    amplitudes = float(bound) * (2.0 * ndtr(latent) - 1.0)
    return np.asarray(baseline) + np.einsum("...d,dcn->...cn", amplitudes, basis)


def transport_jvp(latent, direction, *, basis, bound):
    latent, direction = np.asarray(latent, dtype=np.float64), np.asarray(direction, dtype=np.float64)
    if latent.shape != direction.shape:
        raise ValueError("Transport latent and direction must have matching shapes")
    amplitude_direction = 2.0 * float(bound) / math.sqrt(2.0 * math.pi) * np.exp(-0.5 * latent**2) * direction
    return np.einsum("...d,dcn->...cn", amplitude_direction, basis)


def fit_geometry_transport(path: Path) -> tuple[dict, dict]:
    """Fit only the three training neighbors; never use the latent base."""
    with np.load(path, allow_pickle=False) as archive:
        amplitudes = np.concatenate([archive[f"amplitude_{s}"] for s in ENDPOINTS]).astype(np.float64)
        geometry = np.concatenate([archive[f"geometry_{s}"] for s in ENDPOINTS]).astype(np.float64)
        bound = float(archive["uniform_bound_chords"])
    if (amplitudes.ndim != 2 or geometry.ndim != 3 or geometry.shape[1] != 3
            or len(amplitudes) != len(geometry) or not math.isfinite(bound) or bound <= 0
            or not np.isfinite(amplitudes).all() or not np.isfinite(geometry).all()):
        raise ValueError("Invalid amplitude/geometry data for the discrete transport")
    design = np.column_stack((np.ones(len(amplitudes)), amplitudes / bound))
    fitted, _, rank, singular = np.linalg.lstsq(design, geometry.reshape(len(geometry), -1), rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Training geometry transport fit is rank deficient")
    condition = float(singular[0] / singular[-1])
    if not math.isfinite(condition) or condition > MAX_CONDITION:
        raise ValueError("Training geometry transport fit is ill-conditioned")
    baseline = fitted[0].reshape(geometry.shape[1:])
    basis = fitted[1:].reshape(amplitudes.shape[1], *geometry.shape[1:]) / bound
    if np.max(np.abs(geometry[:, 2] - geometry[0, 2])) > GEOMETRY_ATOL:
        raise ValueError("Hicks--Henne transport requires fixed canonical x coordinates")
    # Eliminate roundoff from the mathematically fixed x channel.
    baseline[2] = geometry[0, 2]
    basis[:, 2] = 0.0
    reconstructed = baseline + np.einsum("nd,dcp->ncp", amplitudes, basis)
    max_error = float(np.max(np.abs(reconstructed - geometry)))
    if max_error > GEOMETRY_ATOL:
        raise ValueError(f"Training geometries do not admit the affine transport: max error {max_error}")
    transport = {"baseline": baseline, "basis": basis, "bound": bound}
    digest = hashlib.sha256()
    for key in ("baseline", "basis", "bound"):
        array = np.ascontiguousarray(np.asarray(transport[key], dtype="<f8"))
        digest.update(key.encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    record = {"kind": "training_endpoint_affine_geometry_then_analytic_probit_DT",
              "fit_rank": int(rank), "condition_number": condition,
              "maximum_training_geometry_error": max_error,
              "geometry_absolute_tolerance": GEOMETRY_ATOL, "transport_sha256": digest.hexdigest()}
    return transport, record


def prepare_dt_edges(path: Path, transport: dict) -> dict[str, np.ndarray]:
    """Build three latent-midpoint DT directions and matching half Cp differences."""
    arrays = {}
    with np.load(path, allow_pickle=False) as archive:
        latent = {s: np.asarray(archive[f"latent_{s}"], dtype=np.float64) for s in ENDPOINTS}
        pressure = {s: np.asarray(archive[f"pressure_{s}"], dtype=np.float64) for s in ENDPOINTS}
        for suffix in ENDPOINTS:
            z = latent[suffix]
            geometry = np.asarray(archive[f"geometry_{suffix}"], dtype=np.float64)
            if (z.ndim != 2 or z.shape[1] != len(transport["basis"])
                    or not np.isfinite(z).all() or not np.isfinite(pressure[suffix]).all()
                    or not np.allclose(evaluate_transport(z, **transport), geometry,
                                       rtol=0, atol=GEOMETRY_ATOL)):
                raise ValueError("Latent transport does not reconstruct the stored endpoint geometry")
        for left, right in (("center", "minus"), ("center", "plus"), ("minus", "plus")):
            midpoint = 0.5 * (latent[left] + latent[right])
            tag = f"{left}_{right}"
            arrays[f"dt_location_{tag}"] = evaluate_transport(midpoint, **transport)
            arrays[f"dt_direction_{tag}"] = transport_jvp(
                midpoint, 0.5 * (latent[left] - latent[right]),
                basis=transport["basis"], bound=transport["bound"])
            arrays[f"dt_target_{tag}"] = 0.5 * (pressure[left] - pressure[right])
    return arrays
