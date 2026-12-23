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
CHORD_POINT = "transported_chord"
DT_POINT = "gaussian_reference"
LINEARIZATION_POINTS = (CHORD_POINT, DT_POINT)
ALGORITHM_VERSIONS = {point: point for point in LINEARIZATION_POINTS}
ARM_POINTS = {"diol": CHORD_POINT, "diol_dt": DT_POINT, "output": None}
LEGACY_DT_VERSION = "gaussian_reference_v2"


def canonical_algorithm(record: dict) -> dict:
    """Read the previous DT label without modifying saved checkpoint or SU2 evidence."""
    if (record.get("linearization_point") == DT_POINT
            and record.get("algorithm_version") == LEGACY_DT_VERSION):
        return {**record, "algorithm_version": DT_POINT}
    return record


def training_point(method: str, requested: str | None = None) -> str | None:
    """Resolve a training arm to its unique reference rule."""
    if method not in ARM_POINTS:
        raise ValueError(f"Unsupported transport derivative method: {method}")
    point = ARM_POINTS[method]
    if requested is not None and requested != point:
        raise ValueError("Training algorithm config differs: transported_chord supports only --arm diol, "
                         "gaussian_reference only --arm diol_dt, and output has no derivative rule")
    return point


def ou_pair_parameters(archive) -> dict[str, float]:
    """Pair scales from the OU time; archive half_step is not h_t/2."""
    time = float(archive["training_time"])
    if not math.isfinite(time) or time <= 0:
        raise ValueError("Training OU time must be finite and positive")
    rho, beta = math.exp(-time), math.sqrt(-math.expm1(-2*time))
    if (not math.isclose(float(archive["rho"]), rho, rel_tol=1e-12)
            or not math.isclose(float(archive["beta"]), beta, rel_tol=1e-12)):
        raise ValueError("OU time, rho and beta disagree")
    return {"training_time": time, "h_t": math.sqrt(2)*beta,
            "q_t": math.sqrt((1+rho*rho)/2)}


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


def prepare_transport_edges(path: Path, transport: dict, *, method: str,
                            linearization_point: str | None = None) -> dict[str, np.ndarray]:
    """Prepare the rescaled reference, full direction and pressure difference.

    Both arms evaluate the surrogate derivative at T((z_j + z_k)/(2 q_t)).
    The DT arm uses the transported tangent and the chord arm uses x_k - x_j.
    Neither direction contains an extra 1/q_t.
    """
    if method not in ("diol", "diol_dt"):
        raise ValueError("Unsupported transport derivative method")
    point = training_point(method, linearization_point)
    arrays = {}
    with np.load(path, allow_pickle=False) as archive:
        pair = ou_pair_parameters(archive)
        latent = {s: np.asarray(archive[f"latent_{s}"], dtype=np.float64) for s in ENDPOINTS}
        pressure = {s: np.asarray(archive[f"pressure_{s}"], dtype=np.float64) for s in ENDPOINTS}
        geometries = {s: np.asarray(archive[f"geometry_{s}"], dtype=np.float64) for s in ENDPOINTS}
        for suffix in ENDPOINTS:
            z = latent[suffix]
            geometry = geometries[suffix]
            if (z.ndim != 2 or z.shape[1] != len(transport["basis"])
                    or not np.isfinite(z).all() or not np.isfinite(pressure[suffix]).all()
                    or not np.allclose(evaluate_transport(z, **transport), geometry,
                                       rtol=0, atol=GEOMETRY_ATOL)):
                raise ValueError("Latent transport does not reconstruct the stored endpoint geometry")
        for left, right in (("center", "minus"), ("center", "plus"), ("minus", "plus")):
            tag = f"{left}_{right}"
            location = (latent[left] + latent[right]) / (2 * pair["q_t"])
            geometry = evaluate_transport(location, **transport)
            if point == "gaussian_reference":
                direction = transport_jvp(location, latent[right] - latent[left],
                                          basis=transport["basis"], bound=transport["bound"])
            else:
                direction = geometries[right] - geometries[left]
            target = pressure[right] - pressure[left]
            reference_name = "Gaussian-reference" if point == "gaussian_reference" else "Transported-chord"
            if any(not np.isfinite(value).all() for value in (geometry, direction, target)):
                raise ValueError(f"Nonfinite {reference_name} edge {tag}; no groups were discarded")
            invalid = np.flatnonzero(np.any(geometry[:, 0] <= geometry[:, 1], axis=1))
            if len(invalid):
                raise ValueError(f"Nonpositive {reference_name} thickness on edge {tag}, "
                                 f"group {int(invalid[0])}; no groups were discarded")
            arrays[f"edge_location_{tag}"] = geometry
            arrays[f"edge_direction_{tag}"] = direction
            arrays[f"edge_target_{tag}"] = target
    return arrays
