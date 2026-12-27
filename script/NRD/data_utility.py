"""NRD inputs, Gaussian sampling, observations and data access.

The parameter has every P1 nodal degree of freedom, including the boundary.
Whitening is a factorization of the discrete covariance, not a KL truncation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from numbers import Real
from pathlib import Path

import numpy as np
import scipy
from scipy import linalg, sparse
from scipy.sparse.linalg import splu

DEFAULT_CONFIG = Path(__file__).with_name("configs") / "nrd_triples.json"
PROBLEM = "nonlinear_reaction_diffusion"
NEIGHBOR_ONLY_CONSTRUCTION = "three_OU_neighbors_without_base"
PROTOCOL = "arm_specific_validation_normalized_FE_L2_test_v1"

MAIN_NAME = "m3_t2p5e-3_val512_test512_d1e-3"
DEFAULT_ROOT = f"data/NRD/data/{MAIN_NAME}"
DEFAULT_DATA = Path(__file__).resolve().parents[2] / DEFAULT_ROOT
DATA_ROOT = DEFAULT_DATA.parent
_CASE = re.compile(r"m\d+_t\d+(?:p\d+)?e[+-]?\d+_val512_test512_d1e-3")
_OLD_VERSION = "gaussian_reference_v2"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _valid_count(value, minimum=0):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


# Dataset locations, including the shared FNO baseline and archived paths.
def case_name(M=3, t=2.5e-3):
    _require(_valid_count(M, 2), "--M must be an integer >= 2")
    _require(not isinstance(t, bool) and math.isfinite(t) and t > 0, "--t must be finite and positive")
    token = format(Decimal(str(t)).normalize(), "e").replace(".", "p").replace("+", "")
    return f"m{M}_t{token}_val512_test512_d1e-3"


def resolve_data_dir(data_dir=None, M=None, t=None):
    """Select a case by its sampling parameters, or validate an explicit path."""
    name = case_name(3 if M is None else M, 2.5e-3 if t is None else t)
    root = Path(data_dir).resolve() if data_dir is not None else DATA_ROOT / name
    config = root / "triples_config.input.json"
    if (M is not None or t is not None) and config.is_file():
        data = read_json(config)["data"]
        if M is not None and data.get("neighbors_per_center", 3) != M:
            raise ValueError("--M differs from the dataset contract in " + str(root))
        if t is not None and not math.isclose(data["triple_dataset"]["train_time"], t, rel_tol=1e-12):
            raise ValueError("--t differs from the dataset contract in " + str(root))
    return root


def is_main(source):
    return Path(source).name == MAIN_NAME


def fno_root(source):
    return Path(source).parent / "fno"


def baseline_training_root(source):
    source = Path(source)
    return (fno_root(source) if _CASE.fullmatch(source.name) else source) / "training"


def raw_path(source, relative):
    """Resolve a manifest entry without changing the sealed logical filename."""
    source, relative = Path(source), Path(relative)
    if is_main(source) and relative.parts[:1] == ("validation_output",):
        return fno_root(source).joinpath("validation", *relative.parts[1:])
    return source / relative


def subset_path(subsets_root, relative):
    root, relative = Path(subsets_root), Path(relative)
    if (root.name == "subsets" and is_main(root.parent) and len(relative.parts) >= 2
            and relative.parts[0].startswith("x") and relative.parts[1] == "output"):
        root = fno_root(root.parent) / "subsets"
    return root / relative


def saved_path(path, *, legacy=False):
    """Translate old absolute paths at read time. Never reserialize a signed record."""
    original = Path(path)
    if not original.is_absolute():
        return original
    for idx, component in enumerate(original.parts):
        name = component.removesuffix("_diol")
        if _CASE.fullmatch(name):
            break
    else:
        return original
    source = Path(*original.parts[:idx], name)
    if component != name and not source.exists() and source.with_name(component).exists():
        return original
    tail = original.parts[idx + 1:]
    if tail[:1] == (_OLD_VERSION,):
        tail = tail[1:]
        if tail[:1] == ("training_" + _OLD_VERSION,):
            tail = ("training", *tail[1:])
        elif tail[:1] == ("figures",):
            tail = ("pipeline", "original_figures", *tail[1:])
        elif tail[:1] == ("replots",):
            tail = ("figures", *tail[1:])
        return source.joinpath(*tail)
    if tail[:1] == ("subsets",):
        return subset_path(source / "subsets", Path(*tail[1:]))
    if (is_main(source) and tail[:1] == ("training",)
            and ((legacy and len(tail) == 1) or tail[2:3] == ("output",))):
        return fno_root(source).joinpath(*tail)
    return raw_path(source, Path(*tail))


def relocate_records(obj, *, legacy=False):
    """Resolve filenames (including keys in digest maps) in a copy of a record."""
    if isinstance(obj, str):
        if "_val512_test512_d1e-3" in obj and Path(obj).is_absolute():
            return str(saved_path(obj, legacy=legacy))
    elif isinstance(obj, dict):
        return {relocate_records(k, legacy=legacy): relocate_records(v, legacy=legacy)
                for k, v in obj.items()}
    elif isinstance(obj, (tuple, list)):
        return type(obj)(relocate_records(v, legacy=legacy) for v in obj)
    return obj


# Training groups, validation splits and centered test differences.
def training_group_size(config):
    """Number of OU endpoints; old manifests without the field mean M=3."""
    count = config.get("data", {}).get("neighbors_per_center", 3)
    _require(_valid_count(count, 2), "neighbors_per_center must be an integer >= 2")
    return count


def training_construction(count):
    return NEIGHBOR_ONLY_CONSTRUCTION if count == 3 else "OU_neighbors_without_base"


def split_group_size(config, split):
    if split in ("train", "validation"):
        return training_group_size(config)
    _require(split in ("validation_output", "test"), f"Unknown data split: {split}")
    return 3


def normalized_protocol(config):
    return config.get("data", {}).get("triple_dataset", {}).get("heldout_protocol") == PROTOCOL


def dataset_arms(config):
    """Omitted arm selection retains the historical two-method data layout."""
    arms = config.get("data", {}).get("triple_dataset", {}).get("arms", ["diol", "output"])
    if not isinstance(arms, (list, tuple)) or tuple(arms) not in (("diol",), ("diol", "output")):
        raise ValueError("Dataset arms must be ['diol'] or ['diol', 'output']")
    return tuple(arms)


def split_names(config):
    _require(normalized_protocol(config), "Expected arm-specific validation and normalized centered test data")
    if dataset_arms(config) == ("diol",):
        return ("train", "validation", "test")
    return ("train", "validation", "validation_output", "test")


def mass_norm(value, mass):
    flat = np.asarray(value, dtype=np.float64).reshape(-1)
    return float(np.sqrt(max(0., flat @ (mass @ flat))))


def normalized_test(center, raw_direction, mass, distance):
    norm = mass_norm(raw_direction, mass)
    _require(np.isfinite(norm) and norm > np.finfo(np.float64).eps, "Cannot normalize a zero/nonfinite prior direction")
    direction = np.asarray(raw_direction, dtype=np.float64) / norm
    fields = np.stack((center, center - .5 * distance * direction, center + .5 * distance * direction))
    actual = mass_norm(fields[2] - fields[1], mass)
    _require(np.isclose(actual, distance, rtol=1e-10, atol=1e-14), "Incorrect centered parameter distance")
    return fields


def test_references(fields, states, mass):
    """All subtraction precedes any float32 conversion."""
    fields, states = np.asarray(fields, dtype=np.float64), np.asarray(states, dtype=np.float64)
    delta = fields[:, 2] - fields[:, 1]
    distance = np.array([mass_norm(v, mass) for v in delta])
    _require(np.isfinite(distance).all() and np.all(distance > 0), "Invalid centered parameter distance")
    scale = distance[:, None, None]
    return {"direction_center": delta / scale,
            "state_derivative_center": (states[:, 2] - states[:, 1]) / scale,
            "endpoint_distance": distance}


def training_contract(config):
    """Fields that must match the data used by a trained model."""
    settings = config["data"]["triple_dataset"]
    contract = {key: settings[key] for key in ("training_construction", "train_time", "validation_time")}
    contract.update(output_training_selection="first_neighbor_of_independent_triples",
                    heldout_protocol=settings.get("heldout_protocol"), test_distance=settings["test_distance"],
                    validation_output_construction="independent_first_neighbors_grouped_for_storage")
    count = training_group_size(config)
    if count != 3:
        contract["neighbors_per_center"] = count
    return contract


def validate_training_construction(config):
    """Require neighbor-only supervision, retaining the legacy M=3 spelling."""
    construction = config["data"].get("triple_dataset", {}).get("training_construction")
    if construction != training_construction(training_group_size(config)):
        raise ValueError("Training requires OU neighbors without a base input and matching group size")


PAPER_SCALES = (0.25, 0.5, 1, 2)
PAPER_SEEDS = tuple(range(20260920, 20260925))
SUPPORTED_SCALES = (*PAPER_SCALES, 4, 8)


def normalize_scale(value):
    """Keep fractional scales and use integer labels for whole multiples."""
    message = f"Scale must be a number in {SUPPORTED_SCALES}"
    _require(isinstance(value, Real) and not isinstance(value, bool) and value in SUPPORTED_SCALES, message)
    return float(value) if value < 1 else int(value)


def normalize_scales(values):
    """Normalize a nonempty, duplicate-free selection without reordering it."""
    scales = tuple(normalize_scale(value) for value in values)
    _require(scales and len(set(scales)) == len(scales), "Choose a nonempty selection of unique scales")
    return scales


def scale_label(value):
    """Return the suffix used by paths such as x0.25, x0.5 and x1."""
    return str(normalize_scale(value))


def scaled_triple_count(base, scale):
    """Scale a positive integer count without rounding fractional counts."""
    _require(_valid_count(base, 1), "The base triple count must be a positive integer")
    numerator, denominator = normalize_scale(scale).as_integer_ratio()
    if base % denominator:
        condition = "even" if denominator == 2 else f"divisible by {denominator}"
        raise ValueError(f"The base triple count must be {condition}")
    return base * numerator // denominator


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _replace_with_retry(source, destination):
    """Retry Windows sharing violations without losing the previous file."""
    delay = 0.01
    for attempt in range(50):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 49:
                raise
            time.sleep(delay)
            delay = min(2 * delay, 0.1)


@contextmanager
def _atomic_file(path, mode, *, staging=None):
    """Replace a file only after writing succeeds. Subset writes also sync to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if staging is None:
        fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    else:
        staging.mkdir(exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix="pending-", suffix=".tmp", dir=staging)
    try:
        with os.fdopen(fd, mode, encoding=None if "b" in mode else "utf-8") as handle:
            yield handle
            if staging is not None:
                handle.flush()
                os.fsync(handle.fileno())
        _replace_with_retry(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def atomic_write_json(path, value, *, staging=None):
    with _atomic_file(path, "w", staging=staging) as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def atomic_write_npz(path, **arrays):
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    for key, value in arrays.items():
        _require(not value.dtype.hasobject, f"Object array is not supported: {key}")
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError(f"Nonfinite array: {key}")
    with _atomic_file(path, "wb") as handle:
        np.savez_compressed(handle, **arrays)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _checked_arrays(path, layouts, start, stop):
    """Decompress a shard once and check its published layout and sample order."""
    arrays = load_npz(path)
    _require(arrays.keys() == layouts.keys(), f"Array inventory differs from the manifest: {path}")
    for key, value in arrays.items():
        layout = layouts[key]
        if (list(value.shape) != layout["shape"] or str(value.dtype) != layout["dtype"]
                or not np.isfinite(value).all()):
            raise ValueError(f"Invalid {key} array layout or values: {path}")
    _require(np.array_equal(arrays["ids"], np.arange(start, stop)), f"Sample IDs disagree with shard bounds: {path}")
    return arrays


def load_config(path=DEFAULT_CONFIG):
    return validate_config(read_json(path))


def _validate_prior(prior):
    for key in ("omega", "rho"):
        _require(np.isfinite(prior[key]) and prior[key] > 0, f"prior.{key} must be positive")
    _require(prior["boundary"] in ("robin", "neumann"), "Unsupported prior boundary condition")
    if prior["boundary"] == "robin":
        denominator = prior["robin_denominator"]
        _require(np.isfinite(denominator) and denominator > 0, "robin_denominator must be finite and positive")


def validate_config(config):
    """Reject configurations whose declared mathematics differs from this solver."""
    _require(config.get("problem") == PROBLEM, "Expected an NRD config, legacy Darcy data/configs cannot be reused.")
    pde, prior, data = config["pde"], config["prior"], config["data"]
    inverse, obs = config["inverse"], config["observation"]
    cells = pde["cells_per_axis"]
    _require(_valid_count(cells, 2), "cells_per_axis must be an integer >= 2")
    required_pde = {
        "equation": "-div(exp(a)*grad(u)) + u^3 = f",
        "state_boundary": "homogeneous_dirichlet_all_sides",
        "discretization": "triangular_P1",
        "coefficient_discretization": "exp_of_P1_log_diffusivity_at_quadrature_points",
        "triangle_diagonal": "lower_left_to_upper_right",
        "quadrature": "Dunavant_degree5_positive_seven_point",
        "array_axes": ["x", "y"], "flatten_order": "C", "dtype": "float64",
        "domain": [[0., 1.], [0., 1.]],
    }
    for key, expected in required_pde.items():
        _require(pde.get(key) == expected, f"Unsupported pde.{key}, expected {expected}")
    _require(inverse["parameter_dimension"] == (cells + 1)**2, "Expected one parameter per P1 node")
    make_forcing(pde["source"])

    _validate_prior(prior)
    _require(prior["parameterization"] == "full_P1", "Expected a full P1 parameter field")
    _require(prior["mean"] == 0, "Expected a centered Gaussian prior")
    _require(prior["power"] == 2 and prior.get("truncation") is None, "Expected full inverse-square covariance")
    _require(np.isfinite(data["ou_time"]) and data["ou_time"] > 0, "ou_time must be positive")
    _require(_valid_count(config["seed"]), "seed must be a nonnegative integer")
    for key in ("center_pool_size", "centers_with_neighbors", "validation_triples", "test_centers", "shard_size"):
        minimum = 1 if key == "shard_size" else 0
        _require(_valid_count(data[key], minimum), f"data.{key} must be an integer >= {minimum}")
    validate_training_construction(config)
    if dataset_arms(config) == ("diol",):
        count = data["triple_dataset"].get("validation_output_triples")
        _require(_valid_count(count) and count == 0, "DIOL-only data requires validation_output_triples=0")
    groups = data["centers_with_neighbors"]
    _require(groups <= data["center_pool_size"], "OU triples must use centers in the training center pool")
    _require(data["training_state_noise"] == 0, "Expected noise-free training states")
    _require(data["training_forward_labels"] == training_group_size(config) * groups,
             "training_forward_labels does not match the generation budget")

    points = sensor_coordinates(config)
    _require(points.shape == (obs["count"], 2), "Observation count does not match the configured coordinates")
    _require(np.all((0 <= points) & (points <= 1)), "Invalid observation coordinates")
    _require(obs["noise_scale"] == "max_abs_clean_observations", "Unsupported noise convention")
    _require(np.isfinite(obs["noise_fraction"]) and obs["noise_fraction"] > 0, "noise_fraction must be positive")
    truth = inverse["truth"]
    _require(inverse["trials"] == 1 and truth["kind"] == "low_annulus_high_square",
             "Expected one fixed inclusion inverse problem")
    for key in ("annulus_value", "square_value", "background"):
        _require(np.isfinite(truth[key]), f"inverse.truth.{key} must be finite")
    return config


def make_solver(config):
    from .fem_solver import NRDFEMSolver
    pde = config["pde"]
    return NRDFEMSolver(
        cells_per_axis=pde["cells_per_axis"], forcing=make_forcing(pde["source"]),
        relative_tolerance=pde["relative_tolerance"],
        absolute_tolerance=pde["absolute_tolerance"], max_iterations=pde["max_iterations"],
    )


def make_forcing(source):
    """Build the explicit Gaussian source frozen in the configuration."""
    _require(source["kind"] == "four_gaussian_bumps", "Unsupported NRD source kind")
    centers = np.asarray(source["centers"], dtype=float)
    amplitudes = np.broadcast_to(np.asarray(source["amplitudes"], dtype=float), (len(centers),))
    widths = np.broadcast_to(np.asarray(source["widths"], dtype=float), (len(centers),))
    _require(centers.shape == (4, 2) and np.isfinite(centers).all(), "Expected four finite 2D source centers")
    if not np.isfinite(amplitudes).all() or not np.isfinite(widths).all() or (widths <= 0).any():
        raise ValueError("Invalid Gaussian amplitudes/widths")

    def forcing(x, y):
        x, y = np.broadcast_arrays(x, y)
        result = np.zeros_like(x, dtype=float)
        for (cx, cy), amplitude, width in zip(centers, amplitudes, widths):
            result += amplitude * np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * width**2))
        return result
    return forcing


def boundary_mass_matrix(nodes_per_axis):
    """Exact P1 boundary mass matrix on all four edges."""
    n = nodes_per_axis
    grid = np.arange(n * n).reshape(n, n)
    edges = np.concatenate([np.stack((edge[:-1], edge[1:]), axis=1)
                            for edge in (grid[0], grid[-1], grid[:, 0], grid[:, -1])])
    local = np.array([[2., 1.], [1., 2.]]) / (6 * (n - 1))
    rows = np.repeat(edges, 2, axis=1).ravel()
    cols = np.tile(edges, (1, 2)).ravel()
    return sparse.coo_matrix((np.tile(local.ravel(), len(edges)), (rows, cols)),
                             shape=(n * n, n * n)).tocsr()


class GaussianFEMPrior:
    """Coefficient covariance A^-1 M A^-T, with A=omega M+rho K+beta B.

    A banded Cholesky M=L L^T gives a=A^-1 L xi for xi~N(0,I).
    This preserves the consistent FE mass matrix and all parameter modes.
    """

    def __init__(self, solver, config):
        prior = config.get("prior", config)
        self.nodes_per_axis = len(solver.nodes)
        self.shape = (self.nodes_per_axis,) * 2
        self.dimension = self.nodes_per_axis**2
        self.mass = sparse.csr_matrix(solver.mass_matrix)
        _validate_prior(prior)
        omega, rho = float(prior["omega"]), float(prior["rho"])
        self.robin_coefficient = (np.sqrt(omega * rho) / float(prior["robin_denominator"])
                                  if prior["boundary"] == "robin" else 0.)
        self.A = (omega * self.mass + rho * solver.stiffness_matrix
                  + self.robin_coefficient * boundary_mass_matrix(self.nodes_per_axis)).tocsc()
        self._factor = splu(self.A)
        lower = sparse.tril(self.mass).tocoo()
        self.bandwidth = int(np.max(lower.row - lower.col))
        bands = np.zeros((self.bandwidth + 1, self.dimension))
        bands[lower.row - lower.col, lower.col] = lower.data
        self._cholesky_bands = linalg.cholesky_banded(bands, lower=True, check_finite=True)
        self.L = sparse.diags(
            [self._cholesky_bands[k, :self.dimension-k] for k in range(self.bandwidth + 1)],
            offsets=-np.arange(self.bandwidth + 1), shape=self.mass.shape, format="csr")

    def _flat(self, value):
        value = np.asarray(value, dtype=np.float64)
        if value.size != self.dimension or not np.isfinite(value).all():
            raise ValueError(f"Expected {self.dimension} finite parameter entries")
        return value.reshape(-1)

    def decode(self, xi):
        return self._factor.solve(self.L @ self._flat(xi)).reshape(self.shape)

    def encode(self, field):
        return linalg.solve_banded((self.bandwidth, 0), self._cholesky_bands,
                                  self.A @ self._flat(field), check_finite=True)

    def pullback(self, field_gradient):
        return np.asarray(self.L.T @ self._factor.solve(self._flat(field_gradient), trans="T"))

    def penalty(self, field):
        xi = self.encode(field)
        return 0.5 * float(xi @ xi)

    def sample(self, master_seed, stream, sample_id):
        return self.decode(standard_normal(master_seed, stream, sample_id, self.dimension))


def standard_normal(master_seed, stream, sample_id, size):
    if any(int(value) != value or value < 0 for value in (master_seed, stream, sample_id)):
        raise ValueError("RNG keys must be nonnegative integers")
    return np.random.default_rng(np.random.SeedSequence(
        [int(master_seed), int(stream), int(sample_id)])).standard_normal(size)


def ou_neighbors(prior, master_seed, streams, sample_id, time):
    """M conditionally independent OU neighbors; base is metadata only."""
    if (len(streams) < 3 or len(set(streams)) != len(streams)
            or isinstance(time, bool) or not np.isfinite(time) or time <= 0):
        raise ValueError("Neighbor-only sampling requires M+1 distinct streams (M>=2) and positive time")
    base = prior.sample(master_seed, streams[0], sample_id)
    innovations = np.stack([prior.sample(master_seed, stream, sample_id) for stream in streams[1:]])
    rho, beta = np.exp(-time), np.sqrt(-np.expm1(-2 * time))
    return rho * base[None] + beta * innovations, innovations, base


def observation_matrix(nodes, coordinates):
    """P1 evaluation with the same v00--v11 diagonal as the PDE mesh."""
    nodes = np.asarray(nodes, dtype=float)
    points = np.asarray(coordinates, dtype=float)
    n = len(nodes)
    _require(n >= 2 and np.allclose(nodes, np.linspace(0., 1., n)), "Expected a uniform unit-interval mesh")
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite observation coordinates [nobs,2]")
    _require(np.all((0 <= points) & (points <= 1)), "Observation coordinates must lie in [0,1]^2")
    local = points * (n - 1)
    cell = np.minimum(np.floor(local).astype(int), n - 2)
    s, t = (local - cell).T
    v00 = cell[:, 0] * n + cell[:, 1]
    lower = t <= s
    cols = np.stack([v00, np.where(lower, v00 + n, v00 + n + 1),
                     np.where(lower, v00 + n + 1, v00 + 1)], axis=1)
    weights = np.stack([np.where(lower, 1 - s, 1 - t),
                        np.where(lower, s - t, s), np.where(lower, t, t - s)], axis=1)
    return sparse.csr_matrix((weights.ravel(), (np.repeat(np.arange(len(points)), 3), cols.ravel())),
                             shape=(len(points), n * n))


def sensor_coordinates(config):
    observation = config.get("observation", config)
    if observation["layout"] == "tensor_grid":
        x, y = np.meshgrid(observation["x"], observation["y"], indexing="ij")
        return np.stack((x, y), axis=-1).reshape(-1, 2)
    if observation["layout"] == "explicit":
        return np.asarray(observation["coordinates"], dtype=np.float64)
    if observation["layout"] == "uniform_random":
        # Legacy RandomState is intentional when reproducing the referenced code's coordinates.
        return np.random.RandomState(observation["seed"]).uniform(
            observation["lower"], observation["upper"], size=(observation["count"], 2))
    raise ValueError("Unsupported observation layout; freeze exact coordinates or a generator seed")


def inclusion_truth(nodes, config):
    """V2 Figure 5: low annulus, high square, and intermediate background."""
    truth = config.get("inverse", config).get("truth", config)
    x, y = np.meshgrid(nodes, nodes, indexing="ij")
    cx, cy = truth["center"]
    radius2 = (x - cx)**2 + (y - cy)**2
    r0, r1 = truth["radii"]
    annulus = (radius2 >= r0**2) & (radius2 <= r1**2) & (x <= cx) & (y >= cy)
    left, right, bottom, top = truth["square"]
    square = (x >= left) & (x <= right) & (y >= bottom) & (y <= top)
    field = np.full(x.shape, truth["background"], dtype=np.float64)
    field[annulus] = truth["annulus_value"]
    field[square] = truth["square_value"]
    return field


def l2_norm_squared(state, solver):
    """Exact P1 L2 energy used by the v2 NRD output metric."""
    state = np.asarray(state).reshape(-1)
    return float(state @ (solver.mass_matrix @ state))


@contextmanager
def _exclusive_lock(root):
    """OS lock survives crashes without a stale ownership flag."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".generation.lock").open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Another process owns this NRD output directory") from error
        try:
            yield
        finally:
            handle.seek(0)
            if sys.platform == "win32":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def authenticate_dataset(root):
    root = Path(root).resolve()
    envelope = read_json(root / "triples_protocol.json")
    manifest = read_json(root / "triples_manifest.json")
    if (canonical_hash(envelope["protocol"]) != envelope["protocol_hash"]
            or manifest["protocol_hash"] != envelope["protocol_hash"]
            or manifest["status"] != "complete"):
        raise ValueError("Training requires an authenticated, complete triple dataset")
    config = read_json(root / "triples_config.input.json")
    validate_training_construction(config)
    _require(config == envelope["protocol"]["config"], "Triple input configuration differs from its frozen protocol")
    return manifest, config, {
        "manifest_sha256": file_sha256(root / "triples_manifest.json"),
        "protocol_sha256": file_sha256(root / "triples_protocol.json"),
        "protocol_hash": envelope["protocol_hash"],
    }


def normalization_statistics(fields, states):
    """Population statistics from this arm's actual training labels only."""
    result = {}
    for prefix, values in (("input", fields), ("output", states)):
        total = total_squared = 0.
        count = 0
        for start in range(0, len(values), 64):
            block = np.asarray(values[start:start+64], dtype=np.float64)
            total += float(block.sum())
            total_squared += float(np.square(block).sum())
            count += block.size
        mean = total / count
        result[f"{prefix}_mean"] = mean
        result[f"{prefix}_scale"] = max(float(np.sqrt(max(0., total_squared/count-mean**2))), 1e-6)
    return result


SUBSET_SCALES = (.25, .5, 1, 2)
SUBSET_ARMS = ("diol", "output")
SUBSET_SPLITS = ("train", "validation", "test")


# Public subset access. Load the storage code only when a subset is requested.
def plan_subsets(data_dir, output_dir=None, *, scales=SUBSET_SCALES, base_diol_triples=None,
                 validation_triples=None, test_triples=None):
    """Read-only authenticated plan for equal-label, nested materialized subsets."""
    from .subsets import make_plan
    return make_plan(data_dir, output_dir, scales, base_diol_triples, validation_triples, test_triples)


def build_subsets(data_dir, output_dir=None, *, scales=SUBSET_SCALES, base_diol_triples=None,
                  validation_triples=None, test_triples=None):
    """Store the nested FNO and DIOL-FNO training budgets without new solves."""
    from .subsets import materialize
    planned = plan_subsets(data_dir, output_dir, scales=scales, base_diol_triples=base_diol_triples,
                            validation_triples=validation_triples, test_triples=test_triples)
    return materialize(planned)


def authenticate_subsets(subsets_root, *, data_dir=None, scales=None, base_diol_triples=None,
                         validation_triples=None, test_triples=None, validation_output_triples=None):
    """Verify a saved selection, source data and every subset file."""
    from .subsets import verify_plan
    return verify_plan(subsets_root, data_dir, scales, base_diol_triples, validation_triples,
                       test_triples, validation_output_triples)


def publish_fno_training(subsets_root, plan=None):
    from .subsets import publish_fno_training as publish
    return publish(subsets_root, plan)


def load_subset_arrays(subsets_root, scale, arm, split):
    """Load training/validation in float32 and centered test arrays in float64."""
    from .subsets import load_split
    arrays = load_split(subsets_root, scale, arm, split)
    dtype = np.float64 if split == "test" else np.float32
    return tuple(np.ascontiguousarray(arrays[key], dtype=dtype) for key in ("log_diffusivity", "state"))


def load_test_references(subsets_root, scale, arm):
    """Return the float64 centered directions, JVP targets and endpoint distances."""
    from .subsets import load_split
    arrays = load_split(subsets_root, scale, arm, "test")
    return {key: arrays[key] for key in ("direction_center", "state_derivative_center", "endpoint_distance")}


# Independent saved-triple verification (no PDE solves).
DEFAULT_VERIFY_DATA = DEFAULT_DATA
DEFAULT_VERIFY_OUTPUT = DATA_ROOT.parent / "checks" / MAIN_NAME / "triples_verification.json"


def _verify_array_close(actual, expected, description):
    difference = float(np.max(np.abs(actual - expected), initial=0.))
    scale = max(1., float(np.max(np.abs(expected), initial=0.)))
    # A small, explicit roundoff allowance permits equivalent BLAS scheduling.
    tolerance = 64 * np.finfo(np.float64).eps * scale
    _require(difference <= tolerance, f"{description}: max difference {difference} exceeds {tolerance}")


def _verify_normalized_dataset(root, report):
    from .generate_data import _triple_sample_candidate, authenticate_completed_triples
    from .shard_io import check_quality
    manifest = authenticate_completed_triples(root)
    config = read_json(root / "triples_config.input.json")
    solver = make_solver(config)
    prior = GaussianFEMPrior(solver, config)
    settings = config["data"]["triple_dataset"]
    n = config["pde"]["cells_per_axis"] + 1
    load = solver._load(solver.forcing)
    threshold = max(solver.absolute_tolerance, solver.relative_tolerance*np.linalg.norm(load[solver.interior]))
    report.update(checked_shards=0, checked_triples=0, independently_checked_states=0,
                  max_recomputed_absolute_residual=0., max_parameter_distance_error=0.,
                  prior_reproduced_triples=0, residual_threshold=float(threshold))
    for row in manifest["shards"]:
        count = row["stop"] - row["start"]
        arrays = _checked_arrays(raw_path(root, row["file"]), row["arrays"], row["start"], row["stop"])
        fields, states = arrays["log_diffusivity"], arrays["state"]
        members = split_group_size(config, row["split"])
        _require(fields.shape == states.shape == (count, members, n, n), "Wrong physical field layout")
        _require(np.all(states.reshape(count, members, -1)[:, :, solver.boundary] == 0), "Nonzero state boundary")
        # Reconstruct every draw, independently of the stored innovations.
        for index, candidate in enumerate(arrays["candidate_ids"]):
            expected, noise, base = _triple_sample_candidate(prior, config, row["split"], int(candidate))
            _verify_array_close(fields[index], expected, "Prior field reconstruction")
            _verify_array_close(arrays["innovations"][index], noise, "Prior innovation reconstruction")
            if row["split"] == "train":
                _verify_array_close(arrays["base_log_diffusivity"][index], base, "Base reconstruction")
            report["prior_reproduced_triples"] += 1
        if row["split"] == "test":
            expected = test_references(fields, states, prior.mass)
            for key, value in expected.items():
                _verify_array_close(arrays[key], value, f"Float64 test reference {key}")
            distance_error = float(np.max(np.abs(expected["endpoint_distance"] - settings["test_distance"])))
            _require(distance_error < 1e-13, "Wrong test endpoint distance")
            for direction in expected["direction_center"]:
                _require(abs(mass_norm(direction, prior.mass)-1) < 1e-12, "Nonunit effective test direction")
            report["max_parameter_distance_error"] = max(report["max_parameter_distance_error"], distance_error)
        commit = read_json(raw_path(root, row["commit_file"]))
        check_quality(commit, count, members, threshold)
        # Independently reassemble the PDE residual for the first group in each shard.
        for field, state in zip(fields[0], states[0]):
            state = state.ravel()
            diffusion, _ = solver._diffusion(field.ravel())
            residual = float(np.linalg.norm((diffusion @ state + solver._reaction(state) - load)[solver.interior]))
            _require(np.isfinite(residual) and residual <= threshold, "Saved nonlinear residual exceeds tolerance")
            report["max_recomputed_absolute_residual"] = max(report["max_recomputed_absolute_residual"], residual)
            report["independently_checked_states"] += 1
        report["checked_shards"] += 1
        report["checked_triples"] += count
    _require(solver.counters["forward_solves"] == 0, "Verifier solved a PDE")
    tests = settings["test_triples"]
    report.update(status="passed", verification_forward_solves=0, attempt_costs=manifest["attempt_costs"],
                  test_generated_labels=3 * tests, test_evaluated_outputs=tests, test_jvp_count=tests)


def verify_triples(data_dir=DEFAULT_VERIFY_DATA, output=DEFAULT_VERIFY_OUTPUT):
    """Verify a frozen complete dataset, write a small report, raise on failure."""
    root, output = Path(data_dir).resolve(), Path(output).resolve()
    _require(not output.is_relative_to(root) and
                    not (is_main(root) and output.is_relative_to(fno_root(root))),
                    "Place the verification report outside the immutable dataset directory")
    started = time.perf_counter()
    report = {"kind": "independent_NRD_triples_verification", "schema_version": 1,
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "data_dir": str(root),
              "status": "running", "scope": "all shards, arrays, ledgers and prior draws, plus PDE residuals for the first group per shard",
              "roundoff_allowance": "64*float64_eps*max(1,max_abs(expected)) for field/RNG reconstruction",
              "verifier_sha256": file_sha256(Path(__file__)),
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}}
    try:
        metadata = {"manifest": root / "triples_manifest.json",
                    "protocol": root / "triples_protocol.json",
                    "input_config": root / "triples_config.input.json"}
        report["fingerprints"] = {key: file_sha256(path) for key, path in metadata.items()}
        _verify_normalized_dataset(root, report)
        _require(report["fingerprints"] == {key: file_sha256(path) for key, path in metadata.items()},
                        "Dataset metadata changed during verification")
    except BaseException as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        report["wall_seconds"] = time.perf_counter() - started
        atomic_write_json(output, report)
    return report
