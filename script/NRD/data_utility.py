"""NRD paths, sampling, observations, subsets, and data verification.

The parameter has every P1 nodal degree of freedom, including the boundary.
Whitening is a factorization of the discrete covariance, not a KL truncation.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
from numbers import Real
import os
import platform
import re
import shutil
import sys
from pathlib import Path
import tempfile
import time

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


# Dataset locations, including the shared FNO baseline and archived paths.
def case_name(M=3, t=2.5e-3):
    if isinstance(M, bool) or not isinstance(M, int) or M < 2:
        raise ValueError("--M must be an integer >= 2")
    if isinstance(t, bool) or not math.isfinite(t) or t <= 0:
        raise ValueError("--t must be finite and positive")
    token = format(Decimal(str(t)).normalize(), "e").replace(".", "p").replace("+", "")
    return f"m{M}_t{token}_val512_test512_d1e-3"


def resolve_data_dir(data_dir=None, M=None, t=None):
    """Select a case by its sampling parameters, or validate an explicit path."""
    name = case_name(3 if M is None else M, 2.5e-3 if t is None else t)
    root = Path(data_dir).resolve() if data_dir is not None else DATA_ROOT / name
    config = root / "triples_config.input.json"
    if (M is not None or t is not None) and config.is_file():
        data = json.loads(config.read_text(encoding="utf-8"))["data"]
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
    if isinstance(count, bool) or not isinstance(count, int) or count < 2:
        raise ValueError("neighbors_per_center must be an integer >= 2")
    return count


def training_construction(count):
    return NEIGHBOR_ONLY_CONSTRUCTION if count == 3 else "OU_neighbors_without_base"


def split_group_size(config, split):
    if split not in ("train", "validation", "validation_output", "test"):
        raise ValueError(f"Unknown data split: {split}")
    return training_group_size(config) if split in ("train", "validation") else 3


def normalized_protocol(config):
    return config.get("data", {}).get("triple_dataset", {}).get("heldout_protocol") == PROTOCOL


def dataset_arms(config):
    """Omitted arm selection retains the historical two-method data layout."""
    arms = config.get("data", {}).get("triple_dataset", {}).get("arms", ["diol", "output"])
    if not isinstance(arms, (list, tuple)) or tuple(arms) not in (("diol",), ("diol", "output")):
        raise ValueError("Dataset arms must be ['diol'] or ['diol', 'output']")
    return tuple(arms)


def split_names(config):
    if not normalized_protocol(config):
        raise ValueError("Only the current arm-specific validation and normalized centered-test protocol is supported")
    if dataset_arms(config) == ("diol",):
        return ("train", "validation", "test")
    return ("train", "validation", "validation_output", "test")


def mass_norm(value, mass):
    flat = np.asarray(value, dtype=np.float64).reshape(-1)
    return float(np.sqrt(max(0., flat @ (mass @ flat))))


def normalized_test(center, raw_direction, mass, distance):
    norm = mass_norm(raw_direction, mass)
    if not np.isfinite(norm) or norm <= np.finfo(np.float64).eps:
        raise ValueError("Cannot normalize a zero/nonfinite prior direction")
    direction = np.asarray(raw_direction, dtype=np.float64) / norm
    fields = np.stack((center, center - .5 * distance * direction, center + .5 * distance * direction))
    actual = mass_norm(fields[2] - fields[1], mass)
    if not np.isclose(actual, distance, rtol=1e-10, atol=1e-14):
        raise ValueError("Centered parameter distance differs from the requested distance")
    return fields


def test_references(fields, states, mass):
    """All subtraction precedes any float32 conversion."""
    fields, states = np.asarray(fields, dtype=np.float64), np.asarray(states, dtype=np.float64)
    delta = fields[:, 2] - fields[:, 1]
    distance = np.array([mass_norm(v, mass) for v in delta])
    if not np.isfinite(distance).all() or np.any(distance <= 0):
        raise ValueError("Invalid centered parameter distance")
    scale = distance[:, None, None]
    return {"direction_center": delta / scale,
            "state_derivative_center": (states[:, 2] - states[:, 1]) / scale,
            "endpoint_distance": distance}


def training_contract(config):
    settings = config["data"]["triple_dataset"]
    contract = {"training_construction": settings["training_construction"],
                "train_time": settings["train_time"], "validation_time": settings["validation_time"],
                "output_training_selection": "first_neighbor_of_independent_triples"}
    contract.update(heldout_protocol=settings.get("heldout_protocol"), test_distance=settings["test_distance"],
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


SUPPORTED_SCALES = (0.25, 0.5, 1, 2, 4, 8)


def normalize_scale(value):
    """Accept supported finite numbers, preserving quarter/half fractions."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Scale must be a number in (0.25, 0.5, 1, 2, 4, 8)")
    try:
        value = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError("Scale must be a number in (0.25, 0.5, 1, 2, 4, 8)") from error
    if not math.isfinite(value) or value not in SUPPORTED_SCALES:
        raise ValueError("Scale must be a number in (0.25, 0.5, 1, 2, 4, 8)")
    return value if value < 1 else int(value)


def normalize_scales(values):
    """Normalize a nonempty, duplicate-free selection without reordering it."""
    scales = tuple(normalize_scale(value) for value in values)
    if not scales or len(set(scales)) != len(scales):
        raise ValueError("Choose a nonempty selection of unique scales")
    return scales


def scale_label(value):
    """Return the suffix used by paths such as x0.25, x0.5 and x1."""
    return str(normalize_scale(value))


def scaled_triple_count(base, scale):
    """Scale a positive integer count without rounding fractional counts."""
    if isinstance(base, bool) or not isinstance(base, int) or base <= 0:
        raise ValueError("The base triple count must be a positive integer")
    scale = normalize_scale(scale)
    if scale == 0.25:
        if base % 4:
            raise ValueError("Quarter-scale training requires a base triple count divisible by 4")
        return base // 4
    if scale == 0.5:
        if base % 2:
            raise ValueError("Half-scale training requires an even base triple count")
        return base // 2
    return base * scale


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
    """Commit atomically, briefly retrying Windows access/sharing/lock errors.

    Readers can temporarily prevent replacement on Windows. Keep both the
    complete temporary file and the previous destination intact until the
    replacement succeeds, with at most 50 attempts and 4.65 seconds of sleep.
    """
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


def atomic_write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        _replace_with_retry(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_npz(path, **arrays):
    path = Path(path)
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    for key, value in arrays.items():
        if value.dtype.hasobject:
            raise ValueError(f"Object array is not supported: {key}")
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError(f"Nonfinite array: {key}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        _replace_with_retry(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_config(config)


def validate_config(config):
    """Reject configurations whose declared mathematics differs from this solver."""
    if config.get("problem") != PROBLEM:
        raise ValueError("Expected an NRD config; legacy Darcy data/configs cannot be reused.")
    cells = config["pde"]["cells_per_axis"]
    if not isinstance(cells, int) or isinstance(cells, bool) or cells < 2:
        raise ValueError("cells_per_axis must be an integer >= 2")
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
        if config["pde"].get(key) != expected:
            raise ValueError(f"Unsupported pde.{key}; this implementation requires {expected}")
    if config["inverse"]["parameter_dimension"] != (cells + 1)**2:
        raise ValueError("inverse.parameter_dimension must match every P1 mesh node")
    if config["prior"]["parameterization"] != "full_P1":
        raise ValueError("This experiment uses the full P1 parameter field, without KL truncation.")
    if config["prior"]["mean"] != 0:
        raise ValueError("The paper experiment has a centered Gaussian prior.")
    if config["prior"]["power"] != 2 or config["prior"].get("truncation") is not None:
        raise ValueError("NRD requires the full inverse-square covariance, without truncation")
    for key in ("omega", "rho"):
        if not np.isfinite(config["prior"][key]) or config["prior"][key] <= 0:
            raise ValueError(f"prior.{key} must be positive")
    if config["prior"]["boundary"] not in ("robin", "neumann"):
        raise ValueError("Unsupported prior boundary condition")
    if (config["prior"]["boundary"] == "robin" and
            (not np.isfinite(config["prior"]["robin_denominator"])
             or config["prior"]["robin_denominator"] <= 0)):
        raise ValueError("robin_denominator must be finite and positive")
    if not np.isfinite(config["data"]["ou_time"]) or config["data"]["ou_time"] <= 0:
        raise ValueError("ou_time must be positive")
    for key in ("center_pool_size", "centers_with_neighbors", "validation_triples", "test_centers", "shard_size"):
        count = config["data"][key]
        if not isinstance(count, int) or isinstance(count, bool) or count < (1 if key == "shard_size" else 0):
            raise ValueError(f"Invalid nonnegative integer data.{key} (shard_size must be positive)")
    if config["data"]["centers_with_neighbors"] > config["data"]["center_pool_size"]:
        raise ValueError("OU triples must use centers in the training center pool")
    validate_training_construction(config)
    if dataset_arms(config) == ("diol",):
        output_validation = config["data"]["triple_dataset"].get("validation_output_triples")
        if isinstance(output_validation, bool) or not isinstance(output_validation, int) or output_validation != 0:
            raise ValueError("DIOL-only data requires validation_output_triples=0")
    neighbors = training_group_size(config)
    if config["data"]["training_state_noise"] != 0:
        raise ValueError("This data protocol requires noise-free training states")
    training_budget = neighbors * config["data"]["centers_with_neighbors"]
    if config["data"]["training_forward_labels"] != training_budget:
        raise ValueError("training_forward_labels does not match the actual generation budget")
    points = sensor_coordinates(config)
    if points.shape != (config["observation"]["count"], 2):
        raise ValueError("Observation count does not match the configured coordinates")
    if not np.isfinite(points).all() or ((points < 0) | (points > 1)).any():
        raise ValueError("Invalid observation coordinates")
    if config["observation"]["noise_scale"] != "max_abs_clean_observations":
        raise ValueError("Unsupported noise convention")
    if not np.isfinite(config["observation"]["noise_fraction"]) or config["observation"]["noise_fraction"] <= 0:
        raise ValueError("noise_fraction must be positive")
    if not isinstance(config["seed"], int) or isinstance(config["seed"], bool) or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if config["inverse"]["trials"] != 1 or config["inverse"]["truth"]["kind"] != "low_annulus_high_square":
        raise ValueError("This protocol uses one fixed inclusion inverse problem")
    for key in ("annulus_value", "square_value", "background"):
        if not np.isfinite(config["inverse"]["truth"][key]):
            raise ValueError(f"inverse.truth.{key} must be finite")
    make_forcing(config["pde"]["source"])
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
    if source["kind"] != "four_gaussian_bumps":
        raise ValueError("Unsupported NRD source kind")
    centers = np.asarray(source["centers"], dtype=float)
    amplitudes = np.broadcast_to(np.asarray(source["amplitudes"], dtype=float), (len(centers),))
    widths = np.broadcast_to(np.asarray(source["widths"], dtype=float), (len(centers),))
    if centers.shape != (4, 2) or not np.isfinite(centers).all():
        raise ValueError("The NRD source must specify four finite two-dimensional centers")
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
        omega, rho = float(prior["omega"]), float(prior["rho"])
        if omega <= 0 or rho <= 0 or not np.isfinite([omega, rho]).all():
            raise ValueError("Prior coefficients must be finite and positive")
        if prior["boundary"] not in ("robin", "neumann"):
            raise ValueError("Unsupported prior boundary condition")
        if prior["boundary"] == "robin" and (not np.isfinite(prior["robin_denominator"]) or prior["robin_denominator"] <= 0):
            raise ValueError("robin_denominator must be finite and positive")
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
    if n < 2 or not np.allclose(nodes, np.linspace(0., 1., n)):
        raise ValueError("Expected a uniform unit-interval mesh")
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite observation coordinates [nobs,2]")
    if ((points < 0) | (points > 1)).any():
        raise ValueError("Observation coordinates must lie in [0,1]^2")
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


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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
    if config != envelope["protocol"]["config"]:
        raise ValueError("Triple input configuration differs from its frozen protocol")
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


def _subset_arms(specification):
    """Authenticate explicit selections without changing the legacy schema."""
    physical = dataset_arms(specification["physical_config"])
    arms = specification.get("arms", physical)
    if not isinstance(arms, (list, tuple)) or tuple(arms) != physical:
        raise ValueError("Subset arms disagree with the frozen physical configuration")
    return physical


def _subset_path(root, relative, *, raw=False):
    """Route a logical path without allowing a manifest to escape either store."""
    relative = Path(relative)
    if relative.anchor or ".." in relative.parts:
        raise ValueError(f"Subset/source path escapes its root: {relative}")
    path = (raw_path if raw else subset_path)(root, relative)
    if path.resolve() != path:
        raise ValueError(f"Subset/source path escapes its root: {relative}")
    return path


def _subset_requests(scales, base, validation, test, neighbors=3):
    scales = normalize_scales(scales)
    if any(scale not in SUBSET_SCALES for scale in scales):
        raise ValueError("Materialized NRD subsets support x0.25, x0.5, x1 and x2")
    for label, value in (("validation_triples", validation), ("test_triples", test)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{label} must be a positive integer")
    scales = tuple(sorted(scales))
    counts = {scale_label(scale): {"diol_triples": scaled_triple_count(base, scale),
              "output_centers": neighbors * scaled_triple_count(base, scale),
              "forward_labels_per_arm": neighbors * scaled_triple_count(base, scale)} for scale in scales}
    return scales, counts


def _source_subset_specification(data_dir, scales, base, validation, test):
    """Authenticate source bytes used by the chosen prefixes; never run a PDE."""
    root = Path(data_dir).resolve()
    manifest, config, fingerprint = authenticate_dataset(root)
    split_names(config)
    neighbors = training_group_size(config)
    arms = dataset_arms(config)
    scales, counts = _subset_requests(scales, base, validation, test, neighbors)
    settings = config["data"]["triple_dataset"]
    output_validation = (validation if neighbors == 3 else settings["validation_output_triples"]) if "output" in arms else 0
    required = {"train": max(row["output_centers" if "output" in arms else "diol_triples"] for row in counts.values()),
                "validation": validation, "test": test}
    if "output" in arms:
        required["validation_output"] = output_validation
    available = manifest["accepted_triples"]
    declared = {split: settings[f"{split}_triples"] for split in split_names(config)}
    if (any(isinstance(count, bool) or not isinstance(count, int) or count < 1
            for count in declared.values()) or available != declared):
        raise ValueError("Source counts disagree with the frozen scientific configuration")
    if set(available) != set(split_names(config)) or any(required[k] > available[k] for k in required):
        raise ValueError(f"Insufficient complete source triples: require {required}, have {available}")
    source_files = {name: file_sha256(root / name) for name in
                    ("triples_config.input.json", "triples_protocol.json", "triples_manifest.json")}
    cursors = {split: 0 for split in split_names(config)}
    used_shards = []
    # Local imports avoid a data-utility/generator initialization cycle. These
    # read-only helpers authenticate only the source shards used by the subsets.
    from .generate_data import _triple_ledger_summary, _triple_verified_record
    for record in manifest["shards"]:
        split, start, stop = record["split"], record["start"], record["stop"]
        if split not in cursors or start != cursors[split] or stop <= start or stop > available[split]:
            raise ValueError("Non-contiguous source shard bounds")
        cursors[split] = stop
        if start >= required[split]:
            continue
        for file_key in ("file", "commit_file", "attempts_file"):
            _subset_path(root, record[file_key], raw=True)
        committed = _triple_verified_record(root, (split, start, stop), fingerprint["protocol_hash"])
        if committed is None or record != {key: value for key, value in committed.items() if key != "quality"}:
            raise ValueError("Source manifest differs from its committed shard metadata/checksum")
        ledger = _triple_ledger_summary(raw_path(root, record["attempts_file"]), fingerprint["protocol_hash"],
                                         split, start, stop)
        if ledger != committed.get("attempts"):
            raise ValueError("Source attempt ledger differs from its committed accounting")
        n = config["pde"]["cells_per_axis"] + 1
        layouts = committed.get("arrays", {})
        for key in ("log_diffusivity", "state"):
            if layouts.get(key) != {"shape": [stop-start, split_group_size(config, split), n, n], "dtype": "float64"}:
                raise ValueError("Source physical array metadata disagrees with the frozen mesh")
        if layouts.get("ids") != {"shape": [stop-start], "dtype": "int64"}:
            raise ValueError("Source ID metadata disagrees with shard bounds")
        for file_key, hash_key in (("file", "sha256"), ("commit_file", "commit_sha256"),
                                   ("attempts_file", "attempts_sha256")):
            source_files[record[file_key]] = record[hash_key]
        used_shards.append({key: record[key] for key in ("split", "start", "stop", "file", "arrays")})
    if cursors != available:
        raise ValueError("Source shard inventory does not cover declared counts")
    spec = {"source_root": str(root), "source_fingerprint": fingerprint,
            "physical_config": config, "source_files": source_files, "used_shards": used_shards,
            "source_counts": available, "scales": list(scales), "counts": counts,
            "base_diol_triples": base, "validation_triples": validation, "test_triples": test,
            "nodes_per_axis": config["pde"]["cells_per_axis"] + 1,
            "dtype": "float32", "conversion": "training/validation cast to float32; test fields and centered references remain float64",
            "training_order": "ascending accepted slot ID; no shuffling or new PDE solves",
            "point_order": {"train": [f"neighbor_{i+1}" for i in range(neighbors)],
                            "validation": [f"neighbor_{i+1}" for i in range(neighbors)],
                            "validation_output": ["independent_point_1", "independent_point_2", "independent_point_3"],
                            "test": ["center", "minus", "plus"]},
            "control": "equal forward-label count; FNO uses first neighbor of first 3N accepted groups; DIOL uses all neighbors of first N groups",
            "base_role": "sampling metadata only; never included in subset fields or states"}
    if neighbors != 3:
        spec.update(neighbors_per_center=neighbors, validation_output_triples=output_validation,
                    control="equal forward-label count; FNO uses first neighbor of first MN accepted groups; DIOL uses all neighbors of first N groups")
    spec.update(heldout_protocol=settings["heldout_protocol"],
                test_dtype="float64", test_generated_labels=3*test,
                test_evaluated_outputs=test, test_jvp_count=test,
                validation_sharing="within arm across budgets and seeds; separate between arms")
    if arms == ("diol",):
        spec.update(arms=["diol"], validation_output_triples=0,
                    control="DIOL uses all M neighbors of the first N accepted groups",
                    validation_sharing="within DIOL across budgets and seeds")
        del spec["point_order"]["validation_output"]
    return spec


def _subset_inventory(specification):
    return [f"x{label}/{arm}/{name}" for label in specification["counts"] for arm in _subset_arms(specification)
            for name in ("train.npz", "validation.npz", "test.npz", "config.json")]


def _seal_subset_plan(plan):
    plan = {key: value for key, value in plan.items() if key != "plan_hash"}
    return {**plan, "plan_hash": canonical_hash(plan)}


def _read_subset_plan(root):
    plan = read_json(Path(root) / "subset_plan.json")
    if plan.get("plan_hash") != _seal_subset_plan(plan)["plan_hash"]:
        raise ValueError("Subset plan checksum mismatch")
    if (plan.get("schema_version") != 1 or
            canonical_hash(plan["specification"]) != plan.get("specification_hash")):
        raise ValueError("Subset specification checksum mismatch")
    split_names(plan["specification"]["physical_config"])
    _subset_arms(plan["specification"])
    return plan


def plan_subsets(data_dir, output_dir=None, *, scales=SUBSET_SCALES, base_diol_triples=None,
                 validation_triples=None, test_triples=None):
    """Read-only authenticated plan for equal-label, nested materialized subsets."""
    frozen = read_json(Path(data_dir) / "triples_config.input.json")
    split_names(frozen)
    settings = frozen["data"]["triple_dataset"]
    if base_diol_triples is None:
        base_diol_triples = frozen["data"].get("base_diol_triples", 1024)
    if validation_triples is None:
        validation_triples = settings["validation_triples"]
    if test_triples is None:
        test_triples = settings["test_triples"]
    spec = _source_subset_specification(data_dir, scales, base_diol_triples,
                                         validation_triples, test_triples)
    root = Path(output_dir).resolve() if output_dir else Path(data_dir).resolve() / "subsets"
    if root.name == "subsets" and is_main(root.parent) and root.parent != Path(data_dir).resolve():
        raise ValueError("Only the main NRD dataset may populate the shared FNO subsets")
    return _seal_subset_plan({"schema_version": 1, "status": "planned", "output_dir": str(root),
            "specification": spec, "specification_hash": canonical_hash(spec),
            "expected_files": _subset_inventory(spec), "files": {}, "checks": {}})


def _subset_source_root(spec):
    source = Path(spec["source_root"])
    return (source if source.exists() else saved_path(source)).resolve()


def _read_subset_sources(spec):
    """Load the largest requested prefixes, preserving float64 test differences."""
    n = spec["nodes_per_axis"]
    counts = {"diol": max(row["diol_triples"] for row in spec["counts"].values()),
              "validation": spec["validation_triples"],
              "test": spec["test_triples"]}
    if "output" in _subset_arms(spec):
        counts.update(centers=max(row["output_centers"] for row in spec["counts"].values()),
                      validation_output=spec.get("validation_output_triples", spec["validation_triples"]))
    training_targets = tuple(key for key in ("centers", "diol") if key in counts)
    arrays = {}
    for split, count in counts.items():
        members = split_group_size(spec["physical_config"], "train" if split == "diol" else split) if split != "centers" else None
        shape = (count, n, n) if split == "centers" else (count, members, n, n)
        arrays[split] = {key: np.empty(shape, dtype=np.float64 if split == "test" else np.float32)
                         for key in ("log_diffusivity", "state")}
        arrays[split]["ids"] = np.arange(count, dtype=np.int64)
        if split == "test":
            arrays[split].update(direction_center=np.empty((count,n,n), dtype=np.float64),
                                 state_derivative_center=np.empty((count,n,n), dtype=np.float64),
                                 endpoint_distance=np.empty(count, dtype=np.float64))
    root = _subset_source_root(spec)
    for record in spec["used_shards"]:
        start, stop, split = record["start"], record["stop"], record["split"]
        path = _subset_path(root, record["file"], raw=True)
        if file_sha256(path) != spec["source_files"][record["file"]]:
            raise ValueError(f"Source changed during subset preparation: {path}")
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(record["arrays"]):
                raise ValueError(f"Source arrays disagree with committed inventory: {path}")
            for key, layout in record["arrays"].items():
                value = archive[key]
                if list(value.shape) != layout["shape"] or str(value.dtype) != layout["dtype"]:
                    raise ValueError(f"Source {key} disagrees with committed array metadata: {path}")
            if not np.array_equal(archive["ids"], np.arange(start, stop, dtype=np.int64)):
                raise ValueError(f"Source IDs disagree with shard bounds: {path}")
            for key in ("log_diffusivity", "state"):
                value = archive[key]
                if value.shape != (stop-start, split_group_size(spec["physical_config"], split), n, n) or not np.isfinite(value).all():
                    raise ValueError(f"Invalid source array {key}: {path}")
                for target in (training_targets if split == "train" else (split,)):
                    end = min(stop, counts[target])
                    if start < end:
                        selected = value[:end-start, 0] if target == "centers" else value[:end-start]
                        converted = selected.astype(arrays[target][key].dtype)
                        if not np.isfinite(converted).all():
                            raise ValueError(f"Source exceeds finite float32 range: {path}")
                        arrays[target][key][start:end] = converted
            if split == "test":
                end = min(stop, counts[split])
                for key in ("direction_center", "state_derivative_center", "endpoint_distance"):
                    arrays[split][key][start:end] = archive[key][:end-start]
    return arrays


def _subset_config(spec, label, arm):
    if arm not in _subset_arms(spec):
        raise ValueError(f"Requested arm {arm!r} is absent from the materialized subset selection")
    count = spec["counts"][label]
    neighbors = training_group_size(spec["physical_config"])
    validation = spec["validation_triples"] if arm == "diol" else spec.get("validation_output_triples", spec["validation_triples"])
    result = {"schema_version": 1, "scale": float(label), "arm": arm,
            "source_fingerprint": spec["source_fingerprint"],
            "physical_config": spec["physical_config"],
            "training_samples": count["diol_triples"] if arm == "diol" else count["output_centers"],
            "training_forward_labels": count["forward_labels_per_arm"],
            "shared_training_first_endpoints": count["diol_triples"],
            "validation_triples": validation, "test_triples": spec["test_triples"],
            "dtype": "float32", "training_selection": "first accepted triples" if arm == "diol"
                                                        else "first neighbor of first accepted groups",
            "point_order": spec["point_order"], "files": {s: s + ".npz" for s in SUBSET_SPLITS}}
    result.update(test_dtype="float64", test_generated_labels=3*spec["test_triples"],
                  test_evaluated_outputs=spec["test_triples"], test_jvp_count=spec["test_triples"],
                  validation_labels=(neighbors if arm == "diol" else 3)*validation,
                  validation_loss=("output_plus_three_edge_derivative" if neighbors == 3 else "output_plus_all_edge_derivative") if arm == "diol" else "output_only",
                  validation_sampling=training_construction(neighbors) if arm == "diol" else "independent_first_neighbors_grouped_for_storage")
    return result


def _subset_expected_arrays(arrays, spec, label, arm, split):
    source = ("diol" if arm == "diol" else "centers") if split == "train" else split
    if split == "validation" and arm == "output":
        source = "validation_output"
    count = (spec["counts"][label]["diol_triples" if arm == "diol" else "output_centers"]
             if split == "train" else spec[split + "_triples"])
    if source == "validation_output":
        count = spec.get("validation_output_triples", count)
    return {key: value[:count] for key, value in arrays[source].items()}


def _assert_subset_arrays(path, expected):
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(expected):
                raise ValueError("array inventory mismatch")
            for key, wanted in expected.items():
                got = archive[key]
                if got.dtype != wanted.dtype or not np.array_equal(got, wanted):
                    raise ValueError(f"array {key} differs from the authenticated source prefix")
    except (OSError, ValueError, KeyError, EOFError) as error:
        raise ValueError(f"Corrupt or conflicting subset file {path}: {error}") from error


def _subset_comparison_checks(root, spec):
    """Check actual saved arrays, including the center overlap and nesting."""
    checks = {"shared_centers": {}, "nested_scales": [], "common_validation_and_test": {}}
    arms = _subset_arms(spec)
    prior = None
    for label, counts in spec["counts"].items():
        saved = {}
        for arm in arms:
            saved[arm] = load_npz(_subset_path(root, f"x{label}/{arm}/train.npz"))
            expected_count = counts["diol_triples" if arm == "diol" else "output_centers"]
            if not np.array_equal(saved[arm]["ids"], np.arange(expected_count)):
                raise ValueError("Subset training order mismatch")
            for split in ("validation", "test"):
                path = _subset_path(root, f"x{label}/{arm}/{split}.npz")
                digest = file_sha256(path)
                shared_key = f"validation_{arm}" if split == "validation" else split
                known = checks["common_validation_and_test"].setdefault(shared_key, digest)
                if digest != known:
                    raise ValueError("Validation/test files are not byte-identical across arms and scales")
        if "output" in arms:
            for key in ("log_diffusivity", "state"):
                if not np.array_equal(saved["diol"][key][:, 0], saved["output"][key][:counts["diol_triples"]]):
                    raise ValueError("DIOL/output shared centers differ")
            checks["shared_centers"][label] = {"count": counts["diol_triples"], "equal": True}
        if prior is not None:
            for arm in arms:
                for key in ("ids", "log_diffusivity", "state"):
                    small = prior[1][arm][key]
                    if not np.array_equal(small, saved[arm][key][:len(small)]):
                        raise ValueError("Training scales are not nested prefixes")
            checks["nested_scales"].append({"smaller": prior[0], "larger": label, "equal": True})
        prior = label, saved
    return checks


def _check_subset_staging(root):
    """Only this reserved directory may retain uncommitted hard-kill writes."""
    staging = root / ".subset_staging"
    if not staging.exists():
        return staging
    if not staging.is_dir() or staging.resolve() != root.resolve() / ".subset_staging":
        raise ValueError("Invalid subset staging directory")
    for path in staging.iterdir():
        if (not path.is_file() or path.is_symlink()
                or re.fullmatch(r"pending-[a-z0-9_]{8}\.tmp", path.name) is None):
            raise ValueError(f"Unrecognized file in reserved subset staging: {path}")
    return staging


def _subset_atomic_write(root, path, *, value=None, arrays=None, copy_from=None):
    """Write and replace through reserved staging; crash remnants remain inspectable."""
    staging = _check_subset_staging(root)
    staging.mkdir(exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="pending-", suffix=".tmp", dir=staging)
    try:
        if value is not None:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
        else:
            with os.fdopen(fd, "wb") as handle:
                if arrays is not None:
                    np.savez_compressed(handle, **arrays)
                else:
                    with Path(copy_from).open("rb") as source:
                        shutil.copyfileobj(source, handle)
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _subset_atomic_json(root, path, value):
    _subset_atomic_write(root, path, value=value)


def publish_fno_training(subsets_root, plan=None):
    """Expose the largest authenticated FNO prefix without editing its plan."""
    root = Path(subsets_root).resolve()
    if root.name != "subsets" or not is_main(root.parent):
        return
    if plan is None:
        plan = authenticate_subsets(root)[0]
    spec = plan["specification"]
    if "output" not in _subset_arms(spec):
        return
    largest = max(spec["counts"], key=lambda label: spec["counts"][label]["output_centers"])
    relative = f"x{largest}/output/train.npz"
    source = _subset_path(root, relative)
    target = fno_root(root.parent) / "train" / "train.npz"
    digest = plan["files"][relative]["sha256"]
    if plan["status"] != "complete" or file_sha256(source) != digest:
        raise ValueError(f"Unverified FNO training file: {source}")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.hardlink_to(source)
        except OSError:
            if not target.exists():
                _subset_atomic_write(root, target, copy_from=source)
    if not target.samefile(source) and file_sha256(target) != digest:
        raise ValueError(f"Conflicting FNO training file: {target}")
    return target


def _current_subset_spec(spec):
    """Compare with the live location while keeping the signed source path intact."""
    return {**spec, "source_root": str(_subset_source_root(spec))}


def build_subsets(data_dir, output_dir=None, *, scales=SUBSET_SCALES, base_diol_triples=None,
                  validation_triples=None, test_triples=None):
    """Materialize authenticated prefixes, resuming without overwriting conflicts.

    DIOL stores [sample,M,x,y] labels; output stores [sample,x,y] endpoint labels.
    Test and output-validation remain triples. Existing PDE data is read only.
    """
    planned = plan_subsets(data_dir, output_dir, scales=scales, base_diol_triples=base_diol_triples,
                            validation_triples=validation_triples, test_triples=test_triples)
    root, spec = Path(planned["output_dir"]), planned["specification"]
    with _exclusive_lock(root):
        _check_subset_staging(root)
        plan_path = root / "subset_plan.json"
        if plan_path.exists():
            plan = _read_subset_plan(root)
            if _current_subset_spec(plan["specification"]) != spec or plan["expected_files"] != planned["expected_files"]:
                raise ValueError("Subset directory belongs to a different source or selection")
            if plan["status"] == "complete":
                plan = authenticate_subsets(root)[0]
                publish_fno_training(root, plan)
                return plan
            if plan["status"] != "building":
                raise ValueError("Unsupported subset plan status")
        else:
            if any(p.name not in (".generation.lock", ".subset_staging") for p in root.iterdir()):
                raise ValueError("Unrecognized nonempty subset directory")
            plan = _seal_subset_plan({**planned, "status": "building"})
            _subset_atomic_json(root, plan_path, plan)
        for relative, record in plan["files"].items():
            if relative not in plan["expected_files"]:
                raise ValueError("Unexpected file in subset plan")
            path = _subset_path(root, relative)
            if not path.is_file() or file_sha256(path) != record["sha256"]:
                raise ValueError(f"Corrupt completed subset file: {path}")
        expected = {_subset_path(root, relative) for relative in plan["expected_files"]}
        stores = {root} | {path.parents[2] for path in expected}
        unexpected = {str(p) for store in stores for p in store.rglob("*") if p.is_file()
                      and p not in expected and p not in (plan_path, root / ".generation.lock")
                      and p.parent != root / ".subset_staging"}
        if unexpected:
            raise ValueError(f"Unexpected files in subset directory: {sorted(unexpected)}")
        arrays = _read_subset_sources(spec)
        shared = {}
        for label in spec["counts"]:
            for arm in _subset_arms(spec):
                for split in SUBSET_SPLITS:
                    relative = f"x{label}/{arm}/{split}.npz"
                    path = _subset_path(root, relative)
                    expected = _subset_expected_arrays(arrays, spec, label, arm, split)
                    shared_key = (split, arm) if split == "validation" else split
                    if path.exists():
                        _assert_subset_arrays(path, expected)
                    elif split != "train" and shared_key in shared:
                        _subset_atomic_write(root, path, copy_from=shared[shared_key])
                    else:
                        _subset_atomic_write(root, path, arrays=expected)
                    if split != "train":
                        shared.setdefault(shared_key, path)
                    plan["files"][relative] = {"sha256": file_sha256(path), "bytes": path.stat().st_size,
                        "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                                   for key, value in expected.items()}}
                    plan = _seal_subset_plan(plan)
                    _subset_atomic_json(root, plan_path, plan)
                relative = f"x{label}/{arm}/config.json"
                path, wanted = _subset_path(root, relative), _subset_config(spec, label, arm)
                if path.exists():
                    if read_json(path) != wanted:
                        raise ValueError(f"Conflicting subset configuration: {path}")
                else:
                    _subset_atomic_json(root, path, wanted)
                plan["files"][relative] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
                plan = _seal_subset_plan(plan)
                _subset_atomic_json(root, plan_path, plan)
        del arrays
        plan["checks"] = _subset_comparison_checks(root, spec)
        plan["status"] = "complete"
        plan = _seal_subset_plan(plan)
        _subset_atomic_json(root, plan_path, plan)
        publish_fno_training(root, plan)
        return plan


def authenticate_subsets(subsets_root, *, data_dir=None, scales=None, base_diol_triples=None,
                         validation_triples=None, test_triples=None, validation_output_triples=None):
    """Check frozen source/selection and every saved file, without changing them.

    Returns (plan, physical_config, source_fingerprint), matching dataset authentication.
    Requested scales may be a subset of the saved materialized scales.
    """
    root = Path(subsets_root).resolve()
    plan = _read_subset_plan(root)
    spec = plan["specification"]
    if plan["status"] != "complete" or set(plan["files"]) != set(_subset_inventory(spec)):
        raise ValueError("Training requires complete materialized subsets")
    live_spec = _current_subset_spec(spec)
    if data_dir is not None and Path(data_dir).resolve() != Path(live_spec["source_root"]):
        raise ValueError("Subset source root mismatch")
    for key, wanted in (("base_diol_triples", base_diol_triples), ("validation_triples", validation_triples),
                        ("test_triples", test_triples), ("validation_output_triples", validation_output_triples)):
        actual = spec.get(key, spec["validation_triples"]) if key == "validation_output_triples" else spec[key]
        if wanted is not None and actual != wanted:
            raise ValueError(f"Subset {key} mismatch")
    if scales is not None:
        requested, _ = _subset_requests(scales, spec["base_diol_triples"],
                                         spec["validation_triples"], spec["test_triples"],
                                         training_group_size(spec["physical_config"]))
        if not set(requested).issubset(spec["scales"]):
            raise ValueError("Requested scales are absent from the materialized subsets")
    current = _source_subset_specification(live_spec["source_root"], spec["scales"], spec["base_diol_triples"],
                                           spec["validation_triples"], spec["test_triples"])
    if current != live_spec:
        raise ValueError("Subset source authentication or frozen selection changed")
    for relative, record in plan["files"].items():
        path = _subset_path(root, relative)
        if not path.is_file() or path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]:
            raise ValueError(f"Corrupt subset file: {path}")
    if _subset_comparison_checks(root, spec) != plan["checks"]:
        raise ValueError("Subset overlap/nesting checks differ from the frozen plan")
    return plan, spec["physical_config"], spec["source_fingerprint"]


def load_subset_arrays(subsets_root, scale, arm, split):
    """Load training/validation in float32 and centered test arrays in float64."""
    if arm not in SUBSET_ARMS or split not in SUBSET_SPLITS:
        raise ValueError("Choose arm diol/output and split train/validation/test")
    root = Path(subsets_root).resolve()
    plan = _read_subset_plan(root)
    split_names(plan["specification"]["physical_config"])
    if arm not in _subset_arms(plan["specification"]):
        raise ValueError(f"Requested arm {arm!r} is absent from the materialized subset selection")
    label = scale_label(scale)
    if plan["status"] != "complete" or label not in plan["specification"]["counts"]:
        raise ValueError("Requested subset is not complete")
    relative = f"x{label}/{arm}/{split}.npz"
    path, record = _subset_path(root, relative), plan["files"][relative]
    configuration = f"x{label}/{arm}/config.json"
    config_path = _subset_path(root, configuration)
    if (file_sha256(config_path) != plan["files"][configuration]["sha256"]
            or read_json(config_path) != _subset_config(plan["specification"], label, arm)):
        raise ValueError(f"Corrupt subset configuration: {config_path}")
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"Corrupt subset file: {path}")
    arrays = load_npz(path)
    for key, layout in record["arrays"].items():
        value = arrays[key]
        if (list(value.shape) != layout["shape"] or str(value.dtype) != layout["dtype"]
                or not np.isfinite(value).all()):
            raise ValueError(f"Invalid subset array layout: {path}")
    if not np.array_equal(arrays["ids"], np.arange(len(arrays["ids"]))):
        raise ValueError("Subset IDs must preserve accepted source order")
    dtype = np.float64 if split == "test" else np.float32
    return tuple(np.array(arrays[key], dtype=dtype, order="C", copy=True)
                 for key in ("log_diffusivity", "state"))


def load_test_references(subsets_root, scale, arm):
    """Return saved float64 effective directions and FD targets for the new protocol."""
    root = Path(subsets_root).resolve()
    plan = _read_subset_plan(root)
    split_names(plan["specification"]["physical_config"])
    if arm not in _subset_arms(plan["specification"]):
        raise ValueError(f"Requested arm {arm!r} is absent from the materialized subset selection")
    relative = f"x{scale_label(scale)}/{arm}/test.npz"
    path = _subset_path(root, relative)
    if file_sha256(path) != plan["files"][relative]["sha256"]:
        raise ValueError("Corrupt normalized test references")
    arrays = load_npz(path)
    return {key: arrays[key] for key in ("direction_center", "state_derivative_center", "endpoint_distance")}


# Independent saved-triple verification (no PDE solves).
_VERIFY_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VERIFY_DATA = DEFAULT_DATA
DEFAULT_VERIFY_OUTPUT = _VERIFY_PROJECT_ROOT / "data/NRD/checks" / MAIN_NAME / "triples_verification.json"
def _verify_require(condition, message):
    if not condition:
        raise ValueError(message)


def _verify_array_close(actual, expected, description):
    difference = float(np.max(np.abs(actual - expected), initial=0.))
    scale = max(1., float(np.max(np.abs(expected), initial=0.)))
    # A small, explicit roundoff allowance permits equivalent BLAS scheduling.
    tolerance = 64 * np.finfo(np.float64).eps * scale
    _verify_require(difference <= tolerance, f"{description}: max difference {difference} exceeds {tolerance}")
    return difference


def _verify_normalized_dataset(root, report, progress):
    from .generate_data import authenticate_completed_triples, _triple_sample_candidate
    manifest = authenticate_completed_triples(root)
    config = read_json(root / "triples_config.input.json")
    solver = make_solver(config)
    prior = GaussianFEMPrior(solver, config)
    load = solver._load(solver.forcing)
    threshold = max(solver.absolute_tolerance, solver.relative_tolerance*np.linalg.norm(load[solver.interior]))
    report.update(checked_shards=0, checked_triples=0, independently_checked_states=0,
                  max_recomputed_absolute_residual=0., max_parameter_distance_error=0.,
                  prior_reproduced_triples=0, residual_threshold=float(threshold))
    for row in manifest["shards"]:
        arrays = load_npz(raw_path(root, row["file"]))
        count = row["stop"] - row["start"]
        n = config["pde"]["cells_per_axis"] + 1
        fields, states = arrays["log_diffusivity"], arrays["state"]
        members = split_group_size(config, row["split"])
        for key, layout in row["arrays"].items():
            value = arrays[key]
            _verify_require(list(value.shape) == layout["shape"] and str(value.dtype) == layout["dtype"] and np.isfinite(value).all(), f"Invalid {key} in {row['file']}")
        _verify_require(fields.shape == states.shape == (count,members,n,n), "Wrong physical field layout")
        _verify_require(np.array_equal(arrays["ids"], np.arange(row["start"], row["stop"])), "Wrong accepted slot order")
        _verify_require(np.all(states.reshape(count,members,-1)[:,:,solver.boundary] == 0), "Nonzero state boundary")
        # Reconstruct every draw, independently of the stored innovations.
        for index, candidate in enumerate(arrays["candidate_ids"]):
            expected, noise, base = _triple_sample_candidate(prior, config, row["split"], int(candidate), with_base=True)
            _verify_array_close(fields[index], expected, "Prior field reconstruction")
            _verify_array_close(arrays["innovations"][index], noise, "Prior innovation reconstruction")
            if row["split"] == "train":
                _verify_array_close(arrays["base_log_diffusivity"][index], base, "Base reconstruction")
            report["prior_reproduced_triples"] += 1
        if row["split"] == "test":
            expected = test_references(fields, states, prior.mass)
            for key, value in expected.items():
                _verify_array_close(arrays[key], value, f"Float64 test reference {key}")
            distance_error = float(np.max(np.abs(expected["endpoint_distance"] - config["data"]["triple_dataset"]["test_distance"])))
            _verify_require(distance_error < 1e-13, "Wrong test endpoint distance")
            for direction in expected["direction_center"]:
                _verify_require(abs(mass_norm(direction, prior.mass)-1) < 1e-12, "Nonunit effective test direction")
            report["max_parameter_distance_error"] = max(report["max_parameter_distance_error"], distance_error)
        commit = read_json(raw_path(root, row["commit_file"]))
        for group in commit["quality"]:
            for quality in group:
                residual = quality.get("absolute_residual", np.inf)
                _verify_require(quality.get("converged") is True and np.isfinite(residual) and 0 <= residual <= threshold, "Unqualified saved state")
        for point in range(members):
            state = states[0,point].ravel()
            diffusion, _ = solver._diffusion(fields[0,point].ravel())
            residual = float(np.linalg.norm((diffusion@state + solver._reaction(state) - load)[solver.interior]))
            _verify_require(np.isfinite(residual) and residual <= threshold, "Saved nonlinear residual exceeds tolerance")
            report["max_recomputed_absolute_residual"] = max(report["max_recomputed_absolute_residual"], residual)
            report["independently_checked_states"] += 1
        report["checked_shards"] += 1
        report["checked_triples"] += count
    _verify_require(solver.counters["forward_solves"] == 0, "Verifier solved a PDE")
    report.update(status="passed", verification_forward_solves=0, attempt_costs=manifest["attempt_costs"],
                  test_generated_labels=3*config["data"]["triple_dataset"]["test_triples"],
                  test_evaluated_outputs=config["data"]["triple_dataset"]["test_triples"],
                  test_jvp_count=config["data"]["triple_dataset"]["test_triples"])


def verify_triples(data_dir=DEFAULT_VERIFY_DATA, output=DEFAULT_VERIFY_OUTPUT, *, progress=True):
    """Verify a frozen complete dataset, write a small report, raise on failure."""
    root, output = Path(data_dir).resolve(), Path(output).resolve()
    _verify_require(not output.is_relative_to(root) and
                    not (is_main(root) and output.is_relative_to(fno_root(root))),
                    "Place the verification report outside the immutable dataset directory")
    started = time.perf_counter()
    report = {"kind": "independent_NRD_triples_verification", "schema_version": 1,
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "data_dir": str(root),
              "status": "running", "scope": "all shard bytes, arrays, constructions and ledgers; prior RNG and actual nonlinear residuals for the first triple per shard",
              "roundoff_allowance": "64*float64_eps*max(1,max_abs(expected)) for field/RNG reconstruction",
              "verifier_sha256": file_sha256(Path(__file__)),
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}}
    try:
        metadata = {"manifest": root / "triples_manifest.json",
                    "protocol": root / "triples_protocol.json",
                    "input_config": root / "triples_config.input.json"}
        report["fingerprints"] = {key: file_sha256(path) for key, path in metadata.items()}
        _verify_normalized_dataset(root, report, progress)
        _verify_require(report["fingerprints"] == {key: file_sha256(path) for key, path in metadata.items()},
                        "Dataset metadata changed during verification")
    except BaseException as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        report["wall_seconds"] = time.perf_counter() - started
        atomic_write_json(output, report)
    return report
