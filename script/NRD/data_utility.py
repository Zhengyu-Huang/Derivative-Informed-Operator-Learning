"""NRD prior, OU sampling, observations, scales, subsets, and data verification.

The parameter has every P1 nodal degree of freedom, including the boundary.
Whitening is a factorization of the discrete covariance, not a KL truncation.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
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


DEFAULT_CONFIG = Path(__file__).with_name("configs") / "paper_nrd.json"
PROBLEM = "nonlinear_reaction_diffusion"
NEIGHBOR_ONLY_CONSTRUCTION = "three_OU_neighbors_without_base"


def uses_neighbor_only_training(config):
    """Missing marker denotes the historical base-plus-two cohort."""
    construction = config["data"].get("triple_dataset", {}).get("training_construction")
    if construction not in (None, NEIGHBOR_ONLY_CONSTRUCTION):
        raise ValueError("Unsupported triple_dataset.training_construction")
    return construction == NEIGHBOR_ONLY_CONSTRUCTION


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
    neighbors = 3 if uses_neighbor_only_training(config) else 2
    if config["data"]["neighbors_per_center"] != neighbors or config["data"]["training_state_noise"] != 0:
        raise ValueError(f"This data protocol requires {neighbors} neighbors and noise-free training states")
    training_budget = (3 * config["data"]["centers_with_neighbors"] if uses_neighbor_only_training(config)
                       else config["data"]["center_pool_size"] + 2*config["data"]["centers_with_neighbors"])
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


def ou_triple(prior, master_seed, streams, sample_id, time):
    if len(streams) != 3 or len(set(streams)) != 3 or not np.isfinite(time) or time <= 0:
        raise ValueError("OU sampling requires three distinct streams and positive time")
    center = prior.sample(master_seed, streams[0], sample_id)
    innovations = np.stack([prior.sample(master_seed, stream, sample_id) for stream in streams[1:]])
    rho, beta = np.exp(-time), np.sqrt(-np.expm1(-2 * time))
    return np.concatenate([center[None], rho * center[None] + beta * innovations]), innovations


def ou_neighbors(prior, master_seed, streams, sample_id, time):
    """Three conditionally independent OU neighbors; base is metadata only."""
    if len(streams) != 4 or len(set(streams)) != 4 or not np.isfinite(time) or time <= 0:
        raise ValueError("Neighbor-only sampling requires four distinct streams and positive time")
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


def h1_norm_squared(state, solver):
    """Optional state diagnostic; the registered v2 output metric is L2."""
    state = np.asarray(state).reshape(-1)
    return float(state @ ((solver.mass_matrix + solver.stiffness_matrix) @ state))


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
    if config != envelope["protocol"]["config"]:
        raise ValueError("Triple input configuration differs from its frozen protocol")
    return manifest, config, {
        "manifest_sha256": file_sha256(root / "triples_manifest.json"),
        "protocol_sha256": file_sha256(root / "triples_protocol.json"),
        "protocol_hash": envelope["protocol_hash"],
    }


def prepare_cache(data_dir, cache_dir=None):
    """Authenticate all source bytes once; keep reusable arrays as mmap NPYs."""
    root = Path(data_dir).resolve()
    cache = Path(cache_dir).resolve() if cache_dir else root / "training_cache"
    manifest, config, fingerprint = authenticate_dataset(root)
    n = config["pde"]["cells_per_axis"] + 1
    counts = manifest["accepted_triples"]
    shapes = {
        "centers": (counts["train"], n, n),
        "diol": (counts["train"] // 3, 3, n, n),
        "validation": (counts["validation"], 3, n, n),
        "test": (counts["test"], 3, n, n),
    }
    specification = {"schema_version": 1, "dataset_fingerprint": fingerprint,
                     "dtype": "float32", "shapes": {k: list(v) for k, v in shapes.items()},
                     "conversion": "direct cast of saved float64 physical fields and states"}
    with _exclusive_lock(cache):
        protocol_path = cache / "cache_protocol.json"
        if protocol_path.exists():
            if read_json(protocol_path) != specification:
                raise ValueError("Training cache belongs to a different dataset")
        elif any(p.name != ".generation.lock" for p in cache.iterdir()):
            raise ValueError("Unrecognized nonempty training cache")
        else:
            atomic_write_json(protocol_path, specification)
        completion = cache / "cache_manifest.json"
        if completion.exists():
            saved = read_json(completion)
            if saved["specification"] != specification:
                raise ValueError("Cache specification mismatch")
            expected_keys = {f"{split}_{name}" for split in shapes for name in ("fields", "states")}
            if set(saved["arrays"]) != expected_keys:
                raise ValueError("Cache array inventory mismatch")
            for name, record in saved["arrays"].items():
                if record["file"] != name + ".npy":
                    raise ValueError("Unexpected cache array path")
                path = cache / record["file"]
                if not path.is_file() or file_sha256(path) != record["sha256"]:
                    raise ValueError(f"Corrupt training cache: {path}")
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                split = name.rsplit("_", 1)[0]
                if array.shape != shapes[split] or array.dtype != np.dtype("float32"):
                    raise ValueError(f"Invalid cache array layout: {path}")
            return cache, fingerprint, config
        maps = {}
        for split, shape in shapes.items():
            for name in ("fields", "states"):
                key = f"{split}_{name}"
                maps[key] = np.lib.format.open_memmap(cache / (key + ".partial.npy"),
                    mode="w+", dtype=np.float32, shape=shape)
        cursors = {split: 0 for split in counts}
        for index, record in enumerate(manifest["shards"]):
            split, start, stop = record["split"], record["start"], record["stop"]
            if start != cursors[split]:
                raise ValueError("Non-contiguous training source shards")
            for file_key, hash_key in (("file", "sha256"), ("commit_file", "commit_sha256"),
                                       ("attempts_file", "attempts_sha256")):
                path = (root / record[file_key]).resolve()
                if not path.is_relative_to(root) or file_sha256(path) != record[hash_key]:
                    raise ValueError(f"Source checksum mismatch: {path}")
            with np.load(root / record["file"], allow_pickle=False) as source:
                if not np.array_equal(source["ids"], np.arange(start, stop)):
                    raise ValueError("Source IDs disagree with shard bounds")
                for source_key, name in (("log_diffusivity", "fields"), ("state", "states")):
                    value = source[source_key]
                    if value.shape != (stop-start, 3, n, n) or not np.isfinite(value).all():
                        raise ValueError(f"Invalid source {source_key}")
                    if split == "train":
                        maps[f"centers_{name}"][start:stop] = value[:, 0]
                        end = min(stop, shapes["diol"][0])
                        if start < end:
                            maps[f"diol_{name}"][start:end] = value[:end-start]
                    else:
                        maps[f"{split}_{name}"][start:stop] = value
            cursors[split] = stop
            if (index+1) % 32 == 0 or index+1 == len(manifest["shards"]):
                print(f"NRD training cache: {index+1}/{len(manifest['shards'])} shards", flush=True)
        if cursors != counts:
            raise ValueError("Source count mismatch")
        records = {}
        for key in list(maps):
            maps[key].flush()
            del maps[key]
            target = cache / (key + ".npy")
            os.replace(cache / (key + ".partial.npy"), target)
            records[key] = {"file": target.name, "sha256": file_sha256(target)}
        atomic_write_json(completion, {"specification": specification, "arrays": records})
    return cache, fingerprint, config


def load_arrays(cache, split, count=None):
    """Read only the selected training prefix into writable contiguous CPU RAM."""
    arrays = []
    for name in ("fields", "states"):
        array = np.load(Path(cache) / f"{split}_{name}.npy", mmap_mode="r", allow_pickle=False)
        end = len(array) if count is None else count
        if end < 1 or end > len(array):
            raise ValueError(f"Requested {end} samples from a pool of {len(array)}")
        arrays.append(np.array(array[:end], dtype=np.float32, copy=True, order="C"))
    return tuple(arrays)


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


def _subset_path(root, relative):
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Subset/source path escapes its root: {relative}")
    return path


def _subset_requests(scales, base, validation, test):
    scales = normalize_scales(scales)
    if any(scale not in SUBSET_SCALES for scale in scales):
        raise ValueError("Materialized NRD subsets support x0.25, x0.5, x1 and x2")
    for label, value in (("validation_triples", validation), ("test_triples", test)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{label} must be a positive integer")
    scales = tuple(sorted(scales))
    counts = {scale_label(scale): {"diol_triples": scaled_triple_count(base, scale),
              "output_centers": 3 * scaled_triple_count(base, scale),
              "forward_labels_per_arm": 3 * scaled_triple_count(base, scale)} for scale in scales}
    return scales, counts


def _source_subset_specification(data_dir, scales, base, validation, test):
    """Authenticate source bytes used by the chosen prefixes; never run a PDE."""
    root = Path(data_dir).resolve()
    scales, counts = _subset_requests(scales, base, validation, test)
    manifest, config, fingerprint = authenticate_dataset(root)
    required = {"train": max(row["output_centers"] for row in counts.values()),
                "validation": validation, "test": test}
    available = manifest["accepted_triples"]
    settings = config["data"]["triple_dataset"]
    declared = {split: settings[f"{split}_triples"] for split in SUBSET_SPLITS}
    if (any(isinstance(count, bool) or not isinstance(count, int) or count < 1
            for count in declared.values()) or available != declared):
        raise ValueError("Source counts disagree with the frozen scientific configuration")
    if set(available) != set(SUBSET_SPLITS) or any(required[k] > available[k] for k in required):
        raise ValueError(f"Insufficient complete source triples: require {required}, have {available}")
    source_files = {name: file_sha256(root / name) for name in
                    ("triples_config.input.json", "triples_protocol.json", "triples_manifest.json")}
    cursors = {split: 0 for split in SUBSET_SPLITS}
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
            _subset_path(root, record[file_key])
        committed = _triple_verified_record(root, (split, start, stop), fingerprint["protocol_hash"])
        if committed is None or record != {key: value for key, value in committed.items() if key != "quality"}:
            raise ValueError("Source manifest differs from its committed shard metadata/checksum")
        ledger = _triple_ledger_summary(root / record["attempts_file"], fingerprint["protocol_hash"],
                                         split, start, stop)
        if ledger != committed.get("attempts"):
            raise ValueError("Source attempt ledger differs from its committed accounting")
        n = config["pde"]["cells_per_axis"] + 1
        layouts = committed.get("arrays", {})
        for key in ("log_diffusivity", "state"):
            if layouts.get(key) != {"shape": [stop-start, 3, n, n], "dtype": "float64"}:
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
            "dtype": "float32", "conversion": "direct cast of saved float64 physical fields and states",
            "training_order": "ascending accepted slot ID; no shuffling or new PDE solves",
            "point_order": {"train": ["center", "neighbor_1", "neighbor_2"],
                            "validation": ["center", "neighbor_1", "neighbor_2"],
                            "test": ["center", "minus", "plus"]},
            "control": "equal forward-label count, with shared center labels and nested prefixes"}
    if uses_neighbor_only_training(config):
        spec["point_order"]["train"] = ["neighbor_1", "neighbor_2", "neighbor_3"]
        spec["control"] = "equal forward-label count; FNO uses first neighbor of first 3N accepted groups; DIOL uses all neighbors of first N groups"
        spec["base_role"] = "sampling metadata only; never included in subset fields or states"
    return spec


def _subset_inventory(specification):
    return [f"x{label}/{arm}/{name}" for label in specification["counts"] for arm in SUBSET_ARMS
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
    return plan


def plan_subsets(data_dir, output_dir=None, *, scales=SUBSET_SCALES, base_diol_triples=1024,
                 validation_triples=512, test_triples=64):
    """Read-only authenticated plan for equal-label, nested materialized subsets."""
    spec = _source_subset_specification(data_dir, scales, base_diol_triples,
                                         validation_triples, test_triples)
    root = Path(output_dir).resolve() if output_dir else Path(data_dir).resolve() / "subsets"
    return _seal_subset_plan({"schema_version": 1, "status": "planned", "output_dir": str(root),
            "specification": spec, "specification_hash": canonical_hash(spec),
            "expected_files": _subset_inventory(spec), "files": {}, "checks": {}})


def _read_subset_sources(spec):
    """Load only the largest requested prefixes; this matches the old cache casts."""
    n = spec["nodes_per_axis"]
    counts = {"centers": max(row["output_centers"] for row in spec["counts"].values()),
              "diol": max(row["diol_triples"] for row in spec["counts"].values()),
              "validation": spec["validation_triples"], "test": spec["test_triples"]}
    arrays = {}
    for split, count in counts.items():
        shape = (count, n, n) if split == "centers" else (count, 3, n, n)
        arrays[split] = {key: np.empty(shape, dtype=np.float32)
                         for key in ("log_diffusivity", "state")}
        arrays[split]["ids"] = np.arange(count, dtype=np.int64)
    root = Path(spec["source_root"])
    for record in spec["used_shards"]:
        start, stop, split = record["start"], record["stop"], record["split"]
        path = _subset_path(root, record["file"])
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
                if value.shape != (stop-start, 3, n, n) or not np.isfinite(value).all():
                    raise ValueError(f"Invalid source array {key}: {path}")
                for target in (("centers", "diol") if split == "train" else (split,)):
                    end = min(stop, counts[target])
                    if start < end:
                        selected = value[:end-start, 0] if target == "centers" else value[:end-start]
                        converted = selected.astype(np.float32)
                        if not np.isfinite(converted).all():
                            raise ValueError(f"Source exceeds finite float32 range: {path}")
                        arrays[target][key][start:end] = converted
    return arrays


def _subset_config(spec, label, arm):
    count = spec["counts"][label]
    return {"schema_version": 1, "scale": float(label), "arm": arm,
            "source_fingerprint": spec["source_fingerprint"],
            "physical_config": spec["physical_config"],
            "training_samples": count["diol_triples"] if arm == "diol" else count["output_centers"],
            "training_forward_labels": count["forward_labels_per_arm"],
            ("shared_training_first_endpoints" if uses_neighbor_only_training(spec["physical_config"])
             else "shared_training_centers"): count["diol_triples"],
            "validation_triples": spec["validation_triples"], "test_triples": spec["test_triples"],
            "dtype": "float32", "training_selection": "first accepted triples" if arm == "diol"
                                                        else ("first neighbor of first accepted groups" if uses_neighbor_only_training(spec["physical_config"])
                                                              else "centers of first accepted triples"),
            "point_order": spec["point_order"], "files": {s: s + ".npz" for s in SUBSET_SPLITS}}


def _subset_expected_arrays(arrays, spec, label, arm, split):
    source = ("diol" if arm == "diol" else "centers") if split == "train" else split
    count = (spec["counts"][label]["diol_triples" if arm == "diol" else "output_centers"]
             if split == "train" else spec[split + "_triples"])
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
    prior = None
    for label, counts in spec["counts"].items():
        saved = {}
        for arm in SUBSET_ARMS:
            saved[arm] = load_npz(root / f"x{label}/{arm}/train.npz")
            expected_count = counts["diol_triples" if arm == "diol" else "output_centers"]
            if not np.array_equal(saved[arm]["ids"], np.arange(expected_count)):
                raise ValueError("Subset training order mismatch")
            for split in ("validation", "test"):
                path = root / f"x{label}/{arm}/{split}.npz"
                digest = file_sha256(path)
                known = checks["common_validation_and_test"].setdefault(split, digest)
                if digest != known:
                    raise ValueError("Validation/test files are not byte-identical across arms and scales")
        for key in ("log_diffusivity", "state"):
            if not np.array_equal(saved["diol"][key][:, 0], saved["output"][key][:counts["diol_triples"]]):
                raise ValueError("DIOL/output shared centers differ")
        checks["shared_centers"][label] = {"count": counts["diol_triples"], "equal": True}
        if prior is not None:
            for arm in SUBSET_ARMS:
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


def build_subsets(data_dir, output_dir=None, *, scales=SUBSET_SCALES, base_diol_triples=1024,
                  validation_triples=512, test_triples=64):
    """Materialize authenticated prefixes, resuming without overwriting conflicts.

    DIOL stores [sample,3,x,y] labels; output stores [sample,x,y] center labels.
    Validation and test remain triples for both arms. Existing PDE data is read only.
    """
    planned = plan_subsets(data_dir, output_dir, scales=scales, base_diol_triples=base_diol_triples,
                            validation_triples=validation_triples, test_triples=test_triples)
    root, spec = Path(planned["output_dir"]), planned["specification"]
    with _exclusive_lock(root):
        _check_subset_staging(root)
        plan_path = root / "subset_plan.json"
        if plan_path.exists():
            plan = _read_subset_plan(root)
            if plan["specification"] != spec or plan["expected_files"] != planned["expected_files"]:
                raise ValueError("Subset directory belongs to a different source or selection")
            if plan["status"] == "complete":
                return authenticate_subsets(root)[0]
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
        unexpected = {str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*") if p.is_file()}
        unexpected -= set(plan["expected_files"]) | {"subset_plan.json", ".generation.lock"}
        unexpected = {relative for relative in unexpected if not relative.startswith(".subset_staging/")}
        if unexpected:
            raise ValueError(f"Unexpected files in subset directory: {sorted(unexpected)}")
        arrays = _read_subset_sources(spec)
        shared = {}
        for label in spec["counts"]:
            for arm in SUBSET_ARMS:
                for split in SUBSET_SPLITS:
                    relative = f"x{label}/{arm}/{split}.npz"
                    path = root / relative
                    expected = _subset_expected_arrays(arrays, spec, label, arm, split)
                    if path.exists():
                        _assert_subset_arrays(path, expected)
                    elif split != "train" and split in shared:
                        _subset_atomic_write(root, path, copy_from=shared[split])
                    else:
                        _subset_atomic_write(root, path, arrays=expected)
                    if split != "train":
                        shared.setdefault(split, path)
                    plan["files"][relative] = {"sha256": file_sha256(path), "bytes": path.stat().st_size,
                        "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                                   for key, value in expected.items()}}
                    plan = _seal_subset_plan(plan)
                    _subset_atomic_json(root, plan_path, plan)
                relative = f"x{label}/{arm}/config.json"
                path, wanted = root / relative, _subset_config(spec, label, arm)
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
        return plan


def authenticate_subsets(subsets_root, *, data_dir=None, scales=None, base_diol_triples=None,
                         validation_triples=None, test_triples=None):
    """Check frozen source/selection and every saved file, without changing them.

    Returns (plan, physical_config, source_fingerprint), matching dataset authentication.
    Requested scales may be a subset of the saved materialized scales.
    """
    root = Path(subsets_root).resolve()
    plan = _read_subset_plan(root)
    spec = plan["specification"]
    if plan["status"] != "complete" or set(plan["files"]) != set(_subset_inventory(spec)):
        raise ValueError("Training requires complete materialized subsets")
    if data_dir is not None and Path(data_dir).resolve() != Path(spec["source_root"]):
        raise ValueError("Subset source root mismatch")
    for key, wanted in (("base_diol_triples", base_diol_triples), ("validation_triples", validation_triples),
                        ("test_triples", test_triples)):
        if wanted is not None and spec[key] != wanted:
            raise ValueError(f"Subset {key} mismatch")
    if scales is not None:
        requested, _ = _subset_requests(scales, spec["base_diol_triples"],
                                         spec["validation_triples"], spec["test_triples"])
        if not set(requested).issubset(spec["scales"]):
            raise ValueError("Requested scales are absent from the materialized subsets")
    current = _source_subset_specification(spec["source_root"], spec["scales"], spec["base_diol_triples"],
                                           spec["validation_triples"], spec["test_triples"])
    if current != spec:
        raise ValueError("Subset source authentication or frozen selection changed")
    for relative, record in plan["files"].items():
        path = _subset_path(root, relative)
        if not path.is_file() or path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]:
            raise ValueError(f"Corrupt subset file: {path}")
    if _subset_comparison_checks(root, spec) != plan["checks"]:
        raise ValueError("Subset overlap/nesting checks differ from the frozen plan")
    return plan, spec["physical_config"], spec["source_fingerprint"]


def load_subset_arrays(subsets_root, scale, arm, split):
    """Load a selected saved arm/split into writable contiguous float32 arrays."""
    if arm not in SUBSET_ARMS or split not in SUBSET_SPLITS:
        raise ValueError("Choose arm diol/output and split train/validation/test")
    root = Path(subsets_root).resolve()
    plan = _read_subset_plan(root)
    label = scale_label(scale)
    if plan["status"] != "complete" or label not in plan["specification"]["counts"]:
        raise ValueError("Requested subset is not complete")
    relative = f"x{label}/{arm}/{split}.npz"
    path, record = root / relative, plan["files"][relative]
    configuration = f"x{label}/{arm}/config.json"
    if (file_sha256(root / configuration) != plan["files"][configuration]["sha256"]
            or read_json(root / configuration) != _subset_config(plan["specification"], label, arm)):
        raise ValueError(f"Corrupt subset configuration: {root / configuration}")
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
    return tuple(np.array(arrays[key], dtype=np.float32, order="C", copy=True)
                 for key in ("log_diffusivity", "state"))


# Independent saved-triple verification (no PDE solves).
_VERIFY_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VERIFY_DATA = _VERIFY_PROJECT_ROOT / "data/NRD/data/m3_t2p5e-3"
DEFAULT_VERIFY_OUTPUT = _VERIFY_PROJECT_ROOT / "data/NRD/checks/m3_t2p5e-3/triples_verification.json"
_VERIFY_SPLITS = ("train", "validation", "test")
_VERIFY_STREAMS = {"train": [10, 11, 12], "validation": [20, 21, 22], "test": [30, 31]}
_VERIFY_AUDIT_KEYS = (
    "forward_attempts", "finished_forward_attempts", "passed_point_checks",
    "failed_point_checks", "accepted_candidate_attempts", "rejected_candidate_attempts",
    "interrupted_evaluations", "incomplete_log_lines",
)
_VERIFY_ARRAY_KEYS = {"log_diffusivity", "state", "innovations", "ids", "candidate_ids"}


def _verify_require(condition, message):
    if not condition:
        raise ValueError(message)


def _verify_read_json(path):
    def nonfinite(token):
        raise ValueError(f"Nonfinite JSON constant {token} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=nonfinite)


def _verify_integer(value, name, minimum=0):
    _verify_require(not isinstance(value, bool) and isinstance(value, int) and value >= minimum,
             f"Invalid integer {name}: {value!r}")
    return value


def _verify_checked_path(root, relative, expected):
    _verify_require(relative == expected, f"Unexpected artifact path: {relative!r}, expected {expected!r}")
    path = (root / relative).resolve()
    _verify_require(path.is_relative_to(root) and path.is_file(), f"Missing or external artifact: {path}")
    return path


def _verify_check_hash(path, expected):
    actual = file_sha256(path)
    _verify_require(actual == expected, f"SHA256 mismatch: {path}")
    return actual


def _verify_ledger_audit(path, protocol_hash, split, start, stop, total, max_attempts):
    """Reconstruct costs without importing the generation engine's audit code."""
    audit = {key: 0 for key in _VERIFY_AUDIT_KEYS}
    audit.update(solver_counters={}, rejected_candidates=[])
    pending, seen_evaluations, finished = {}, set(), set()
    passed_points, accepted = {}, set()
    unknown = {"unmatched_finished_evaluations": 0, "malformed_line_numbers": [],
               "aborted_events": 0}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                audit["incomplete_log_lines"] += 1
                unknown["malformed_line_numbers"].append(line_number)
                continue
            _verify_require(isinstance(event, dict), f"Invalid event in {path}:{line_number}")
            identity = {"protocol_hash": protocol_hash, "split": split, "start": start, "stop": stop}
            _verify_require(all(event.get(key) == value for key, value in identity.items()),
                     f"Foreign ledger event in {path}:{line_number}")
            kind = event.get("event")
            _verify_require(kind in {"point_started", "point_finished", "candidate_accepted",
                              "candidate_rejected", "shard_aborted"},
                     f"Unknown ledger event {kind!r} in {path}:{line_number}")
            if kind == "shard_aborted":
                unknown["aborted_events"] += 1
                continue
            slot = _verify_integer(event.get("id"), "event id")
            retry = _verify_integer(event.get("retry"), "event retry")
            candidate = _verify_integer(event.get("candidate_id"), "event candidate_id")
            _verify_require(start <= slot < stop and retry < max_attempts and candidate == slot + retry * total,
                     f"Invalid slot/retry mapping in {path}:{line_number}")
            run_id = event.get("run_id")
            _verify_require(isinstance(run_id, str) and bool(run_id), f"Missing run id in {path}:{line_number}")
            candidate_key = (run_id, slot, retry)
            if kind.startswith("point_"):
                point = _verify_integer(event.get("point"), "point")
                _verify_require(point < 3, f"Invalid point in {path}:{line_number}")
                evaluation = event.get("evaluation_id")
                _verify_require(evaluation == f"{run_id}:{slot}:{retry}:{point}",
                         f"Invalid evaluation id in {path}:{line_number}")
                if kind == "point_started":
                    _verify_require(evaluation not in seen_evaluations, f"Duplicate started evaluation in {path}")
                    seen_evaluations.add(evaluation)
                    pending[evaluation] = True
                    audit["forward_attempts"] += 1
                else:
                    _verify_require(evaluation not in finished, f"Duplicate finished evaluation in {path}")
                    finished.add(evaluation)
                    if evaluation not in pending:
                        unknown["unmatched_finished_evaluations"] += 1
                    pending.pop(evaluation, None)
                    audit["finished_forward_attempts"] += 1
                    qualified = event.get("qualified")
                    _verify_require(type(qualified) is bool, f"Missing qualification flag in {path}:{line_number}")
                    audit["passed_point_checks" if qualified else "failed_point_checks"] += 1
                    if qualified:
                        passed_points.setdefault(candidate_key, set()).add(point)
                    counters = event.get("solver_counters")
                    _verify_require(isinstance(counters, dict), f"Missing solver costs in {path}:{line_number}")
                    for key, value in counters.items():
                        value = _verify_integer(value, f"solver counter {key}")
                        audit["solver_counters"][key] = audit["solver_counters"].get(key, 0) + value
            elif kind == "candidate_rejected":
                audit["rejected_candidate_attempts"] += 1
                audit["rejected_candidates"].append({"id": slot, "retry": retry, "candidate_id": candidate})
            else:
                _verify_require(passed_points.get(candidate_key) == {0, 1, 2},
                         f"Accepted candidate lacks three successful point checks in {path}:{line_number}")
                audit["accepted_candidate_attempts"] += 1
                accepted.add((slot, candidate))
    audit["interrupted_evaluations"] = len(pending)
    return audit, accepted, unknown


def _verify_array_close(actual, expected, description):
    difference = float(np.max(np.abs(actual - expected), initial=0.))
    scale = max(1., float(np.max(np.abs(expected), initial=0.)))
    # A small, explicit roundoff allowance permits equivalent BLAS scheduling.
    tolerance = 64 * np.finfo(np.float64).eps * scale
    _verify_require(difference <= tolerance, f"{description}: max difference {difference} exceeds {tolerance}")
    return difference


def _verify_triple_dataset(root, report, progress):
    protocol_path = root / "triples_protocol.json"
    manifest_path = root / "triples_manifest.json"
    input_path = root / "triples_config.input.json"
    saved, manifest = _verify_read_json(protocol_path), _verify_read_json(manifest_path)
    protocol = saved["protocol"]
    protocol_hash = canonical_hash(protocol)
    _verify_require(saved.get("protocol_hash") == protocol_hash == manifest.get("protocol_hash"),
             "Protocol fingerprint mismatch")
    _verify_require(protocol.get("kind") == "quality_filtered_NRD_triples" and protocol.get("schema_version") in (1, 2),
             "Unsupported triple protocol")
    _verify_require(manifest.get("status") == "complete", "Dataset is not complete; verification requires a frozen complete manifest")
    config = protocol["config"]
    validate_config(config)
    _verify_require(_verify_read_json(input_path) == config, "Saved input configuration disagrees with protocol")
    report["fingerprints"] = {"protocol": file_sha256(protocol_path), "manifest": file_sha256(manifest_path),
                              "input_config": file_sha256(input_path), "protocol_hash": protocol_hash}
    # Producer hashes belong to the historical generation run, not this reader.
    # Authenticate all frozen scientific conventions and bytes before auditing
    # arrays/residuals below; reorganizing the reader cannot invalidate labels.
    from .generate_data import authenticate_completed_triples
    _verify_require(authenticate_completed_triples(root, config=config) == manifest,
             "Complete dataset changed during authentication")
    plan = protocol["plan"]
    streams = {split: list(values) for split, values in _VERIFY_STREAMS.items()}
    no_base = uses_neighbor_only_training(config)
    if no_base:
        streams["train"].append(13)
    _verify_require(manifest["plan"] == plan and plan.get("streams") == streams, "Plan or random streams differ")
    data = config["data"]["triple_dataset"]
    counts = {split: _verify_integer(data[f"{split}_triples"], f"{split} count") for split in _VERIFY_SPLITS}
    shard_size = _verify_integer(data["shard_size"], "shard_size", 1)
    retries = _verify_integer(data["max_attempts_per_slot"], "max_attempts_per_slot", 1)
    _verify_require(plan["shard_size"] == shard_size, "Shard size differs between plan and configuration")
    for split in _VERIFY_SPLITS:
        _verify_require(plan["splits"][split]["triples"] == counts[split]
                 and plan["splits"][split]["time"] == data[f"{split}_time"], f"Inconsistent plan for {split}")
    tasks = [(split, start, min(start + shard_size, count))
             for split, count in counts.items() for start in range(0, count, shard_size)]
    _verify_require(manifest["accepted_triples"] == counts, "Accepted split counts are incomplete")
    _verify_require(manifest["committed_forward_labels"] == 3 * sum(counts.values()), "Committed label count differs")
    _verify_require(manifest["committed_shards"] == manifest["total_shards"] == len(tasks), "Shard count differs")
    entries = {(entry["split"], entry["start"], entry["stop"]): entry for entry in manifest["shards"]}
    _verify_require(len(entries) == len(manifest["shards"]) and set(entries) == set(tasks), "Missing, duplicate, or unexpected shards")
    for split in _VERIFY_SPLITS:
        expected_names = {f"{start:08d}-{stop:08d}{suffix}" for stage, start, stop in tasks
                          if stage == split for suffix in (".npz", ".json", ".attempts.jsonl")}
        actual_names = {path.name for path in (root / split).glob("*") if path.is_file()}
        _verify_require(actual_names == expected_names, f"Unexpected or missing files in split {split}")

    solver = make_solver(config)
    _verify_require(solver.metadata() == protocol["solver"], "Current solver metadata differs from generation")
    prior = GaussianFEMPrior(solver, config)
    load = solver._load(solver.forcing)
    load_norm = float(np.linalg.norm(load[solver.interior]))
    threshold = max(solver.absolute_tolerance, solver.relative_tolerance * load_norm)
    _verify_require(np.isfinite(threshold) and threshold > 0, "Invalid residual tolerance")
    report.update(nodes_per_axis=solver.n, parameter_dimension=prior.dimension,
                  residual_threshold=threshold, load_norm=load_norm, total_shards=len(tasks),
                  split_triples=counts, committed_forward_labels=3 * sum(counts.values()),
                  checked_shards=0, checked_triples=0, prior_reproduced_triples=0,
                  independently_checked_states=0, max_recomputed_absolute_residual=0.,
                  max_stored_absolute_residual=0., max_ou_construction_difference=0.,
                  max_prior_reproduction_difference=0., unknown_attempt_histories=[])
    total_costs = {key: 0 for key in _VERIFY_AUDIT_KEYS}
    total_costs["solver_counters"] = {}
    candidate_seen = {split: set() for split in _VERIFY_SPLITS}
    for shard_number, (split, start, stop) in enumerate(tasks, 1):
        entry = entries[(split, start, stop)]
        stem = f"{split}/{start:08d}-{stop:08d}"
        commit_path = _verify_checked_path(root, entry["commit_file"], stem + ".json")
        _verify_check_hash(commit_path, entry["commit_sha256"])
        record = _verify_read_json(commit_path)
        comparison = {key: value for key, value in record.items() if key != "quality"}
        comparison.update(commit_file=entry["commit_file"], commit_sha256=entry["commit_sha256"])
        _verify_require(comparison == entry, f"Manifest entry differs from full commit: {commit_path}")
        _verify_require(all(record.get(key) == value for key, value in
                     {"protocol_hash": protocol_hash, "split": split, "start": start, "stop": stop}.items()),
                 f"Foreign shard identity: {commit_path}")
        data_path = _verify_checked_path(root, record["file"], stem + ".npz")
        ledger_path = _verify_checked_path(root, record["attempts_file"], stem + ".attempts.jsonl")
        _verify_check_hash(data_path, record["sha256"])
        _verify_check_hash(ledger_path, record["attempts_sha256"])
        audit, accepted, unknown = _verify_ledger_audit(ledger_path, protocol_hash, split, start, stop, counts[split], retries)
        _verify_require(audit == record["attempts"], f"Ledger totals disagree with commit: {ledger_path}")
        for key in _VERIFY_AUDIT_KEYS:
            total_costs[key] += audit[key]
        for key, value in audit["solver_counters"].items():
            total_costs["solver_counters"][key] = total_costs["solver_counters"].get(key, 0) + value
        if audit["interrupted_evaluations"] or audit["incomplete_log_lines"] or unknown["unmatched_finished_evaluations"]:
            report["unknown_attempt_histories"].append({"file": record["attempts_file"],
                "interrupted_evaluations": audit["interrupted_evaluations"], **unknown})

        t = float(data[f"{split}_time"])
        beta, rho = float(np.sqrt(-np.expm1(-2 * t))), float(np.exp(-t))
        order = ["center", "minus", "plus"] if split == "test" else ["center", "OU_neighbor_1", "OU_neighbor_2"]
        neighbors_only = no_base and split == "train"
        if neighbors_only:
            order = ["OU_neighbor_1", "OU_neighbor_2", "OU_neighbor_3"]
        _verify_require(record["time"] == t and record["beta"] == beta and record["rho"] == rho
                 and record["rho_applied"] is (split != "test") and record["member_order"] == order,
                 f"Incorrect sampling metadata: {commit_path}")
        expected_kind = "centered_symmetric" if split == "test" else "stationary_OU_two_neighbors"
        if neighbors_only:
            expected_kind = "stationary_OU_three_neighbors_without_base"
        _verify_require(record["sampling_kind"] == expected_kind, f"Incorrect sampling kind: {commit_path}")
        batch, n = stop - start, solver.n
        shapes = {"log_diffusivity": (batch, 3, n, n), "state": (batch, 3, n, n),
                  "innovations": (batch, 3 if neighbors_only else (1 if split == "test" else 2), n, n),
                  "ids": (batch,), "candidate_ids": (batch,)}
        if neighbors_only:
            shapes["base_log_diffusivity"] = (batch, n, n)
        with np.load(data_path, allow_pickle=False) as archive:
            _verify_require(set(archive.files) == set(shapes), f"Unexpected NPZ arrays: {data_path}")
            arrays = {key: archive[key] for key in shapes}
        for key, array in arrays.items():
            expected_dtype = np.dtype("int64" if key in {"ids", "candidate_ids"} else "float64")
            _verify_require(array.shape == shapes[key] and array.dtype == expected_dtype
                     and array.flags.c_contiguous and np.isfinite(array).all(), f"Invalid {key} in {data_path}")
            _verify_require(record["arrays"][key] == {"shape": list(array.shape), "dtype": str(array.dtype)},
                     f"Array metadata mismatch: {data_path}, {key}")
        ids, candidates = arrays["ids"], arrays["candidate_ids"]
        _verify_require(np.array_equal(ids, np.arange(start, stop, dtype=np.int64)), f"Non-contiguous ids: {data_path}")
        difference = candidates - ids
        _verify_require(np.all(difference >= 0) and np.all(difference % counts[split] == 0)
                 and np.all(difference // counts[split] < retries), f"Invalid candidate ids: {data_path}")
        _verify_require(not candidate_seen[split].intersection(map(int, candidates)) and len(set(map(int, candidates))) == batch,
                 f"Duplicate candidates: {data_path}")
        candidate_seen[split].update(map(int, candidates))
        _verify_require(all((int(slot), int(candidate)) in accepted for slot, candidate in zip(ids, candidates)),
                 f"Saved candidate has no successful ledger record: {data_path}")
        fields, states, innovations = arrays["log_diffusivity"], arrays["state"], arrays["innovations"]
        _verify_require(np.all(states.reshape(batch, 3, -1)[:, :, solver.boundary] == 0), f"Nonzero state boundary: {data_path}")
        base_fields = arrays["base_log_diffusivity"] if neighbors_only else fields[:, 0]
        if neighbors_only:
            expected_fields = rho * base_fields[:, None] + beta * innovations
        elif split == "test":
            expected_fields = np.stack((fields[:, 0] - beta * innovations[:, 0] / 2,
                                        fields[:, 0] + beta * innovations[:, 0] / 2), axis=1)
        else:
            expected_fields = rho * fields[:, :1] + beta * innovations
        construction_difference = _verify_array_close(fields if neighbors_only else fields[:, 1:], expected_fields, f"Triple construction in {data_path}")
        report["max_ou_construction_difference"] = max(report["max_ou_construction_difference"], construction_difference)
        first_candidate = int(candidates[0])
        expected_center = prior.sample(config["seed"], streams[split][0], first_candidate)
        expected_noise = np.stack([prior.sample(config["seed"], stream, first_candidate) for stream in streams[split][1:]])
        reproduction_difference = max(_verify_array_close(base_fields[0], expected_center, f"Base RNG in {data_path}"),
            _verify_array_close(innovations[0], expected_noise, f"Innovation RNG in {data_path}"))
        report["max_prior_reproduction_difference"] = max(report["max_prior_reproduction_difference"], reproduction_difference)
        qualities = record["quality"]
        _verify_require(len(qualities) == batch and all(len(group) == 3 for group in qualities), f"Invalid quality table: {commit_path}")
        for group_quality in qualities:
            for quality in group_quality:
                residual = quality.get("absolute_residual")
                _verify_require(quality.get("converged") is True and isinstance(residual, (int, float))
                         and np.isfinite(residual) and 0 <= residual <= threshold, f"Unqualified saved state: {commit_path}")
                report["max_stored_absolute_residual"] = max(report["max_stored_absolute_residual"], float(residual))
        for point in range(3):
            state = states[0, point].reshape(-1)
            diffusion, _ = solver._diffusion(fields[0, point].reshape(-1))
            residual = (diffusion @ state + solver._reaction(state) - load)[solver.interior]
            residual_norm = float(np.linalg.norm(residual))
            _verify_require(np.isfinite(residual_norm) and residual_norm <= threshold,
                     f"Independent nonlinear residual failed: {data_path}, point {point}, {residual_norm} > {threshold}")
            report["max_recomputed_absolute_residual"] = max(report["max_recomputed_absolute_residual"], residual_norm)
            report["independently_checked_states"] += 1
        report["checked_shards"] += 1
        report["checked_triples"] += batch
        report["prior_reproduced_triples"] += 1
        del arrays, fields, states, innovations, expected_fields
        if progress and (shard_number % 32 == 0 or shard_number == len(tasks)):
            print(f"NRD triple verification: {shard_number}/{len(tasks)} shards", flush=True)
    _verify_require(total_costs == manifest["attempt_costs"], "Manifest costs differ from independently audited attempt ledgers")
    _verify_check_hash(manifest_path, report["fingerprints"]["manifest"])
    _verify_check_hash(protocol_path, report["fingerprints"]["protocol"])
    _verify_check_hash(input_path, report["fingerprints"]["input_config"])
    _verify_require(solver.counters["forward_solves"] == 0, "Verifier unexpectedly invoked a forward solve")
    report.update(attempt_costs=total_costs, verification_forward_solves=0,
                  current_generation_source_hashes_valid=True,
                  status="verified_with_unknown_attempt_costs" if report["unknown_attempt_histories"] else "passed")


def verify_triples(data_dir=DEFAULT_VERIFY_DATA, output=DEFAULT_VERIFY_OUTPUT, *, progress=True):
    """Verify a frozen complete dataset, write a small report, raise on failure."""
    root, output = Path(data_dir).resolve(), Path(output).resolve()
    _verify_require(not output.is_relative_to(root), "Place the verification report outside the immutable dataset directory")
    started = time.perf_counter()
    report = {"kind": "independent_NRD_triples_verification", "schema_version": 1,
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "data_dir": str(root),
              "status": "running", "scope": "all shard bytes, arrays, constructions and ledgers; prior RNG and actual nonlinear residuals for the first triple per shard",
              "roundoff_allowance": "64*float64_eps*max(1,max_abs(expected)) for field/RNG reconstruction",
              "verifier_sha256": file_sha256(Path(__file__)),
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}}
    try:
        _verify_triple_dataset(root, report, progress)
    except BaseException as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        report["wall_seconds"] = time.perf_counter() - started
        atomic_write_json(output, report)
    return report
