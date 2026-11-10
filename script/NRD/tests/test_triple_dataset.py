"""Small real-FEM checks of OU training and symmetric test triples.

Only tiny temporary datasets are generated; the full training configuration
is inspected without performing its solves.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.NRD import generate_data as triple_dataset
from script.NRD.data_utility import GaussianFEMPrior, file_sha256, load_config, make_solver

TRIPLES_CONFIG = PROJECT_ROOT / "script/NRD/configs/nrd_triples.json"


@pytest.fixture
def tiny_config():
    config = load_config(TRIPLES_CONFIG)
    config["pde"]["cells_per_axis"] = 3
    config["inverse"]["parameter_dimension"] = 16
    config["data"]["triple_dataset"].update(
        train_triples=2, validation_triples=1, test_triples=1, shard_size=1,
    )
    return config


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def test_default_cli_dry_run_has_requested_counts_without_creating_data(tmp_path, monkeypatch):
    from script.NRD import generate_data
    from script.NRD.fem_solver import NRDFEMSolver

    def forbidden_solve(*_args, **_kwargs):
        raise AssertionError("The default dataset plan must not solve a PDE")

    monkeypatch.setattr(NRDFEMSolver, "solve", forbidden_solve)
    output = tmp_path / "absent_dataset"
    plan = generate_data.main(["--triples", "--dry-run", "--output-dir", str(output)])
    assert not output.exists()
    assert plan["splits"]["train"]["triples"] == 24576
    assert plan["splits"]["validation"]["triples"] == 512
    assert plan["splits"]["test"]["triples"] == 64
    assert plan["splits"]["train"]["time"] == 0.0025
    assert plan["splits"]["validation"]["time"] == 0.00125
    assert plan["splits"]["train"]["base_has_label"] is False
    assert plan["streams"]["train"] == [10, 11, 12, 13]
    assert plan["splits"]["test"]["time"] == 0.005
    assert plan["total_triples"] == 25152
    assert plan["minimum_forward_solves"] == 75456


def split_arrays(root, split):
    shards = [read_npz(path) for path in sorted((root / split).glob("*.npz"))]
    assert shards, f"Expected committed {split} arrays"
    return {name: np.concatenate([shard[name] for shard in shards]) for name in shards[0]}


def events(root, split):
    return [json.loads(line) for path in sorted((root / split).glob("*.attempts.jsonl"))
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def assert_triple_science(root, config):
    solver = make_solver(config)
    prior = GaussianFEMPrior(solver, config)
    load_norm = np.linalg.norm(solver._load(solver.forcing)[solver.interior])
    tolerance = max(solver.absolute_tolerance, solver.relative_tolerance * load_norm)
    all_centers = []
    settings = config["data"]["triple_dataset"]
    for split in ("train", "validation", "test"):
        count = settings[f"{split}_triples"]
        arrays = split_arrays(root, split)
        fields, states, noise = arrays["log_diffusivity"], arrays["state"], arrays["innovations"]
        assert fields.shape == states.shape == (count, 3, 4, 4)
        assert fields.dtype == states.dtype == noise.dtype == np.float64
        assert noise.shape == (count, {"train": 3, "validation": 2, "test": 1}[split], 4, 4)
        assert all(np.isfinite(value).all() for value in arrays.values())
        np.testing.assert_array_equal(arrays["ids"], np.arange(count))
        assert arrays["ids"].dtype == arrays["candidate_ids"].dtype == np.int64
        assert np.all(states[:, :, (0, -1), :] == 0)
        assert np.all(states[:, :, :, (0, -1)] == 0)
        time = settings[f"{split}_time"]
        beta, rho = np.sqrt(-np.expm1(-2*time)), np.exp(-time)
        base = arrays["base_log_diffusivity"] if split == "train" else fields[:, 0]
        if split == "train":
            np.testing.assert_array_equal(fields, rho*base[:, None] + beta*noise)
            assert "base_state" not in arrays
            assert not np.array_equal(fields[:, 0], base)
            assert not np.array_equal(noise[:, 2], noise[:, 0])
            assert not np.array_equal(noise[:, 2], noise[:, 1])
        elif split == "test":
            np.testing.assert_allclose(fields[:, 1], fields[:, 0] - 0.5*beta*noise[:, 0], atol=1e-14)
            np.testing.assert_allclose(fields[:, 2], fields[:, 0] + 0.5*beta*noise[:, 0], atol=1e-14)
            np.testing.assert_allclose((fields[:, 1] + fields[:, 2])/2, fields[:, 0], atol=1e-14)
            np.testing.assert_allclose((fields[:, 2] - fields[:, 1])/beta, noise[:, 0], atol=1e-13)
        else:
            np.testing.assert_allclose(fields[:, 1:], rho*fields[:, :1] + beta*noise, atol=1e-14)
            assert not np.array_equal(noise[:, 0], noise[:, 1])
            assert not np.array_equal(noise[:, 0], -noise[:, 1])
        # Verify full FE prior draws from split-specific streams and accepted
        # candidate IDs, rather than accidentally sampling iid nodal values.
        for index, candidate in enumerate(arrays["candidate_ids"]):
            np.testing.assert_array_equal(
                base[index], prior.sample(config["seed"], triple_dataset.triple_streams(config)[split][0], int(candidate)),
            )
            for branch in range(noise.shape[1]):
                np.testing.assert_array_equal(
                    noise[index, branch], prior.sample(config["seed"], triple_dataset.triple_streams(config)[split][branch+1], int(candidate)),
                )
        for path in (root / split).glob("*.json"):
            commit = read_json(path)
            assert commit["time"] == time
            assert commit["rho_applied"] == (split != "test")
            for triple in commit["quality"]:
                assert len(triple) == 3
                for quality in triple:
                    assert quality["converged"] is True
                    assert 0 <= quality["absolute_residual"] <= tolerance
        all_centers.extend(field.tobytes() for field in fields[:, 0])
    assert len(set(all_centers)) == len(all_centers)


def test_tiny_real_fem_dataset_has_requested_ou_and_centered_triples(tmp_path, tiny_config):
    root = tmp_path / "dataset"
    report = triple_dataset.run_triples(tiny_config, root, workers=1)
    assert report["status"] == "complete"
    assert report["accepted_triples"] == {"train": 2, "validation": 1, "test": 1}
    assert report["new_shards"] == report["committed_shards"] == 4
    assert report["committed_forward_labels"] == 12
    assert report["attempt_costs"]["forward_attempts"] == 12
    assert report["attempt_costs"]["solver_counters"]["forward_solves"] == 12
    assert report["attempt_costs"]["rejected_candidate_attempts"] == 0
    assert_triple_science(root, tiny_config)


def test_resume_matches_uninterrupted_arrays_and_never_resolves_committed_shards(tmp_path, tiny_config, monkeypatch):
    resumed_root, full_root = tmp_path / "resumed", tmp_path / "full"
    partial = triple_dataset.run_triples(tiny_config, resumed_root, workers=1, max_new_shards=1)
    assert partial["status"] == "partial"
    assert partial["accepted_triples"] == {"train": 1, "validation": 0, "test": 0}
    assert partial["attempt_costs"]["forward_attempts"] == 3
    committed = list((resumed_root / "train").iterdir())
    before = {path: (file_sha256(path), path.stat().st_mtime_ns) for path in committed}
    resumed = triple_dataset.run_triples(tiny_config, resumed_root, workers=1)
    full = triple_dataset.run_triples(tiny_config, full_root, workers=1)
    assert resumed["status"] == full["status"] == "complete"
    assert resumed["new_shards"] == 3
    assert resumed["attempt_costs"] == full["attempt_costs"]
    for path, snapshot in before.items():
        assert (file_sha256(path), path.stat().st_mtime_ns) == snapshot
    for split in ("train", "validation", "test"):
        first, second = split_arrays(resumed_root, split), split_arrays(full_root, split)
        assert first.keys() == second.keys()
        for name in first:
            assert first[name].dtype == second[name].dtype
            assert first[name].shape == second[name].shape
            assert first[name].tobytes() == second[name].tobytes()

    def forbidden_solve(*_args, **_kwargs):
        raise AssertionError("Completed shards must not call the PDE solver again")

    monkeypatch.setattr(triple_dataset, "_triple_solve_and_check", forbidden_solve)
    repeated = triple_dataset.run_triples(tiny_config, resumed_root, workers=1)
    assert repeated["new_shards"] == 0
    assert repeated["attempt_costs"] == resumed["attempt_costs"]
    assert repeated["accepted_triples"] == resumed["accepted_triples"]


@pytest.mark.parametrize("damage", ["archive", "ledger", "commit", "config"])
def test_corrupt_or_incompatible_resume_rejected_before_solving(tmp_path, tiny_config, monkeypatch, damage):
    root = tmp_path / "dataset"
    triple_dataset.run_triples(tiny_config, root, workers=1, max_new_shards=1)
    stem = root / "train/00000000-00000001"
    if damage == "archive":
        stem.with_suffix(".npz").write_bytes(b"corrupt committed archive")
    elif damage == "ledger":
        with stem.with_suffix(".attempts.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("extra bytes\n")
    elif damage == "commit":
        commit = read_json(stem.with_suffix(".json"))
        commit["sha256"] = "bad"
        stem.with_suffix(".json").write_text(json.dumps(commit), encoding="utf-8")
    else:
        tiny_config = deepcopy(tiny_config)
        tiny_config["seed"] += 1

    def forbidden_solve(*_args, **_kwargs):
        raise AssertionError("A corrupt resume must fail before any PDE call")

    monkeypatch.setattr(triple_dataset, "_triple_solve_and_check", forbidden_solve)
    with pytest.raises(ValueError):
        triple_dataset.run_triples(tiny_config, root, workers=1)


def test_one_bad_endpoint_rejects_the_whole_triple_and_uses_fixed_replacement(tmp_path, tiny_config, monkeypatch):
    original = triple_dataset._triple_solve_and_check
    seen = []

    def fail_second_point(solver, field, load_norm):
        seen.append(field.copy())
        result = original(solver, field, load_norm)
        if len(seen) == 2:
            raise RuntimeError("Injected failed quality check on first neighbor")
        return result

    monkeypatch.setattr(triple_dataset, "_triple_solve_and_check", fail_second_point)
    root = tmp_path / "dataset"
    report = triple_dataset.run_triples(tiny_config, root, workers=1)
    assert report["status"] == "complete"
    assert report["committed_forward_labels"] == 12
    assert report["attempt_costs"]["forward_attempts"] == 14
    assert report["attempt_costs"]["solver_counters"]["forward_solves"] == 14
    assert report["attempt_costs"]["rejected_candidate_attempts"] == 1
    train = split_arrays(root, "train")
    np.testing.assert_array_equal(train["candidate_ids"], [2, 1])
    assert not np.array_equal(train["log_diffusivity"][0, 0], seen[0])
    rejected = [event for event in events(root, "train") if event["event"] == "candidate_rejected"]
    assert len(rejected) == 1
    assert (rejected[0]["id"], rejected[0]["retry"], rejected[0]["candidate_id"], rejected[0]["failed_point"]) == (0, 0, 0, 1)
    assert "Injected failed quality check" in rejected[0]["error"]
    assert_triple_science(root, tiny_config)


def test_non_numerical_error_aborts_without_replacing_candidate_and_can_resume(tmp_path, tiny_config, monkeypatch):
    root = tmp_path / "dataset"
    original = triple_dataset._triple_solve_and_check

    def fail_io(*_args, **_kwargs):
        raise OSError("Injected filesystem/environment failure")

    monkeypatch.setattr(triple_dataset, "_triple_solve_and_check", fail_io)
    with pytest.raises(OSError, match="filesystem/environment"):
        triple_dataset.run_triples(tiny_config, root, workers=1)
    manifest = read_json(root / "triples_manifest.json")
    assert manifest["status"] == "aborted"
    assert manifest["committed_shards"] == 0
    assert manifest["attempt_costs"]["rejected_candidate_attempts"] == 0
    assert not list(root.rglob("*.npz"))
    monkeypatch.setattr(triple_dataset, "_triple_solve_and_check", original)
    resumed = triple_dataset.run_triples(tiny_config, root, workers=1)
    assert resumed["status"] == "complete"
    assert resumed["attempt_costs"]["forward_attempts"] == 13
    np.testing.assert_array_equal(split_arrays(root, "train")["candidate_ids"], [0, 1])


def test_exhausted_fixed_candidate_budget_stops_and_preserves_rejections(tmp_path, tiny_config, monkeypatch):
    tiny_config["data"]["triple_dataset"]["max_attempts_per_slot"] = 2
    root = tmp_path / "dataset"

    def always_fail(*_args, **_kwargs):
        raise RuntimeError("Injected numerical quality failure")

    monkeypatch.setattr(triple_dataset, "_triple_solve_and_check", always_fail)
    with pytest.raises(RuntimeError, match="exhausted 2 fixed candidates"):
        triple_dataset.run_triples(tiny_config, root, workers=1)
    manifest = read_json(root / "triples_manifest.json")
    assert manifest["status"] == "aborted"
    assert manifest["committed_forward_labels"] == 0
    assert manifest["attempt_costs"]["rejected_candidate_attempts"] == 2
    assert [event["candidate_id"] for event in events(root, "train")
            if event["event"] == "candidate_rejected"] == [0, 2]
    before = manifest["attempt_costs"]["forward_attempts"]
    with pytest.raises(RuntimeError, match="exhausted 2 fixed candidates"):
        triple_dataset.run_triples(tiny_config, root, workers=1)
    assert read_json(root / "triples_manifest.json")["attempt_costs"]["forward_attempts"] == before


def test_generation_public_api_lives_in_the_single_generation_module():
    assert triple_dataset.run_triples.__module__ == "script.NRD.generate_data"
    assert triple_dataset.plan_triples.__module__ == "script.NRD.generate_data"
    assert not (PROJECT_ROOT / "script/NRD/triple_dataset.py").exists()


def test_training_never_solves_base_and_heldout_preserves_legacy_samples(tmp_path, tiny_config, monkeypatch):
    prior = GaussianFEMPrior(make_solver(tiny_config), tiny_config)
    original = triple_dataset._triple_solve_and_check
    seen = []
    def record(solver, field, load_norm):
        seen.append(field.copy())
        return original(solver, field, load_norm)
    monkeypatch.setattr(triple_dataset, "_triple_solve_and_check", record)
    triple_dataset.run_triples(tiny_config, tmp_path / "new", workers=1)
    train = split_arrays(tmp_path / "new", "train")
    assert len(seen) == 12  # six training labels, three validation, three test
    for field in seen[:6]:
        assert not any(np.array_equal(field, base) for base in train["base_log_diffusivity"])
    legacy = deepcopy(tiny_config)
    legacy["data"]["triple_dataset"].pop("training_construction")
    legacy["data"].update(neighbors_per_center=2, ou_time=.00125)
    legacy["data"]["triple_dataset"]["train_time"] = .00125
    for split in ("validation", "test"):
        old_fields, old_noise = triple_dataset._triple_sample_candidate(prior, legacy, split, 0)
        new_fields, new_noise = triple_dataset._triple_sample_candidate(prior, tiny_config, split, 0)
        np.testing.assert_array_equal(old_fields, new_fields)
        np.testing.assert_array_equal(old_noise, new_noise)


def test_legacy_completed_cohort_is_readable_but_new_configuration_cannot_resume_it(tmp_path, tiny_config, monkeypatch):
    from script.NRD.data_utility import verify_triples
    legacy = deepcopy(tiny_config)
    legacy["data"]["triple_dataset"].pop("training_construction")
    legacy["data"].update(neighbors_per_center=2, ou_time=.00125)
    legacy["data"]["triple_dataset"]["train_time"] = .00125
    root = tmp_path / "legacy"
    triple_dataset.run_triples(legacy, root, workers=1)
    assert read_json(root / "triples_protocol.json")["protocol"]["schema_version"] == 1
    before = {p: file_sha256(p) for p in root.rglob("*") if p.is_file()}
    monkeypatch.setattr(triple_dataset, "_triple_solve_and_check", lambda *a: pytest.fail("Unexpected PDE solve"))
    with pytest.raises(ValueError, match="scientific protocol"):
        triple_dataset.run_triples(tiny_config, root)
    assert triple_dataset.authenticate_completed_triples(root)["status"] == "complete"
    assert verify_triples(root, tmp_path / "legacy_audit.json", progress=False)["status"] == "passed"
    assert before == {p: file_sha256(p) for p in root.rglob("*") if p.is_file()}


def test_neighbor_only_configuration_keeps_inverse_only_legacy_api(tmp_path, tiny_config):
    assert triple_dataset.generation_plan(tiny_config, stages=("inverse",))["total_forward_solves"] == 1
    result = triple_dataset.run_generation(tiny_config, tmp_path / "inverse", stages=("inverse",))
    assert result["new_forward_solves"] == 1
    for stages in (("train",), ("centers",), ("validation",), ("test",)):
        with pytest.raises(ValueError, match="requires --triples"):
            triple_dataset.generation_plan(tiny_config, stages=stages)


def test_inverse_only_can_follow_complete_same_config_triples_without_changing_labels(tmp_path, tiny_config):
    # Force identical legacy/triple shard paths so accidental cross-protocol
    # inventory cannot hide behind differing shard sizes in the fixture.
    tiny_config = deepcopy(tiny_config)
    tiny_config["data"].update(center_pool_size=2, centers_with_neighbors=2,
                               validation_triples=1, test_centers=1, shard_size=1,
                               training_forward_labels=6)
    root = tmp_path / "cohort"
    triple_dataset.run_triples(tiny_config, root, workers=1)
    before = {p: (file_sha256(p), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    result = triple_dataset.run_generation(tiny_config, root, stages=("inverse",))
    assert result["new_forward_solves"] == 1
    assert result["status"] == "complete"
    assert result["samples_expected"] == {"centers": 0, "train": 0, "validation": 0, "test": 0, "inverse": 1}
    assert (root / "inverse.npz").is_file()
    assert before == {p: (file_sha256(p), p.stat().st_mtime_ns) for p in before}
    protocol = read_json(root / "protocol.json")["protocol"]
    assert protocol["inverse_triple_source"]["protocol_hash"] == read_json(root / "triples_protocol.json")["protocol_hash"]
    resumed = triple_dataset.run_generation(tiny_config, root, stages=("inverse",))
    assert resumed["new_forward_solves"] == 0
    assert triple_dataset.authenticate_completed_triples(root)["status"] == "complete"


@pytest.mark.parametrize("damage", ["foreign", "mismatched_config", "partial", "unowned_inverse"])
def test_inverse_cohort_permission_does_not_allow_foreign_or_unowned_outputs(tmp_path, tiny_config, damage):
    root = tmp_path / "cohort"
    if damage == "foreign":
        root.mkdir()
        (root / "foreign.txt").write_text("preserve")
    else:
        triple_dataset.run_triples(tiny_config, root, workers=1,
                                   max_new_shards=1 if damage == "partial" else None)
    config = deepcopy(tiny_config)
    if damage == "mismatched_config":
        config["seed"] += 1
    if damage == "unowned_inverse":
        (root / "inverse.npz").write_bytes(b"unowned inverse result")
    before = {p: file_sha256(p) for p in root.rglob("*") if p.is_file()}
    def forbidden(_config):
        pytest.fail("Foreign cohort was allowed to construct the generation solver")
    with pytest.raises(ValueError):
        triple_dataset.run_generation(config, root, stages=("inverse",), solver_factory=forbidden)
    assert not (root / "protocol.json").exists()
    assert before == {p: file_sha256(p) for p in root.rglob("*") if p.is_file()}


def test_three_neighbor_subsets_select_first_neighbor_never_base(tmp_path, tiny_config):
    from script.NRD.data_utility import build_subsets, load_subset_arrays, read_json
    config = deepcopy(tiny_config)
    config["data"]["triple_dataset"].update(train_triples=6, shard_size=2)
    root = tmp_path / "new"
    triple_dataset.run_triples(config, root, workers=1)
    result = build_subsets(root, scales=[1, 2], base_diol_triples=1, validation_triples=1, test_triples=1)
    arrays = split_arrays(root, "train")
    for scale in (1, 2):
        dfield, dstate = load_subset_arrays(root / "subsets", scale, "diol", "train")
        ofield, ostate = load_subset_arrays(root / "subsets", scale, "output", "train")
        np.testing.assert_array_equal(dfield, arrays["log_diffusivity"][:scale].astype(np.float32))
        np.testing.assert_array_equal(ofield, arrays["log_diffusivity"][:3*scale, 0].astype(np.float32))
        np.testing.assert_array_equal(ostate[:scale], dstate[:, 0])
        assert not np.array_equal(ofield, arrays["base_log_diffusivity"][:3*scale].astype(np.float32))
    assert result["specification"]["point_order"]["train"] == ["neighbor_1", "neighbor_2", "neighbor_3"]
    assert read_json(root / "subsets/x1/output/config.json")["training_selection"].startswith("first neighbor")


def test_complete_historical_dataset_reused_read_only_after_source_move(tmp_path, tiny_config, monkeypatch):
    original_protocol = triple_dataset._triple_protocol

    def historical_protocol(config):
        protocol = original_protocol(config)
        hashes = protocol["code_sha256"]
        hashes["triple_dataset.py"] = hashes.pop("generate_data.py")
        protocol["versions"]["python"] = "historical-producer"
        return protocol

    monkeypatch.setattr(triple_dataset, "_triple_protocol", historical_protocol)
    triple_dataset.run_triples(tiny_config, tmp_path, workers=1)
    monkeypatch.setattr(triple_dataset, "_triple_protocol", original_protocol)
    before = {path: (file_sha256(path), path.stat().st_mtime_ns)
              for path in tmp_path.rglob("*") if path.is_file()}

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Historical complete reuse cannot solve PDEs")

    monkeypatch.setattr(triple_dataset, "_triple_solve_and_check", forbidden)
    result = triple_dataset.run_triples(tiny_config, tmp_path, workers=1)
    assert result["status"] == "complete"
    assert result["new_shards"] == result["new_forward_solves"] == 0
    assert before == {path: (file_sha256(path), path.stat().st_mtime_ns)
                      for path in tmp_path.rglob("*") if path.is_file()}
    from script.NRD.data_utility import verify_triples
    audit = verify_triples(tmp_path, tmp_path.parent / "audit.json", progress=False)
    assert audit["status"] == "passed"


def test_partial_historical_dataset_still_rejects_source_mismatch(tmp_path, tiny_config, monkeypatch):
    triple_dataset.run_triples(tiny_config, tmp_path, workers=1, max_new_shards=1)
    original = triple_dataset._triple_protocol

    def changed_protocol(config):
        protocol = original(config)
        protocol["code_sha256"]["generate_data.py"] = "0" * 64
        return protocol

    monkeypatch.setattr(triple_dataset, "_triple_protocol", changed_protocol)
    with pytest.raises(ValueError, match="protocol mismatch"):
        triple_dataset.run_triples(tiny_config, tmp_path, workers=1)


@pytest.mark.parametrize("damage", ["missing_shard", "duplicate_shard", "costs", "scientific_config", "archive"])
def test_complete_reuse_rejects_incomplete_or_modified_sources(tmp_path, tiny_config, damage):
    triple_dataset.run_triples(tiny_config, tmp_path, workers=1)
    manifest_path = tmp_path / "triples_manifest.json"
    manifest = read_json(manifest_path)
    if damage == "missing_shard":
        manifest["shards"].pop()
    elif damage == "duplicate_shard":
        manifest["shards"][-1] = manifest["shards"][0]
    elif damage == "costs":
        manifest["attempt_costs"]["forward_attempts"] += 1
    elif damage == "scientific_config":
        tiny_config = deepcopy(tiny_config)
        tiny_config["seed"] += 1
    elif damage == "archive":
        (tmp_path / manifest["shards"][0]["file"]).write_bytes(b"corrupt")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        triple_dataset.run_triples(tiny_config, tmp_path, workers=1)


def test_spawn_workers_use_consolidated_engine_and_preserve_samples(tmp_path, tiny_config):
    serial_root, parallel_root = tmp_path / "serial", tmp_path / "parallel"
    serial = triple_dataset.run_triples(tiny_config, serial_root, workers=1)
    parallel = triple_dataset.run_triples(tiny_config, parallel_root, workers=2)
    assert serial["status"] == parallel["status"] == "complete"
    assert serial["attempt_costs"] == parallel["attempt_costs"]
    for split in ("train", "validation", "test"):
        left, right = split_arrays(serial_root, split), split_arrays(parallel_root, split)
        for name in left:
            np.testing.assert_array_equal(left[name], right[name])
