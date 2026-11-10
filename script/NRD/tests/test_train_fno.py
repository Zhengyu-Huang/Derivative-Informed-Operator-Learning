"""Tiny cache, normalization and exact CPU epoch-resume checks for NRD FNO."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.NRD import train_fno, train_utility, data_utility
from script.NRD.data_utility import (
    atomic_write_json, build_subsets, canonical_hash, file_sha256, load_config,
    normalize_scale, normalize_scales, scale_label, scaled_triple_count,
)
from script.NRD.generate_data import run_triples


@pytest.fixture
def tiny_config():
    config = json.loads(train_fno.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config.update(scales=[1], seeds=[20260920], epochs=3, base_diol_triples=2,
                  batch_triples=1, batch_points=3, validation_triples=2, test_triples=2, cpu_threads=1)
    config["model"] = dict(width=2, modes_x=2, modes_y=2, layers=1,
                           padding=1, projection_width=4, include_grid=True)
    return config


@pytest.fixture
def cache_bundle(tmp_path):
    """Synthetic nodal pairs test training mechanics, not the forward solver."""
    cache = tmp_path / "cache"
    cache.mkdir()
    rng = np.random.default_rng(41)
    nodes = np.linspace(0, 1, 5, dtype=np.float32)
    shape = (nodes*(1-nodes))[:, None] * (nodes*(1-nodes))[None, :]
    for split, dimensions in (("centers", (9, 5, 5)), ("diol", (3, 3, 5, 5)),
                              ("validation", (2, 3, 5, 5)), ("test", (2, 3, 5, 5))):
        fields = rng.normal(scale=.2, size=dimensions).astype(np.float32)
        states = ((1 + .3*fields)*shape).astype(np.float32)
        if split == "centers":
            fields[6:] += 1000
            states[6:] *= 1000
        elif split == "diol":
            fields[2:] += 2000
            states[2:] *= 2000
        np.save(cache / f"{split}_fields.npy", fields)
        np.save(cache / f"{split}_states.npy", states)
    fingerprint = {"protocol_hash": "synthetic-training-test-only", "manifest_sha256": "fixture"}
    physical = {"data": {"neighbors_per_center":3,"ou_time":.0025,"triple_dataset": {
        key:value for key,value in train_utility.M3_DATASET_CONTRACT.items()
        if key != "output_training_selection"}}}
    return cache, fingerprint, physical


def subset_reader_for_cache(config, cache):
    """Adapt existing synthetic fixtures; production never reads legacy caches."""
    def read_subset(_root, scale, arm, split):
        if split == "train":
            count = scaled_triple_count(config["base_diol_triples"], scale) * (3 if arm == "output" else 1)
            return data_utility.load_arrays(cache, "centers" if arm == "output" else "diol", count)
        return data_utility.load_arrays(cache, split, config[f"{split}_triples"])
    return read_subset


def call_job(config, bundle, output, arm, *, scale=1, **kwargs):
    cache, fingerprint, physical = bundle
    with patch.object(train_utility, "load_subset_arrays", subset_reader_for_cache(config, cache)):
        return train_utility.run_job(config, cache, fingerprint, physical, output,
                                 scale=scale, arm=arm, seed=config["seeds"][0], device="cpu", **kwargs)


def job_dir(output, arm, scale=1):
    return output / f"x{scale_label(scale)}/{arm}/seed20260920"


def load_torch(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def assert_nested_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for first, second in zip(actual, expected):
            assert_nested_equal(first, second)
    else:
        assert actual == expected


@pytest.fixture
def real_dataset(tmp_path):
    config = load_config(PROJECT_ROOT / "script/NRD/configs/nrd_triples.json")
    config["pde"]["cells_per_axis"] = 4
    config["inverse"]["parameter_dimension"] = 25
    config["data"]["triple_dataset"].update(
        train_triples=6, validation_triples=2, test_triples=2, shard_size=2,
    )
    root = tmp_path / "real_pde"
    run_triples(config, root, workers=1)
    return root


def test_real_fem_cache_contains_exact_selected_labels_and_authenticates_source(real_dataset, tmp_path):
    root = real_dataset
    cache, fingerprint, physical = data_utility.prepare_cache(root, tmp_path / "training_cache")
    assert fingerprint["manifest_sha256"] == file_sha256(root / "triples_manifest.json")
    assert physical["pde"]["cells_per_axis"] == 4
    with np.load(root / "train/00000000-00000002.npz") as original:
        diol_fields, diol_states = data_utility.load_arrays(cache, "diol")
        center_fields, center_states = data_utility.load_arrays(cache, "centers", 2)
        np.testing.assert_array_equal(diol_fields, original["log_diffusivity"].astype(np.float32))
        np.testing.assert_array_equal(diol_states, original["state"].astype(np.float32))
        np.testing.assert_array_equal(center_fields, diol_fields[:, 0])
        np.testing.assert_array_equal(center_states, diol_states[:, 0])
    assert diol_fields.flags.c_contiguous and diol_fields.flags.writeable
    for split in ("validation", "test"):
        fields, states = data_utility.load_arrays(cache, split)
        assert fields.shape == states.shape == (2, 3, 5, 5)
        assert np.all(states[:, :, [0, -1], :] == 0)
    commit = root / "train/00000000-00000002.json"
    commit.write_text(commit.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        data_utility.prepare_cache(root, tmp_path / "new_cache_after_source_corruption")


def test_completed_cache_corruption_is_rejected(real_dataset, tmp_path):
    cache, _, _ = data_utility.prepare_cache(real_dataset, tmp_path / "training_cache")
    (cache / "centers_states.npy").write_bytes(b"broken cached array")
    with pytest.raises(ValueError, match="Corrupt training cache"):
        data_utility.prepare_cache(real_dataset, cache)


@pytest.mark.parametrize("arm,split", [("diol", "diol"), ("output", "centers")])
def test_quarter_real_fem_prefix_and_own_normalization(real_dataset, tmp_path, tiny_config, arm, split):
    cache, fingerprint, physical = data_utility.prepare_cache(real_dataset, tmp_path / "training_cache")
    tiny_config.update(scales=[.25, .5], base_diol_triples=4)
    output = tmp_path / "training"
    bundle = cache, fingerprint, physical
    for scale in (.25, .5):
        call_job(tiny_config, bundle, output, arm, scale=scale, max_new_epochs=0)
    quarter_count = 1 if arm == "diol" else 3
    quarter = data_utility.load_arrays(cache, split, quarter_count)
    half = data_utility.load_arrays(cache, split, 2*quarter_count)
    for actual, larger in zip(quarter, half):
        np.testing.assert_array_equal(actual, larger[:quarter_count])
    protocol = json.loads((job_dir(output, arm, .25) / "protocol.json").read_text())["protocol"]
    assert protocol["training_samples"] == quarter_count
    assert protocol["training_forward_labels"] == 3
    expected = data_utility.normalization_statistics(*quarter)
    assert protocol["normalization"] == {key: float(np.float32(value)) for key, value in expected.items()}


@pytest.mark.parametrize("arm,split,count,scale", [
    ("diol", "diol", 2, 1), ("output", "centers", 6, 1),
    ("diol", "diol", 1, .5), ("output", "centers", 3, .5),
    ("diol", "diol", 1, .25), ("output", "centers", 3, .25),
])
def test_normalization_uses_only_arm_training_prefix_and_never_heldout(
    tmp_path, tiny_config, cache_bundle, arm, split, count, scale,
):
    tiny_config["scales"] = [scale]
    if scale == .25:
        tiny_config["base_diol_triples"] = 4
    first_output = tmp_path / "first"
    call_job(tiny_config, cache_bundle, first_output, arm, scale=scale, max_new_epochs=0)
    first = json.loads((job_dir(first_output, arm, scale) / "protocol.json").read_text())["protocol"]["normalization"]
    cache = cache_bundle[0]
    for field_name, prefix in (("fields", "input"), ("states", "output")):
        selected = np.load(cache / f"{split}_{field_name}.npy")[:count].astype(np.float64)
        assert first[f"{prefix}_mean"] == float(np.float32(selected.mean()))
        assert first[f"{prefix}_scale"] == pytest.approx(float(np.float32(max(selected.std(), 1e-6))), rel=2e-7)
    for heldout in ("validation", "test"):
        for field_name in ("fields", "states"):
            path = cache / f"{heldout}_{field_name}.npy"
            np.save(path, np.load(path)*1e6 + 1e6)
    second_output = tmp_path / "changed_heldout"
    call_job(tiny_config, cache_bundle, second_output, arm, scale=scale, max_new_epochs=0)
    second = json.loads((job_dir(second_output, arm, scale) / "protocol.json").read_text())["protocol"]["normalization"]
    assert first == second


@pytest.mark.parametrize("arm", ["diol", "output"])
@pytest.mark.parametrize("scale", [.25, .5, 1])
def test_full_training_equals_epoch_capped_resume_and_completed_rerun_does_no_step(
    tmp_path, tiny_config, cache_bundle, arm, scale, monkeypatch,
):
    tiny_config["scales"] = [scale]
    if scale == .25:
        tiny_config["base_diol_triples"] = 4
    full_root, resume_root = tmp_path / "full", tmp_path / "resume"
    full = call_job(tiny_config, cache_bundle, full_root, arm, scale=scale)
    partial = call_job(tiny_config, cache_bundle, resume_root, arm, scale=scale, max_new_epochs=1)
    assert partial["status"] == "training" and partial["completed_epochs"] == 1
    resumed = call_job(tiny_config, cache_bundle, resume_root, arm, scale=scale)
    assert full["status"] == resumed["status"] == "complete"
    assert full["completed_epochs"] == resumed["completed_epochs"] == 3
    assert full["best_epoch"] == resumed["best_epoch"]
    assert full["test"] == resumed["test"]
    first = load_torch(job_dir(full_root, arm, scale) / "last.pt")
    second = load_torch(job_dir(resume_root, arm, scale) / "last.pt")
    for key in ("model_state", "optimizer_state", "scheduler_state", "rng_state", "best"):
        assert_nested_equal(first[key], second[key])
    for first_epoch, second_epoch in zip(first["history"], second["history"]):
        assert {key: value for key, value in first_epoch.items() if key != "epoch_wall_seconds"} == {
            key: value for key, value in second_epoch.items() if key != "epoch_wall_seconds"}
    triples = scaled_triple_count(tiny_config["base_diol_triples"], scale)
    assert first["scheduler_state"]["total_steps"] == 3 * triples
    best_epoch = min(first["history"], key=lambda record: record["validation_total"])["epoch"]
    assert best_epoch == full["best_epoch"]
    assert first["protocol"]["training_forward_labels"] == 3 * triples
    assert first["protocol"]["steps_per_epoch"] == triples

    def no_optimizer_step(*_args, **_kwargs):
        raise AssertionError("An already complete model must not take optimizer steps")

    monkeypatch.setattr(torch.optim.Adam, "step", no_optimizer_step)
    repeated = call_job(tiny_config, cache_bundle, resume_root, arm, scale=scale)
    assert repeated == resumed


@pytest.mark.parametrize("damage", ["history", "epoch", "checkpoint_protocol", "config", "disk_protocol"])
def test_incompatible_or_corrupt_resume_is_rejected(tmp_path, tiny_config, cache_bundle, damage, monkeypatch):
    output = tmp_path / "run"
    call_job(tiny_config, cache_bundle, output, "output", max_new_epochs=1)
    root = job_dir(output, "output")
    if damage == "config":
        tiny_config = deepcopy(tiny_config)
        tiny_config["epochs"] += 1
    elif damage == "disk_protocol":
        protocol = json.loads((root / "protocol.json").read_text())
        protocol["protocol_hash"] = "invalid"
        atomic_write_json(root / "protocol.json", protocol)
    else:
        saved = load_torch(root / "last.pt")
        if damage == "history":
            saved["history"] = []
        elif damage == "epoch":
            saved["completed_epoch"] = 99
        else:
            saved["protocol_hash"] = "invalid"
        torch.save(saved, root / "last.pt")

    def no_optimizer_step(*_args, **_kwargs):
        raise AssertionError("Corrupt resume must be rejected before optimizer.step")

    monkeypatch.setattr(torch.optim.Adam, "step", no_optimizer_step)
    with pytest.raises(ValueError, match="protocol|epoch/history"):
        call_job(tiny_config, cache_bundle, output, "output")


@pytest.mark.parametrize("arm", ["diol", "output"])
def test_completed_last_checkpoint_recovers_missing_metrics_without_training(
    tmp_path, tiny_config, cache_bundle, arm, monkeypatch,
):
    output = tmp_path / "run"
    expected = call_job(tiny_config, cache_bundle, output, arm)
    root = job_dir(output, arm)
    saved_last = load_torch(root / "last.pt")
    (root / "metrics.json").unlink()

    def no_optimizer_step(*_args, **_kwargs):
        raise AssertionError("All epochs are already committed; only final metrics need recovery")

    monkeypatch.setattr(torch.optim.Adam, "step", no_optimizer_step)
    recovered = call_job(tiny_config, cache_bundle, output, arm)
    assert recovered["status"] == "complete"
    assert recovered["completed_epochs"] == tiny_config["epochs"]
    assert recovered["best_epoch"] == expected["best_epoch"]
    assert recovered["test"] == expected["test"]
    assert recovered["best_checkpoint_sha256"] == file_sha256(root / "best.pt")
    assert_nested_equal(load_torch(root / "last.pt"), saved_last)


@pytest.mark.parametrize("scale,name,count", [
    (.5, "training_nrd_x0_5.json", 512), (.25, "training_nrd_x0_25.json", 256),
])
def test_fractional_config_differs_only_in_selected_scale(scale, name, count):
    original = json.loads(train_fno.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    fractional = json.loads(train_fno.DEFAULT_CONFIG.with_name(name).read_text(encoding="utf-8"))
    expected = deepcopy(original)
    expected["scales"] = [scale]
    assert fractional == expected
    validated = train_utility.validate_training_config(fractional)
    assert scaled_triple_count(validated["base_diol_triples"], scale) == count
    assert validated["epochs"] == 500
    assert validated["validation_triples"] == 512 and validated["test_triples"] == 64
    assert len(validated["seeds"]) == 5


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), -float("inf"),
                                  0, -1, .125, 1.5, 16, "0.5", None, 10**400])
def test_invalid_scale_rejected(value):
    with pytest.raises(ValueError, match="Scale"):
        normalize_scale(value)


def test_scale_canonicalization_and_exact_integer_counts(tiny_config):
    assert normalize_scale(1.) == 1 and type(normalize_scale(1.)) is int
    assert normalize_scale(.5) == .5
    assert normalize_scale(.25) == .25
    assert scale_label(1.) == "1" and scale_label(.5) == "0.5" and scale_label(.25) == "0.25"
    assert normalize_scales([.25, .5, 1., 2.]) == (.25, .5, 1, 2)
    assert scaled_triple_count(1024, .5) == 512
    assert type(scaled_triple_count(1024, .5)) is int
    assert scaled_triple_count(1024, .25) == 256
    assert type(scaled_triple_count(1024, .25)) is int
    assert scaled_triple_count(3072, .25) == 768
    for values in ([], [1, 1.], [.5, .5], [True]):
        with pytest.raises(ValueError):
            normalize_scales(values)
    with pytest.raises(ValueError, match="even"):
        scaled_triple_count(3, .5)
    for base in (1, 2, 3, 6):
        with pytest.raises(ValueError, match="divisible by 4"):
            scaled_triple_count(base, .25)
    tiny_config["scales"] = [1.]
    result = train_utility.validate_training_config(tiny_config)
    assert type(result["scales"][0]) is int
    assert type(tiny_config["scales"][0]) is float


@pytest.mark.parametrize("arm,split", [("diol", "diol"), ("output", "centers")])
@pytest.mark.parametrize("scale,larger_scale,triples,steps", [(.25, .5, 256, 16), (.5, 1, 512, 32)])
def test_fractional_uses_nested_prefix_integer_sizes_and_expected_steps(
    tmp_path, tiny_config, cache_bundle, arm, split, monkeypatch, scale, larger_scale, triples, steps,
):
    config = deepcopy(tiny_config)
    config.update(scales=[scale, larger_scale], base_diol_triples=1024, batch_triples=16, batch_points=48)
    original_load = data_utility.load_arrays
    observed = []
    rng = np.random.default_rng(12)
    dimensions = (3072, 5, 5) if arm == "output" else (1024, 3, 5, 5)
    fields = rng.normal(size=dimensions).astype(np.float32)
    nodes = np.linspace(0, 1, 5, dtype=np.float32)
    boundary = (nodes*(1-nodes))[:, None] * (nodes*(1-nodes))[None, :]
    states = ((1 + .1*fields)*boundary).astype(np.float32)

    def load_selected(cache, selected_split, count=None):
        if selected_split == split:
            assert type(count) is int
            observed.append((count, fields[:count].copy(), states[:count].copy()))
            return fields[:count].copy(), states[:count].copy()
        return original_load(cache, selected_split, count)

    monkeypatch.setattr(data_utility, "load_arrays", load_selected)
    root = tmp_path / "training"
    call_job(config, cache_bundle, root, arm, scale=scale, max_new_epochs=0)
    call_job(config, cache_bundle, root, arm, scale=float(larger_scale), max_new_epochs=0)
    half = json.loads((job_dir(root, arm, scale) / "protocol.json").read_text())["protocol"]
    full = json.loads((job_dir(root, arm, larger_scale) / "protocol.json").read_text())["protocol"]
    assert half["training_samples"] == (3*triples if arm == "output" else triples)
    assert half["training_forward_labels"] == 3*triples
    assert half["steps_per_epoch"] == steps and full["steps_per_epoch"] == 2*steps
    assert all(type(half[key]) is int for key in ("training_samples", "training_forward_labels", "steps_per_epoch"))
    assert not (root / "x1.0").exists()
    count = observed[0][0]
    assert observed[1][0] == 2*count
    np.testing.assert_array_equal(observed[0][1], observed[1][1][:count])
    np.testing.assert_array_equal(observed[0][2], observed[1][2][:count])
    assert half["normalization"]["input_mean"] == float(np.float32(fields[:count].astype(np.float64).mean()))


def _older_frozen_source(root):
    """Emulate the source inventory recorded by the completed x0.25 models."""
    envelope = json.loads((root / "protocol.json").read_text())
    frozen = envelope["protocol"]
    frozen["code_sha256"] = {
        "fno2d.py": "68bdbcca5784f158fde5e3279624e6f5364b5e14910ea6c830f8fadea82b0e70",
        "scale_utility.py": "0f445a64ac043a791dc23d3f337a8f49a86cc60bdcb6ff16a4236587039076d7",
        "train_fno.py": "4de5373b80109b95dbd4c07bec657e7176c4c8c18357fb05ec6c4ed4141be4f4",
        "train_utility.py": "f479b685849922246ae48abc858dcf7235d5c3ae7161a495ceded4708c4cada0",
        "training_data.py": "3c3706026e95765e95e4acfe31a2c46c91031d250d5582fae00b7c714cb5189d",
    }
    digest = canonical_hash(frozen)
    best = load_torch(root / "best.pt")
    best.update(protocol=frozen, protocol_hash=digest)
    train_utility.atomic_torch_save(root / "best.pt", best)
    last = load_torch(root / "last.pt")
    last.update(protocol=frozen, protocol_hash=digest, best=best)
    train_utility.atomic_torch_save(root / "last.pt", last)
    metrics = json.loads((root / "metrics.json").read_text())
    metrics.update(protocol_hash=digest, best_checkpoint_sha256=file_sha256(root / "best.pt"))
    atomic_write_json(root / "metrics.json", metrics)
    atomic_write_json(root / "protocol.json", {"protocol": frozen, "protocol_hash": digest})
    return metrics


def test_completed_old_source_reuse_is_read_only_and_preserves_provenance(
    tmp_path, tiny_config, cache_bundle, monkeypatch,
):
    output = tmp_path / "completed"
    call_job(tiny_config, cache_bundle, output, "diol")
    root = job_dir(output, "diol")
    expected = _older_frozen_source(root)
    snapshot = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in root.iterdir()}

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Completed reuse must neither lock/write nor optimize")

    monkeypatch.setattr(train_utility, "_exclusive_lock", forbidden)
    monkeypatch.setattr(train_utility, "atomic_write_json", forbidden)
    monkeypatch.setattr(train_utility, "atomic_torch_save", forbidden)
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    assert call_job(tiny_config, cache_bundle, output, "diol", scale=1.) == expected
    assert {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in root.iterdir()} == snapshot


@pytest.mark.parametrize("change", ["config", "data", "environment", "envelope_hash", "best_bytes", "metrics", "history"])
def test_completed_compatibility_rejects_non_source_changes(
    tmp_path, tiny_config, cache_bundle, monkeypatch, change,
):
    output = tmp_path / "completed"
    call_job(tiny_config, cache_bundle, output, "output")
    root = job_dir(output, "output")
    _older_frozen_source(root)
    if change == "config":
        tiny_config["optimizer"]["weight_decay"] *= 2
    elif change == "data":
        cache, fingerprint, physical = cache_bundle
        cache_bundle = (cache, {**fingerprint, "manifest_sha256": "changed"}, physical)
    elif change == "environment":
        monkeypatch.setattr(train_utility.platform, "python_version", lambda: "different-version")
    elif change == "envelope_hash":
        envelope = json.loads((root / "protocol.json").read_text())
        envelope["protocol_hash"] = "bad"
        atomic_write_json(root / "protocol.json", envelope)
    elif change == "best_bytes":
        (root / "best.pt").write_bytes(b"not the committed checkpoint")
    elif change == "metrics":
        metrics = json.loads((root / "metrics.json").read_text())
        metrics["best_validation_total"] += 1
        atomic_write_json(root / "metrics.json", metrics)
    else:
        history = json.loads((root / "history.json").read_text())
        atomic_write_json(root / "history.json", history[:-1])
    with pytest.raises(ValueError, match="protocol|checksum|metadata|history"):
        call_job(tiny_config, cache_bundle, output, "output")


def test_partial_job_cannot_resume_across_source_hashes(tmp_path, tiny_config, cache_bundle, monkeypatch):
    output = tmp_path / "partial"
    call_job(tiny_config, cache_bundle, output, "diol", max_new_epochs=1)
    original_sha = train_utility.file_sha256

    def different_source(path):
        return "b"*64 if Path(path).name == "train_fno.py" else original_sha(path)

    monkeypatch.setattr(train_utility, "file_sha256", different_source)
    with pytest.raises(ValueError, match="protocol changed"):
        call_job(tiny_config, cache_bundle, output, "diol")


@pytest.mark.parametrize("scale", [.25, .5])
def test_fractional_status_does_not_overwrite_prior_summaries(tmp_path, tiny_config, cache_bundle, monkeypatch, scale):
    tiny_config["scales"] = [scale]
    if scale == .25:
        tiny_config["base_diol_triples"] = 4
    output = tmp_path / "training"
    output.mkdir()
    previous = output / "training_status.json"
    previous.write_text('{"status":"complete","scope":"x2"}', encoding="utf-8")
    before = previous.read_bytes(), previous.stat().st_mtime_ns
    half_summary = output / "training_status_x0.5.json"
    if scale == .25:
        half_summary.write_text('{"status":"complete","scope":"x0.5"}', encoding="utf-8")
        half_before = half_summary.read_bytes(), half_summary.stat().st_mtime_ns
    cache, fingerprint, physical = cache_bundle
    monkeypatch.setattr(train_fno, "authenticate_subsets", lambda *a, **k:
                        ({"fixture": True, "plan_hash": "f" * 64}, physical, fingerprint))
    monkeypatch.setattr(train_utility, "load_subset_arrays", subset_reader_for_cache(tiny_config, cache))
    result = train_fno.run_training(tiny_config, tmp_path / "ignored", output, device="cpu", max_new_epochs=0)
    assert result["status"] == "partial"
    assert (output / f"training_status_x{scale_label(scale)}.json").exists()
    assert (previous.read_bytes(), previous.stat().st_mtime_ns) == before
    if scale == .25:
        assert (half_summary.read_bytes(), half_summary.stat().st_mtime_ns) == half_before


def test_cli_accepts_fractional_scales_and_canonicalizes_integer_float(capsys):
    half = train_fno.DEFAULT_CONFIG.with_name("training_nrd_x0_5.json")
    train_fno.main(["--config", str(half), "--all", "--scale", "0.5", "--dry-run"])
    assert json.loads(capsys.readouterr().out)["selection"]["scales"] == [.5]
    quarter = train_fno.DEFAULT_CONFIG.with_name("training_nrd_x0_25.json")
    train_fno.main(["--config", str(quarter), "--all", "--scale", "0.25", "--dry-run"])
    assert json.loads(capsys.readouterr().out)["selection"]["scales"] == [.25]
    train_fno.main(["--all", "--scale", "1.0", "--dry-run"])
    selection = json.loads(capsys.readouterr().out)["selection"]["scales"]
    assert selection == [1] and type(selection[0]) is int
    for value in ("nan", "inf", "0.125", "2.5"):
        with pytest.raises(SystemExit) as error:
            train_fno.main(["--all", "--scale", value, "--dry-run"])
        assert error.value.code == 2


def test_default_subset_config_preserves_mathematics_and_selects_four_finished_scales():
    original = json.loads(train_fno.DEFAULT_CONFIG.with_name("training_nrd.json").read_text())
    expected = {**original, "scales": [.25, .5, 1, 2]}
    assert json.loads(train_fno.DEFAULT_CONFIG.read_text()) == expected


def test_completed_schedule_change_reuses_identical_job_without_writing(tmp_path, tiny_config, cache_bundle, monkeypatch):
    output = tmp_path / "complete_schedule"
    expected = call_job(tiny_config, cache_bundle, output, "diol")
    root = job_dir(output, "diol")
    before = {path.name: path.read_bytes() for path in root.iterdir()}
    expanded = deepcopy(tiny_config)
    expanded["scales"] = [.5, 1]
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("Completed job cannot retrain"))
    monkeypatch.setattr(train_utility, "atomic_write_json", lambda *a, **k: pytest.fail("Completed job cannot rewrite metadata"))
    assert call_job(expanded, cache_bundle, output, "diol") == expected
    assert {path.name: path.read_bytes() for path in root.iterdir()} == before
    expanded["scales"] = [.5]
    with pytest.raises(ValueError, match="not part"):
        call_job(expanded, cache_bundle, output, "diol", scale=1)


def test_completed_schedule_must_contain_saved_actual_scale(tmp_path, tiny_config, cache_bundle):
    output = tmp_path / "invalid_saved_schedule"
    call_job(tiny_config, cache_bundle, output, "diol")
    root = job_dir(output, "diol")
    envelope = json.loads((root / "protocol.json").read_text())
    expected = deepcopy(envelope["protocol"])
    envelope["protocol"]["training_config"]["scales"] = [.5]
    envelope["protocol_hash"] = canonical_hash(envelope["protocol"])
    atomic_write_json(root / "protocol.json", envelope)
    with pytest.raises(ValueError, match="actual scale"):
        train_utility._read_completed_job(root, expected)


def test_materialized_subsets_train_both_arms_and_resume_without_cache(real_dataset, tmp_path, tiny_config, monkeypatch):
    from script.NRD import data_utility
    subsets = tmp_path / "explicit_subsets"
    build_subsets(real_dataset, subsets, scales=(1,), base_diol_triples=2, validation_triples=2, test_triples=2)
    monkeypatch.setattr(data_utility, "prepare_cache", lambda *a, **k: pytest.fail("Training cannot create or read a cache"))
    output = tmp_path / "trained"
    first = train_fno.run_training(tiny_config, real_dataset, output, device="cpu", subsets_dir=subsets, max_new_epochs=1)
    assert first["status"] == "partial"
    final = train_fno.run_training(tiny_config, real_dataset, output, device="cpu", subsets_dir=subsets)
    assert final["status"] == "complete" and len(final["jobs"]) == 2
    assert final["subsets"]["directory"] == str(subsets.resolve())
    saved_plan = json.loads((subsets / "subset_plan.json").read_text())
    assert final["subsets"]["plan_hash"] == saved_plan["plan_hash"]
    assert final["subsets"]["plan_hash"] != canonical_hash(saved_plan)
    assert not (real_dataset / "training_cache").exists()
    for arm in ("diol", "output"):
        protocol = json.loads((job_dir(output, arm) / "protocol.json").read_text())["protocol"]
        fields, states = data_utility.load_subset_arrays(subsets, 1, arm, "train")
        expected = data_utility.normalization_statistics(fields, states)
        assert protocol["normalization"] == {key: float(np.float32(value)) for key, value in expected.items()}
        assert protocol["training_forward_labels"] == 6 and protocol["steps_per_epoch"] == 2
        assert protocol["training_samples"] == (2 if arm == "diol" else 6)
        assert "data_utility.py" in protocol["code_sha256"]
        assert not {"training_data.py", "scale_utility.py"}.intersection(protocol["code_sha256"])


def test_missing_materialized_subsets_fail_before_job_or_output(tmp_path, tiny_config, monkeypatch):
    monkeypatch.setattr(train_fno, "run_job", lambda *a, **k: pytest.fail("Missing subsets cannot start training"))
    output = tmp_path / "training"
    with pytest.raises(FileNotFoundError):
        train_fno.run_training(tiny_config, tmp_path / "data", output, device="cpu")
    assert not output.exists()


def test_completed_cache_training_reuses_materialized_subsets_without_rewriting_jobs(real_dataset, tmp_path, tiny_config, monkeypatch):
    from script.NRD import data_utility
    cache, fingerprint, physical = data_utility.prepare_cache(real_dataset, tmp_path / "old_cache")
    output = tmp_path / "legacy_complete"
    for arm in ("diol", "output"):
        call_job(tiny_config, (cache, fingerprint, physical), output, arm)
        _older_frozen_source(job_dir(output, arm))
    snapshot = {str(path): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in (output / "x1").rglob("*") if path.is_file()}
    subsets = tmp_path / "saved_subsets"
    build_subsets(real_dataset, subsets, scales=(.5, 1), base_diol_triples=2, validation_triples=2, test_triples=2)
    expanded = deepcopy(tiny_config)
    expanded["scales"] = [.5, 1]
    monkeypatch.setattr(data_utility, "prepare_cache", lambda *a, **k: pytest.fail("Subsets must not use the old cache"))
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("Legacy completed jobs cannot retrain"))
    result = train_fno.run_training(expanded, real_dataset, output, device="cpu", scales=[1], subsets_dir=subsets)
    assert result["status"] == "complete"
    assert result["dataset_fingerprint"] == fingerprint
    assert snapshot == {path: (Path(path).read_bytes(), Path(path).stat().st_mtime_ns) for path in snapshot}


def test_default_all_dry_run_lists_forty_serial_jobs_without_reading_subsets(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train_fno, "authenticate_subsets", lambda *a, **k: pytest.fail("Dry-run cannot load subsets"))
    data, output = tmp_path / "absent_data", tmp_path / "absent_output"
    train_fno.main(["--all", "--dry-run", "--data-dir", str(data), "--output-root", str(output)])
    plan = json.loads(capsys.readouterr().out)
    assert plan["jobs_count"] == 40 and plan["execution"] == "serial"
    expected = [(s, a, z) for s in (.25, .5, 1, 2) for a in ("diol", "output") for z in range(20260920, 20260925)]
    assert [(job["scale"], job["arm"], job["seed"]) for job in plan["jobs"]] == expected
    for job in plan["jobs"]:
        group = f"x{scale_label(job['scale'])}/{job['arm']}"
        assert Path(job["dataset_dir"]) == data / "subsets" / group
        assert Path(job["checkpoint"]) == output / group / f"seed{job['seed']}" / "best.pt"
        assert job["epochs"] == 500
    assert not data.exists() and not output.exists()


@pytest.mark.parametrize("arm", ["diol", "output"])
def test_single_and_filtered_all_cli_keep_naca_selection_semantics(tmp_path, capsys, arm):
    train_fno.main(["--scale", "1", "--arm", arm, "--seed", "20260920", "--device", "cuda", "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["jobs_count"] == 1
    assert (plan["jobs"][0]["scale"], plan["jobs"][0]["arm"], plan["jobs"][0]["seed"]) == (1, arm, 20260920)
    train_fno.main(["--all", "--scale", "1", "--dry-run"])
    all_at_scale = json.loads(capsys.readouterr().out)
    assert all_at_scale["jobs_count"] == 10 and {job["scale"] for job in all_at_scale["jobs"]} == {1}


def test_default_dispatch_calls_forty_independent_jobs_in_order(tmp_path, monkeypatch):
    config = json.loads(train_fno.DEFAULT_CONFIG.read_text())
    physical = {"data":{"neighbors_per_center":3,"ou_time":.0025,
                        "triple_dataset":train_utility.M3_DATASET_CONTRACT}}
    monkeypatch.setattr(train_fno, "authenticate_subsets", lambda *a, **k: ({"plan_hash": "f"*64}, physical, {}))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    calls = []
    def one_model(*args, **kwargs):
        calls.append((kwargs["scale"], kwargs["arm"], kwargs["seed"]))
        return {"status": "complete"}
    monkeypatch.setattr(train_fno, "run_job", one_model)
    result = train_fno.run_training(config, tmp_path / "data", tmp_path / "output", device="cpu")
    assert result["status"] == "complete" and len(result["jobs"]) == 40
    assert calls == train_fno.plan_jobs(config)


@pytest.mark.parametrize("device,cap,error_type", [
    ("cuda", None, RuntimeError), ("cpu", -1, ValueError),
    ("cpu", True, ValueError), ("cpu", 1.5, ValueError),
])
def test_invalid_launch_preserves_previous_status_before_data_authentication(
        tmp_path, tiny_config, monkeypatch, device, cap, error_type):
    output = tmp_path / "training"
    output.mkdir()
    previous = output / "training_status.json"
    previous.write_text('{"status":"complete","scope":"saved-results"}', encoding="utf-8")
    before = previous.read_bytes(), previous.stat().st_mtime_ns
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train_fno, "authenticate_subsets", lambda *a, **k: pytest.fail("Invalid launch must fail before data reads"))
    monkeypatch.setattr(train_fno, "atomic_write_json", lambda *a, **k: pytest.fail("Invalid launch must not write summaries"))
    monkeypatch.setattr(train_fno, "run_job", lambda *a, **k: pytest.fail("Invalid launch must not train"))
    with pytest.raises(error_type, match="CUDA|max_new_epochs"):
        train_fno.run_training(tiny_config, tmp_path / "data", output, device=device, max_new_epochs=cap)
    assert (previous.read_bytes(), previous.stat().st_mtime_ns) == before
    assert list(output.iterdir()) == [previous]
