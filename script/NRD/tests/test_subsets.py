"""Materialized NRD prefixes preserve existing labels, overlap and provenance."""
from __future__ import annotations

from pathlib import Path
import sys
import json
import subprocess

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.NRD import data_utility as data
from script.NRD import subsets


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    config = {"pde": {"cells_per_axis": 4}, "data": {"triple_dataset": {
        "training_construction": "three_OU_neighbors_without_base",
        "heldout_protocol": "arm_specific_validation_normalized_FE_L2_test_v1", "test_distance": .001, "train_triples": 24, "validation_triples": 2, "validation_output_triples": 2, "test_triples": 2}}}
    protocol = {"config": config, "synthetic_test_fixture": True}
    digest = data.canonical_hash(protocol)
    data.atomic_write_json(root / "triples_protocol.json", {"protocol": protocol, "protocol_hash": digest})
    data.atomic_write_json(root / "triples_config.input.json", config)
    counts = {"train": 24, "validation": 2, "validation_output":2, "test": 2}
    manifest = {"protocol_hash": digest, "status": "complete", "accepted_triples": counts, "shards": []}
    for index, (split, count) in enumerate(counts.items()):
        for start in range(0, count, 2):
            stop = min(start+2, count)
            relative = f"{split}/{start:08d}-{stop:08d}"
            ids = np.arange(start, stop, dtype=np.int64)
            fields = ids[:, None, None, None] + np.arange(75).reshape(1, 3, 5, 5)/77 + index*100
            states = fields**2 / 13
            arrays = dict(ids=ids, log_diffusivity=fields, state=states)
            if split == "test":
                from script.NRD.train_utility import FEML2, centered_references
                arrays.update({key:value.numpy() for key,value in centered_references(fields,states,FEML2(5)).items()})
            data.atomic_write_npz(root / (relative + ".npz"), **arrays)
            ledger = root / (relative + ".attempts.jsonl")
            ledger.write_text("".join(json.dumps({"protocol_hash": digest, "split": split,
                "start": start, "stop": stop, "event": "candidate_accepted", "id": int(slot),
                "retry": 0, "candidate_id": int(slot)}) + "\n" for slot in ids), encoding="utf-8")
            from script.NRD.generate_data import _triple_ledger_summary
            record = {"protocol_hash": digest, "split": split, "start": start, "stop": stop,
                "file": relative + ".npz", "sha256": data.file_sha256(root / (relative + ".npz")),
                "attempts_file": relative + ".attempts.jsonl", "attempts_sha256": data.file_sha256(ledger),
                "attempts": _triple_ledger_summary(ledger, digest, split, start, stop),
                "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                           for key, value in arrays.items()}, "quality": []}
            data.atomic_write_json(root / (relative + ".json"), record)
            record.pop("quality")
            for key, hash_key, extension in (("file", "sha256", ".npz"),
                    ("commit_file", "commit_sha256", ".json"),
                    ("attempts_file", "attempts_sha256", ".attempts.jsonl")):
                record[key] = relative + extension
                record[hash_key] = data.file_sha256(root / record[key])
            manifest["shards"].append(record)
    data.atomic_write_json(root / "triples_manifest.json", manifest)
    return root


def build(source, **kwargs):
    return data.build_subsets(source, base_diol_triples=4, validation_triples=2, test_triples=2, **kwargs)


def test_each_source_array_is_decompressed_once(source, monkeypatch):
    from collections import Counter
    from numpy.lib.npyio import NpzFile

    spec = data.plan_subsets(source, base_diol_triples=4)["specification"]
    reads = Counter()
    original = NpzFile.__getitem__

    def count_read(archive, key):
        reads[key] += 1
        return original(archive, key)

    monkeypatch.setattr(NpzFile, "__getitem__", count_read)
    subsets._read_subset_sources(spec)
    assert reads == Counter(key for shard in spec["used_shards"] for key in shard["arrays"])


def test_jvp_references_require_a_valid_subset_configuration(source):
    build(source)
    root = source / "subsets"
    refs = data.load_test_references(root, 1, "diol")
    assert all(value.dtype == np.float64 for value in refs.values())
    (root / "x1/diol/config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="configuration"):
        data.load_test_references(root, 1, "diol")


def test_four_scales_exact_prefixes_overlap_and_common_evaluation(source):
    before = {str(p): data.file_sha256(p) for p in source.rglob("*") if p.is_file()}
    plan = build(source)
    root = source / "subsets"
    assert plan["status"] == "complete"
    assert len(plan["files"]) == 32
    _, _, fingerprint = data.authenticate_subsets(root, data_dir=source, scales=[1])
    assert fingerprint == data.authenticate_dataset(source)[2]
    originals = [data.load_npz(path) for path in sorted((source / "train").glob("*.npz"))]
    expected_fields, expected_states = (np.concatenate([part[key] for part in originals]).astype(np.float32)
                                        for key in ("log_diffusivity", "state"))
    for scale, count in ((.25, 1), (.5, 2), (1, 4), (2, 8)):
        dfields, dstates = data.load_subset_arrays(root, scale, "diol", "train")
        ofields, ostates = data.load_subset_arrays(root, scale, "output", "train")
        np.testing.assert_array_equal(dfields, expected_fields[:count])
        np.testing.assert_array_equal(dstates, expected_states[:count])
        np.testing.assert_array_equal(dfields[:, 0], ofields[:count])
        np.testing.assert_array_equal(dstates[:, 0], ostates[:count])
        assert ofields.shape == ostates.shape == (3*count, 5, 5)
        assert dfields.dtype == ofields.dtype == np.float32
        assert dfields.flags.c_contiguous and dfields.flags.writeable
        for split in ("validation", "test"):
            for arm in ("diol", "output"):
                fields, states = data.load_subset_arrays(root, scale, arm, split)
                assert fields.shape == states.shape == (2, 3, 5, 5)
    for path, digest in before.items():
        assert data.file_sha256(path) == digest
    assert len(plan["checks"]["nested_scales"]) == 3
    assert plan["checks"]["shared_centers"]["2"] == {"count": 8, "equal": True}


def test_plan_is_read_only_and_hashes_only_used_source_shards(source, tmp_path):
    output = tmp_path / "not-created"
    plan = data.plan_subsets(source, output, scales=[.25], base_diol_triples=4,
                            validation_triples=2, test_triples=2)
    assert not output.exists()
    assert plan["status"] == "planned"
    assert len(plan["specification"]["used_shards"]) == 5
    assert "triples_config.input.json" in plan["specification"]["source_files"]


def test_repeated_build_preserves_every_completed_file(source):
    plan = build(source)
    root = source / "subsets"
    before = {p: (data.file_sha256(p), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    assert build(source) == plan
    for path, (digest, mtime) in before.items():
        assert data.file_sha256(path) == digest
        assert path.stat().st_mtime_ns == mtime


def test_interrupted_build_resumes_and_adopts_only_exact_orphan_file(source, monkeypatch):
    original = subsets._subset_atomic_json
    calls = 0

    def interrupted(root, path, value):
        nonlocal calls
        if Path(path).name == "subset_plan.json":
            calls += 1
            if calls == 4:
                raise RuntimeError("simulated process interruption")
        return original(root, path, value)

    with monkeypatch.context() as patch:
        patch.setattr(subsets, "_subset_atomic_json", interrupted)
        with pytest.raises(RuntimeError, match="simulated"):
            build(source)
    train = source / "subsets/x0.25/diol/train.npz"
    original_time = train.stat().st_mtime_ns
    assert build(source)["status"] == "complete"
    assert train.stat().st_mtime_ns == original_time


@pytest.mark.parametrize("relative", ["x0.25/diol/train.npz", "x1/output/validation.npz", "x2/diol/config.json"])
def test_corrupt_subset_rejected_without_repair(source, relative):
    build(source)
    path = source / "subsets" / relative
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Corrupt"):
        build(source)
    assert path.read_bytes() == b"corrupted"


def test_source_corruption_rejected_even_with_completed_subsets(source):
    build(source)
    path = source / "train/00000000-00000002.json"
    path.write_text("corrupted", encoding="utf-8")
    with pytest.raises(ValueError):
        data.authenticate_subsets(source / "subsets")


def test_load_checks_configuration_and_data_checksum(source):
    build(source)
    path = source / "subsets/x1/output/config.json"
    path.write_bytes(b"{}");
    with pytest.raises(ValueError, match="configuration"):
        data.load_subset_arrays(source / "subsets", 1, "output", "train")


def test_bad_source_ids_rejected_before_any_subset_export(source):
    manifest_path = source / "triples_manifest.json"
    manifest = data.read_json(manifest_path)
    record = manifest["shards"][0]
    path = source / record["file"]
    arrays = data.load_npz(path)
    arrays["ids"] = arrays["ids"][::-1]
    data.atomic_write_npz(path, **arrays)
    record["sha256"] = data.file_sha256(path)
    commit_path = source / record["commit_file"]
    commit = data.read_json(commit_path)
    commit["sha256"] = record["sha256"]
    data.atomic_write_json(commit_path, commit)
    record["commit_sha256"] = data.file_sha256(commit_path)
    data.atomic_write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="IDs"):
        build(source)
    assert not list((source / "subsets").rglob("*.npz"))


@pytest.mark.parametrize("option", [{"scales": [4]}, {"scales": [.25, .25]},
                                    {"validation_triples": 3}, {"base_diol_triples": 3}])
def test_bad_subset_requests_fail_without_writes(source, option):
    kwargs = {"base_diol_triples": 4, "validation_triples": 2, "test_triples": 2, **option}
    with pytest.raises(ValueError):
        data.build_subsets(source, **kwargs)
    assert not (source / "subsets").exists()


def test_existing_plan_cannot_be_repurposed_or_tampered(source):
    build(source)
    with pytest.raises(ValueError, match="different source or selection"):
        build(source, scales=[1])
    with pytest.raises(ValueError, match="base_diol_triples"):
        data.authenticate_subsets(source / "subsets", base_diol_triples=8)
    path = source / "subsets/subset_plan.json"
    plan = data.read_json(path)
    plan["checks"]["shared_centers"]["1"]["count"] = 999
    data.atomic_write_json(path, plan)
    with pytest.raises(ValueError, match="plan checksum"):
        data.authenticate_subsets(source / "subsets")


@pytest.mark.parametrize("target", ["subset_plan.json", "train.npz", "config.json"])
def test_hard_kill_during_atomic_write_retains_owned_staging_and_resumes(source, target):
    script = """
import os, sys
from pathlib import Path
from script.NRD import data_utility as data
original = data.os.replace
def stop_before_replace(src, dst):
    if Path(dst).name == sys.argv[2]:
        os._exit(91)
    original(src, dst)
data.os.replace = stop_before_replace
data.build_subsets(sys.argv[1], base_diol_triples=4, validation_triples=2, test_triples=2)
"""
    result = subprocess.run([sys.executable, "-c", script, str(source), target], cwd=PROJECT_ROOT,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 91, result.stderr
    staging = source / "subsets/.subset_staging"
    orphans = {p: data.file_sha256(p) for p in staging.iterdir()}
    assert len(orphans) == 1
    assert build(source)["status"] == "complete"
    assert {p: data.file_sha256(p) for p in staging.iterdir()} == orphans


def test_reserved_staging_does_not_ignore_arbitrary_user_files(source):
    staging = source / "subsets/.subset_staging"
    staging.mkdir(parents=True)
    unexpected = staging / "user-file.txt"
    unexpected.write_text("preserve me", encoding="utf-8")
    with pytest.raises(ValueError, match="Unrecognized file in reserved"):
        build(source)
    assert unexpected.read_text(encoding="utf-8") == "preserve me"


def test_rewritten_npz_and_manifest_cannot_bypass_original_commit(source):
    manifest_path = source / "triples_manifest.json"
    manifest = data.read_json(manifest_path)
    record = manifest["shards"][0]
    path = source / record["file"]
    arrays = data.load_npz(path)
    arrays["state"] += 1
    data.atomic_write_npz(path, **arrays)
    record["sha256"] = data.file_sha256(path)
    data.atomic_write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="checksum mismatch"):
        build(source)
    assert not (source / "subsets").exists()


def test_manifest_counts_must_match_frozen_scientific_configuration(source):
    manifest_path = source / "triples_manifest.json"
    manifest = data.read_json(manifest_path)
    manifest["accepted_triples"]["train"] = 22
    data.atomic_write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="scientific configuration"):
        build(source)


def test_used_commit_array_layout_must_match_frozen_mesh(source):
    manifest_path = source / "triples_manifest.json"
    manifest = data.read_json(manifest_path)
    record = manifest["shards"][0]
    path = source / record["commit_file"]
    commit = data.read_json(path)
    commit["arrays"]["state"]["shape"][-1] = 99
    data.atomic_write_json(path, commit)
    record["arrays"] = commit["arrays"]
    record["commit_sha256"] = data.file_sha256(path)
    data.atomic_write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="physical array metadata"):
        build(source)
