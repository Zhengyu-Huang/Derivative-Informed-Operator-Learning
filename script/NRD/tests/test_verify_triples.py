"""Independent saved-label auditing only; fixtures use a tiny temporary mesh."""
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.NRD import data_utility, generate_data
from script.NRD.fem_solver import NRDFEMSolver


@pytest.fixture
def tiny_dataset(tmp_path):
    config = data_utility.load_config(PROJECT_ROOT / "script/NRD/configs/nrd_triples.json")
    config["pde"]["cells_per_axis"] = 3
    config["inverse"]["parameter_dimension"] = 16
    config["data"]["triple_dataset"].update(train_triples=2, validation_triples=1, validation_output_triples=1, test_triples=1, shard_size=1)
    root = tmp_path / "data"
    generate_data.run_triples(config, root, workers=1)
    return root


def test_verifier_reconstructs_one_triple_per_shard_without_any_PDE_solve(tiny_dataset, tmp_path, monkeypatch):
    root = tiny_dataset
    before = {path: (data_utility.file_sha256(path), path.stat().st_mtime_ns)
              for path in root.rglob("*") if path.is_file()}
    def forbidden(*_args, **_kwargs):
        raise AssertionError("Verification may assemble residuals, never solve a PDE")
    monkeypatch.setattr(NRDFEMSolver, "solve", forbidden)
    monkeypatch.setattr(NRDFEMSolver, "tangent", forbidden)
    output = tmp_path / "verification.json"
    report = data_utility.verify_triples(root, output, progress=False)
    assert report["status"] == "passed"
    assert report["checked_shards"] == report["prior_reproduced_triples"] == 5
    assert report["independently_checked_states"] == 15 and report["checked_triples"] == 5
    assert report["max_recomputed_absolute_residual"] <= report["residual_threshold"]
    assert report["verification_forward_solves"] == 0
    assert report == data_utility.read_json(output)
    assert report["verifier_sha256"] == data_utility.file_sha256(Path(data_utility.__file__))
    assert before == {path: (data_utility.file_sha256(path), path.stat().st_mtime_ns)
                      for path in root.rglob("*") if path.is_file()}


def test_invalid_shard_writes_failure_report_but_never_changes_data(tiny_dataset, tmp_path, monkeypatch):
    root = tiny_dataset
    path = next((root / "train").glob("*.npz"))
    with path.open("ab") as handle:
        handle.write(b"corrupt")
    before = {p: data_utility.file_sha256(p) for p in root.rglob("*") if p.is_file()}
    monkeypatch.setattr(NRDFEMSolver, "solve", lambda *_a, **_k: pytest.fail("No PDE solve"))
    output = tmp_path / "failed.json"
    with pytest.raises(ValueError, match="checksum|SHA256"):
        data_utility.verify_triples(root, output, progress=False)
    assert data_utility.read_json(output)["status"] == "failed"
    assert before == {p: data_utility.file_sha256(p) for p in root.rglob("*") if p.is_file()}


def test_report_cannot_be_written_into_the_dataset(tiny_dataset):
    with pytest.raises(ValueError, match="outside the immutable dataset"):
        data_utility.verify_triples(tiny_dataset, tiny_dataset / "verification.json", progress=False)
    assert not (tiny_dataset / "verification.json").exists()


def test_verifier_rejects_metadata_changed_during_check(tiny_dataset, tmp_path, monkeypatch):
    original = data_utility._verify_normalized_dataset
    def mutate_after_check(root, report, progress):
        original(root, report, progress)
        with (root / "triples_manifest.json").open("ab") as handle:
            handle.write(b"\n")
    monkeypatch.setattr(data_utility, "_verify_normalized_dataset", mutate_after_check)
    output = tmp_path / "verification.json"
    with pytest.raises(ValueError, match="metadata changed during verification"):
        data_utility.verify_triples(tiny_dataset, output, progress=False)
    assert data_utility.read_json(output)["status"] == "failed"


@pytest.mark.parametrize("key", ["base_log_diffusivity", "innovations"])
def test_verifier_rejects_forged_shared_base_or_third_innovation_even_after_checksum_update(tiny_dataset, tmp_path, key):
    root = tiny_dataset
    path = root / "train/00000000-00000001.npz"
    arrays = data_utility.load_npz(path)
    if key == "innovations":
        arrays[key][0, 2, 0, 0] += .1
    else:
        arrays[key][0, 0, 0] += .1
    data_utility.atomic_write_npz(path, **arrays)
    commit_path = path.with_suffix(".json")
    commit = data_utility.read_json(commit_path)
    commit["sha256"] = data_utility.file_sha256(path)
    data_utility.atomic_write_json(commit_path, commit)
    manifest_path = root / "triples_manifest.json"
    manifest = data_utility.read_json(manifest_path)
    manifest["shards"][0].update(sha256=commit["sha256"], commit_sha256=data_utility.file_sha256(commit_path))
    data_utility.atomic_write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="reconstruction"):
        data_utility.verify_triples(root, tmp_path / "failed.json", progress=False)
