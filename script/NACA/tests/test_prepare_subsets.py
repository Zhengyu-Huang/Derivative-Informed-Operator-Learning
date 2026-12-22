"""Small synthetic checks for row-prefix extraction and provenance guards."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from script.NACA import data_utility as subsets


def test_x8_uses_8192_neighbor_groups_and_24576_independent_fno_points() -> None:
    config = subsets.load_config(REPOSITORY_ROOT / "script/NACA/configs/naca_normalized_test.json")
    source_rows = config["data"]["local_pair_triples"]["train"]
    x8_diol_rows = subsets.TRIPLES_PER_SCALE * max(subsets.SCALES)
    x8_output_rows = 3 * x8_diol_rows
    assert (source_rows, x8_diol_rows, x8_output_rows) == (8192, 8192, 24576)
    assert config["training_neighbors_without_base"]["fno_points"] == x8_output_rows


def _sample_archives(tmp_path: Path) -> dict[str, Path]:
    """Construct a miniature version of the 38-variable accepted stream."""

    count = 4  # 2 groups per scale * maximum test scale 2
    x = np.linspace(0.05, 0.95, 256)
    geometry = np.broadcast_to(np.stack((0.06 + 0 * x, -0.06 + 0 * x, x)),
                               (count, 3, 256)).copy()
    amplitude = np.repeat((0.0001 * np.arange(count))[:, None], 38, axis=1)
    source: dict[str, np.ndarray] = {}
    for suffix, shift in (("center", 0.0), ("minus", -0.00001), ("plus", 0.00002)):
        source[f"geometry_{suffix}"] = geometry.copy()
        source[f"pressure_{suffix}"] = np.ones((count, 2, 256)) * (0.5 + shift)
        source[f"amplitude_{suffix}"] = amplitude + shift
        source[f"residual_{suffix}"] = np.full(count, -9.0)
        source[f"latent_{suffix}"] = np.zeros((count, 38))
        for field in ("lift", "drag", "moment", "maximum_thickness",
                      "iterations", "wall_seconds"):
            source[f"{field}_{suffix}"] = np.ones(count)
    source["innovation_center"] = np.zeros((count, 38))
    source["innovation_minus"] = np.zeros((count, 38))
    source["innovation_plus"] = np.zeros((count, 38))
    source["latent_base"] = np.zeros((count, 38))
    source["amplitude_base"] = np.full((count, 38), -0.001)
    source["candidate_indices"] = np.array([0, 1, 3, 4])
    source.update({
        "baseline_geometry": geometry[0],
        "rho": np.asarray(np.exp(-0.0025)),
        "beta": np.asarray(np.sqrt(-np.expm1(-0.005))),
        "half_step": np.asarray(0.0001),
        "uniform_bound_chords": np.asarray(0.005),
        "sampling_kind": np.asarray("synthetic"),
        "rejection_count": np.asarray(1, dtype=np.int64),
        "training_layout": np.asarray("three_neighbors_without_base"),
        "endpoint_roles": np.asarray(["neighbor_1", "neighbor_2", "neighbor_3"]),
        "training_time": np.asarray(0.0025),
    })
    # Independent FNO stream has its own acceptance indices and 3N labels.
    pool = {
        "geometry": np.repeat(geometry[:1], 12, axis=0),
        "pressure": np.full((12, 2, 256), 0.75),
        "amplitude": np.repeat((-0.003 + 0.0001 * np.arange(12))[:, None], 38, axis=1),
        "lift": np.ones(12), "drag": np.ones(12), "residual_log10": np.full(12, -9.0),
        "candidate_indices": np.array([1, 2, *range(4, 14)]),
        "sampling_kind": np.asarray("independent_scrambled_sobol"),
        "endpoint_role": np.asarray("independent_fno"),
        "uniform_bound_chords": np.asarray(0.005),
        "seed": np.asarray(20261102), "rejection_count": np.asarray(2),
    }
    heldout = {
        f"amplitude_{suffix}": np.full((1, 38), 0.004 + index * 0.00001)
        for index, suffix in enumerate(("center", "minus", "plus"))
    }
    paths = {
        name: tmp_path / name
        for name in ("triples.npz", "pool.npz", "validation.npz", "fno_validation.npz", "test.npz", "config.json")
    }
    np.savez_compressed(paths["triples.npz"], **source)
    np.savez_compressed(paths["pool.npz"], **pool)
    np.savez_compressed(paths["validation.npz"], **heldout)
    np.savez_compressed(paths["test.npz"], **{k: v+.0001 for k, v in heldout.items()})
    fno_validation = {**pool, "amplitude": pool["amplitude"]+.0045}
    np.savez_compressed(paths["fno_validation.npz"], **fno_validation)
    paths["config.json"].write_text(json.dumps({
        "shape": {"dimension": 38},
        "heldout_protocol": {"version": 2, "fno_validation_points": 12},
        "training_neighbors_without_base": {
            "enabled": True, "count": 3, "time": 0.0025, "fno_seed": 20261102,
        },
    }), encoding="utf-8")
    return paths


def test_prefix_accepts_rejection_of_first_candidate(tmp_path: Path) -> None:
    source = tmp_path / "rejected_first.npz"
    np.savez_compressed(source, candidate_indices=np.array([1, 2, 4], dtype=np.int64))
    indices = subsets._candidate_prefix(source, 3)
    np.testing.assert_array_equal(indices, [1, 2, 4])
    assert subsets._reject_count(indices) == 2


def test_portable_subsets_preserve_prefix_and_rejection_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _sample_archives(tmp_path)
    data_root = tmp_path / "data/NACA/data"
    monkeypatch.setattr(subsets, "DATA_ROOT", data_root)
    monkeypatch.setattr(subsets, "SUBSETS_ROOT", data_root / "subsets")
    target = data_root / "subsets"
    plan = subsets.prepare(
        source_triples=paths["triples.npz"], fno_pool=paths["pool.npz"],
        validation_npz=paths["validation.npz"], test_npz=paths["test.npz"],
        fno_validation_npz=paths["fno_validation.npz"],
        config=paths["config.json"], output_root=target,
        scales=(1, 2), triples_per_scale=2,
    )
    assert plan["scales"]["1"]["diol_su2_labels"] == 6
    assert plan["scales"]["2"]["output_su2_labels"] == 12
    assert plan["schema_version"] == 2
    assert plan["scales"]["2"]["shared_center_labels"] == 0
    assert plan["source_sha256"]["fno_pool"] == subsets._sha256(paths["pool.npz"])
    with np.load(target / "x1/diol/train.npz") as x1, np.load(target / "x2/diol/train.npz") as x2:
        assert x1["geometry_center"].shape == (2, 3, 256)
        assert x2["geometry_center"].shape == (4, 3, 256)
        assert int(x1["rejection_count"]) == 0
        assert int(x2["rejection_count"]) == 1
        assert np.array_equal(x1["geometry_center"], x2["geometry_center"][:2])
        assert x2["training_layout"].item() == "three_neighbors_without_base"
        assert x2["endpoint_roles"].tolist() == ["neighbor_1", "neighbor_2", "neighbor_3"]
        assert x2["amplitude_base"].shape == (4, 38)
        assert "geometry_base" not in x2 and "pressure_base" not in x2
    with np.load(target / "x2/output/train.npz") as output:
        assert output["geometry"].shape == (12, 3, 256)
        assert np.array_equal(output["candidate_indices"][:4], np.array([1, 2, 4, 5]))
        assert output["endpoint_role"].item() == "independent_fno"
        assert int(output["rejection_count"]) == 2
    with pytest.raises(FileExistsError):
        subsets.prepare(
            source_triples=paths["triples.npz"], fno_pool=paths["pool.npz"],
            validation_npz=paths["validation.npz"], test_npz=paths["test.npz"],
        fno_validation_npz=paths["fno_validation.npz"],
            config=paths["config.json"], output_root=target,
            scales=(1, 2), triples_per_scale=2,
        )


def test_legacy_pool_is_not_accepted_as_independent_fno(tmp_path: Path) -> None:
    paths = _sample_archives(tmp_path)
    with np.load(paths["triples.npz"]) as archive:
        altered = {field: archive[f"{field}_center"] for field in ("geometry", "pressure", "lift", "drag", "amplitude")}
    np.savez_compressed(paths["pool.npz"], **altered)
    with pytest.raises(ValueError, match="Independent FNO pool lacks fields"):
        subsets._check_independent_pool(paths["pool.npz"])


@pytest.mark.parametrize("field,replacement", [
    ("training_layout", np.asarray("base_with_two_neighbors")),
    ("endpoint_roles", np.asarray(["base", "neighbor_1", "neighbor_2"])),
    ("training_time", np.asarray(0.00125)),
    ("rho", np.asarray(0.99)),
])
def test_neighbor_source_rejects_old_roles_or_wrong_time(
    tmp_path: Path, field: str, replacement: np.ndarray,
) -> None:
    paths = _sample_archives(tmp_path)
    with np.load(paths["triples.npz"]) as archive:
        altered = {name: archive[name] for name in archive.files}
    altered[field] = replacement
    np.savez_compressed(paths["triples.npz"], **altered)
    with pytest.raises(ValueError, match="three OU neighbors|OU time"):
        subsets._check_neighbor_source(paths["triples.npz"])


def test_missing_role_metadata_is_not_guessed_from_three_endpoints(tmp_path: Path) -> None:
    paths = _sample_archives(tmp_path)
    with np.load(paths["triples.npz"]) as archive:
        legacy = {name: archive[name] for name in archive.files if name != "endpoint_roles"}
    np.savez_compressed(paths["triples.npz"], **legacy)
    with pytest.raises(ValueError, match="M3 neighbor archive lacks fields"):
        subsets._check_neighbor_source(paths["triples.npz"])


@pytest.mark.parametrize("bad_field", ["pressure", "residual_log10"])
def test_independent_fno_quality_is_checked(tmp_path: Path, bad_field: str) -> None:
    paths = _sample_archives(tmp_path)
    with np.load(paths["pool.npz"]) as archive:
        altered = {name: archive[name] for name in archive.files}
    altered[bad_field].flat[0] = np.nan
    np.savez_compressed(paths["pool.npz"], **altered)
    with pytest.raises(ValueError, match="FNO-pool accepted-label quality failed"):
        subsets._check_selected_quality(paths["triples.npz"], paths["pool.npz"],
                                        triple_rows=4, pool_rows=12)


def test_independent_fno_heldout_overlap_is_rejected(tmp_path: Path) -> None:
    paths = _sample_archives(tmp_path)
    with np.load(paths["pool.npz"]) as archive:
        altered = {name: archive[name] for name in archive.files}
    altered["amplitude"][0] = 0.004
    np.savez_compressed(paths["pool.npz"], **altered)
    with pytest.raises(ValueError, match="Independent FNO training labels overlap"):
        subsets._check_heldout_overlap(paths["triples.npz"], paths["pool.npz"],
                                       paths["validation.npz"], paths["test.npz"],
                                       triple_rows=4, pool_rows=12)


def test_independent_fno_cannot_reuse_a_diol_neighbor(tmp_path: Path) -> None:
    paths = _sample_archives(tmp_path)
    with np.load(paths["pool.npz"]) as archive:
        altered = {name: archive[name] for name in archive.files}
    with np.load(paths["triples.npz"]) as archive:
        altered["amplitude"][0] = archive["amplitude_plus"][2]
    np.savez_compressed(paths["pool.npz"], **altered)
    with pytest.raises(ValueError, match="Independent FNO training labels overlap DIOL"):
        subsets._check_heldout_overlap(paths["triples.npz"], paths["pool.npz"],
                                       paths["validation.npz"], paths["test.npz"],
                                       triple_rows=4, pool_rows=12)


@pytest.mark.parametrize("outside_name", ("datasets", "checkpoints", "reports", "source"))
def test_subsets_cannot_be_written_outside_generated_data_tree(
    outside_name: str,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _sample_archives(tmp_path)
    data_root = tmp_path / "data/NACA/data"
    monkeypatch.setattr(subsets, "DATA_ROOT", data_root)
    monkeypatch.setattr(subsets, "SUBSETS_ROOT", data_root / "subsets")
    with pytest.raises(ValueError, match="Output directory must be"):
        subsets.prepare(
            source_triples=paths["triples.npz"], fno_pool=paths["pool.npz"],
            validation_npz=paths["validation.npz"], test_npz=paths["test.npz"],
        fno_validation_npz=paths["fno_validation.npz"],
            config=paths["config.json"], output_root=tmp_path / "data/NACA" / outside_name,
            scales=(1,), triples_per_scale=2,
        )


def test_data_root_is_not_an_output_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _sample_archives(tmp_path)
    data_root = tmp_path / "data/NACA/data"
    monkeypatch.setattr(subsets, "DATA_ROOT", data_root)
    monkeypatch.setattr(subsets, "SUBSETS_ROOT", data_root / "subsets")
    with pytest.raises(ValueError, match="Output directory must be"):
        subsets.prepare(
            source_triples=paths["triples.npz"], fno_pool=paths["pool.npz"],
            validation_npz=paths["validation.npz"], test_npz=paths["test.npz"],
        fno_validation_npz=paths["fno_validation.npz"],
            config=paths["config.json"], output_root=data_root,
            scales=(1,), triples_per_scale=2,
        )


def test_main_subsets_keep_the_combined_plan_and_split_fno_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "data/NACA/data"
    cohort = data_root / "m3_t2p5e-3_val512_test512_d1e-3"
    cohort.mkdir(parents=True)
    paths = _sample_archives(tmp_path)
    fno = data_root / "fno"
    fno.mkdir()
    for name, destination in (("triples.npz", cohort / "train.npz"),
                              ("pool.npz", fno / "train.npz"),
                              ("validation.npz", cohort / "validation.npz"),
                              ("fno_validation.npz", fno / "validation.npz"),
                              ("test.npz", cohort / "test.npz"),
                              ("config.json", cohort / "config.input.json")):
        destination.write_bytes(paths[name].read_bytes())
    monkeypatch.setattr(subsets, "DATA_ROOT", data_root)
    monkeypatch.setattr(subsets, "SUBSETS_ROOT", cohort / "subsets")
    original_prepare = subsets.prepare
    monkeypatch.setattr(subsets, "prepare", lambda **kw:
                        original_prepare(**kw, scales=(1, 2), triples_per_scale=2))
    subsets.subsets_main([])
    result = json.loads((cohort / "subsets/subset_plan.json").read_text())
    assert result["scales"]["2"]["output_points"] == 12
    assert (cohort / "subsets/x2/diol/train.npz").is_file()
    assert not (cohort / "subsets/x2/output").exists()
    assert not (fno / "subsets/x2/diol").exists()
    assert subsets._sha256(fno / "subsets/x2/output/train.npz") == result["scales"]["2"]["train_sha256"]["output"]
    for root, arm in ((cohort, "diol"), (fno, "output")):
        directory = root / "subsets/x2" / arm
        assert (directory / "validation.npz").read_bytes() == (root / "validation.npz").read_bytes()
        assert (directory / "test.npz").read_bytes() == (cohort / "test.npz").read_bytes()
    assert not (data_root / "subsets").exists()
    with pytest.raises(FileExistsError):
        subsets.subsets_main(["--data-root", str(cohort)])


def test_split_publication_rejects_existing_fno_tree(tmp_path, monkeypatch):
    cohort = tmp_path / subsets.RUN_ROOT.name
    cohort.mkdir()
    paths = _sample_archives(tmp_path)
    monkeypatch.setattr(subsets, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(subsets, "SUBSETS_ROOT", cohort / "subsets")
    args = dict(source_triples=paths["triples.npz"], fno_pool=paths["pool.npz"],
                validation_npz=paths["validation.npz"], test_npz=paths["test.npz"],
                fno_validation_npz=paths["fno_validation.npz"], config=paths["config.json"],
                output_root=cohort / "subsets", scales=(1,), triples_per_scale=2)
    fno = tmp_path / "fno/subsets"
    # A failure between the two commits leaves no published partial cohort.
    rename = subsets.os.rename
    def fail_manifest(source, target):
        if target == cohort / "subsets":
            raise PermissionError("locked")
        rename(source, target)
    with monkeypatch.context() as context:
        context.setattr(subsets.os, "rename", fail_manifest)
        with pytest.raises(PermissionError, match="locked"):
            subsets.prepare(**args)
    assert not (cohort / "subsets").exists() and not fno.exists()
    fno.mkdir()
    (fno / "existing").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        subsets.prepare(**args)
    assert (fno / "existing").read_bytes() == b"keep"
    assert not (cohort / "subsets").exists()


def test_subsets_cli_defaults_to_data_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert subsets.SUBSETS_ROOT == REPOSITORY_ROOT / "data/NACA/data/m3_t2p5e-3_val512_test512_d1e-3/subsets"
    data_root = tmp_path / "data/NACA/data/m3_t2p5e-3_val512_test512_d1e-3"
    monkeypatch.setattr(subsets, "SUBSETS_ROOT", data_root / "subsets")
    selected: dict[str, Path] = {}

    def fake_prepare(**kwargs: Path) -> dict:
        selected.update(kwargs)
        return {"scales": {}}

    monkeypatch.setattr(subsets, "prepare", fake_prepare)
    subsets.subsets_main([
        "--source-triples", str(tmp_path / "train.npz"),
        "--fno-pool", str(tmp_path / "fno_train.npz"),
        "--validation-npz", str(tmp_path / "validation.npz"),
        "--fno-validation-npz", str(tmp_path / "fno_validation.npz"),
        "--test-npz", str(tmp_path / "test.npz"),
        "--config", str(tmp_path / "config.input.json"),
    ])
    assert selected["output_root"] == data_root / "subsets"
    assert selected["fno_pool"] == tmp_path / "fno_train.npz"
    assert json.loads(capsys.readouterr().out)["output_root"] == str((data_root / "subsets").resolve())
    custom = tmp_path / "cohort"
    subsets.subsets_main(["--data-root", str(custom)])
    assert selected["fno_pool"] == custom / "fno_train.npz"
    assert selected["fno_validation_npz"] == custom / "fno_validation.npz"
    assert selected["output_root"] == custom / "subsets"
    with pytest.raises(SystemExit):
        subsets.subsets_main(["--source-triples", str(custom / "train.npz")])
