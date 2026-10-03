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


def test_x8_output_uses_every_center_in_the_new_source() -> None:
    config = subsets.load_config(REPOSITORY_ROOT / "data" / "NACA" / "config.input.json")
    source_rows = config["data"]["local_pair_triples"]["train"]
    x8_diol_rows = subsets.TRIPLES_PER_SCALE * max(subsets.SCALES)
    x8_output_rows = 3 * x8_diol_rows
    assert (source_rows, x8_diol_rows, x8_output_rows) == (24576, 8192, 24576)


def _sample_archives(tmp_path: Path) -> dict[str, Path]:
    """Construct a miniature version of the 38-variable accepted stream."""

    count = 12  # 3 * (2 triples per scale) * maximum test scale 2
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
    source["innovation_minus"] = np.zeros((count, 38))
    source["innovation_plus"] = np.zeros((count, 38))
    source["candidate_indices"] = np.array([0, 1, 3, *range(4, 13)])
    source.update({
        "baseline_geometry": geometry[0],
        "rho": np.asarray(0.99),
        "beta": np.asarray(0.1),
        "half_step": np.asarray(0.0001),
        "uniform_bound_chords": np.asarray(0.005),
        "sampling_kind": np.asarray("synthetic"),
        "rejection_count": np.asarray(1, dtype=np.int64),
    })
    pool = {field: source[parent] for field, parent in subsets.POOL_FROM_SOURCE.items()}
    heldout = {
        f"amplitude_{suffix}": np.full((1, 38), 0.004 + index * 0.00001)
        for index, suffix in enumerate(("center", "minus", "plus"))
    }
    paths = {
        name: tmp_path / name
        for name in ("triples.npz", "pool.npz", "validation.npz", "test.npz", "config.json")
    }
    np.savez_compressed(paths["triples.npz"], **source)
    np.savez_compressed(paths["pool.npz"], **pool)
    np.savez_compressed(paths["validation.npz"], **heldout)
    np.savez_compressed(paths["test.npz"], **heldout)
    paths["config.json"].write_text(json.dumps({"shape": {"dimension": 38}}), encoding="utf-8")
    return paths


def test_center_pool_is_derived_from_the_same_accepted_stream(tmp_path: Path) -> None:
    paths = _sample_archives(tmp_path)
    destination = tmp_path / "derived_center_pool.npz"
    subsets.write_center_pool(paths["triples.npz"], destination, rows=6)

    with np.load(paths["triples.npz"]) as triples, np.load(destination) as pool:
        assert set(pool.files) == set(subsets.POOL_FROM_SOURCE)
        for pool_field, source_field in subsets.POOL_FROM_SOURCE.items():
            np.testing.assert_array_equal(pool[pool_field], triples[source_field][:6])
        assert np.array_equal(pool["candidate_indices"], np.array([0, 1, 3, 4, 5, 6]))

    with pytest.raises(FileExistsError):
        subsets.write_center_pool(paths["triples.npz"], destination, rows=6)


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
        source_triples=paths["triples.npz"], center_pool=paths["pool.npz"],
        validation_npz=paths["validation.npz"], test_npz=paths["test.npz"],
        config=paths["config.json"], output_root=target,
        scales=(1, 2), triples_per_scale=2,
    )
    assert plan["scales"]["1"]["diol_su2_labels"] == 6
    assert plan["scales"]["2"]["output_su2_labels"] == 12
    assert plan["scales"]["2"]["shared_center_labels"] == 4
    with np.load(target / "x1/diol/train.npz") as x1, np.load(target / "x2/diol/train.npz") as x2:
        assert x1["geometry_center"].shape == (2, 3, 256)
        assert x2["geometry_center"].shape == (4, 3, 256)
        assert int(x1["rejection_count"]) == 0
        assert int(x2["rejection_count"]) == 1
        assert np.array_equal(x1["geometry_center"], x2["geometry_center"][:2])
    with np.load(target / "x2/output/train.npz") as output:
        assert output["geometry"].shape == (12, 3, 256)
        assert np.array_equal(output["candidate_indices"][:4], np.array([0, 1, 3, 4]))
    with pytest.raises(FileExistsError):
        subsets.prepare(
            source_triples=paths["triples.npz"], center_pool=paths["pool.npz"],
            validation_npz=paths["validation.npz"], test_npz=paths["test.npz"],
            config=paths["config.json"], output_root=target,
            scales=(1, 2), triples_per_scale=2,
        )


def test_center_pool_must_match_source(tmp_path: Path) -> None:
    paths = _sample_archives(tmp_path)
    with np.load(paths["pool.npz"]) as archive:
        altered = {name: archive[name].copy() for name in archive.files}
    altered["pressure"][0, 0, 0] += 1.0
    np.savez_compressed(paths["pool.npz"], **altered)
    with pytest.raises(ValueError, match="Center pool pressure differs"):
        subsets._check_shared_source(paths["triples.npz"], paths["pool.npz"], pool_rows=12)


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
            source_triples=paths["triples.npz"], center_pool=paths["pool.npz"],
            validation_npz=paths["validation.npz"], test_npz=paths["test.npz"],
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
            source_triples=paths["triples.npz"], center_pool=paths["pool.npz"],
            validation_npz=paths["validation.npz"], test_npz=paths["test.npz"],
            config=paths["config.json"], output_root=data_root,
            scales=(1,), triples_per_scale=2,
        )


def test_subsets_cli_defaults_to_data_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_root = tmp_path / "data/NACA/data"
    monkeypatch.setattr(subsets, "SUBSETS_ROOT", data_root / "subsets")
    selected: dict[str, Path] = {}

    def fake_prepare(**kwargs: Path) -> dict:
        selected.update(kwargs)
        return {"scales": {}}

    monkeypatch.setattr(subsets, "prepare", fake_prepare)
    subsets.subsets_main([
        "--source-triples", str(tmp_path / "train.npz"),
        "--center-pool", str(tmp_path / "center_pool_24576.npz"),
        "--validation-npz", str(tmp_path / "validation.npz"),
        "--test-npz", str(tmp_path / "test.npz"),
        "--config", str(tmp_path / "config.input.json"),
    ])
    assert selected["output_root"] == data_root / "subsets"
    assert json.loads(capsys.readouterr().out)["output_root"] == str((data_root / "subsets").resolve())
