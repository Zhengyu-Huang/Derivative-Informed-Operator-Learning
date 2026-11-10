"""Deterministic sampling and small fake-solver checks; never launch SU2."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from script.NACA.data_utility import SU2EndpointRunner, _local_pair_samples, _three_neighbor_samples, _shape_basis, load_config
from script.NACA import generate_data
from script.NACA.generate_data import centered_samples, prepare_heldout


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def test_local_ou_neighbors_are_reproducible_and_in_box():
    parameters = dict(count=8, dimension=38, bound=0.005,
                      rho=np.exp(-0.00125),
                      beta=np.sqrt(-np.expm1(-0.0025)),
                      seed=20261020, secondary_seed=21261023)
    first = _local_pair_samples(**parameters)
    second = _local_pair_samples(**parameters)
    for suffix in ("center", "minus", "plus"):
        amplitude = first[f"amplitude_{suffix}"]
        assert amplitude.shape == (8, 38)
        assert np.max(np.abs(amplitude)) < 0.005
        np.testing.assert_array_equal(amplitude, second[f"amplitude_{suffix}"])
    # The two branches use different innovations, not antithetic signs.
    assert not np.array_equal(first["innovation_minus"], first["innovation_plus"])
    np.testing.assert_allclose(first["latent_minus"],
                               parameters["rho"] * first["latent_center"]
                               + parameters["beta"] * first["innovation_minus"])
    np.testing.assert_allclose(first["latent_plus"],
                               parameters["rho"] * first["latent_center"]
                               + parameters["beta"] * first["innovation_plus"])


def test_fresh_recipe_and_hicks_henne_basis():
    config = load_config(REPOSITORY_ROOT / "data" / "NACA" / "config.input.json")
    assert config["data"]["local_pair_triples"] == {"train": 8192, "validation": 512}
    assert config["data"]["centered_triples"] == {"test": 64}
    assert config["large_generation"]["candidate_pool_size"] == 16384
    assert 3 * config["data"]["local_pair_triples"]["train"] == 24576
    assert config["training_neighbors_without_base"]["fno_points"] == 24576
    assert config["training_neighbors_without_base"]["time"] == .0025
    assert config["local_pair_triple_transport"]["time"] == .00125
    assert config["training"]["methods"] == ["diol", "diol_dt", "output"]
    assert (config["local_pair_triple_transport"]["validation_scramble_seed"]
            + config["local_pair_triple_transport"]["split_seed_offsets"]["validation"]
            == 20261021)
    basis = _shape_basis(config)
    assert basis.shape == (38, 3, 256)
    assert np.all(basis[:19, 0] == 0)  # First 19 parameters act on the lower surface.
    assert np.all(basis[19:, 1] == 0)  # Last 19 act on the upper surface.


def test_three_neighbors_use_same_latent_base_and_three_distinct_innovations():
    parameters = dict(count=16, dimension=38, bound=.005,
                      rho=float(np.exp(-.0025)), beta=float(np.sqrt(-np.expm1(-.005))),
                      seed=20261025, secondary_seed=21261028, third_seed=20261101)
    first = _three_neighbor_samples(**parameters)
    repeated = _three_neighbor_samples(**parameters)
    for key, values in first.items():
        np.testing.assert_array_equal(values, repeated[key])
    for suffix in ("center", "minus", "plus"):
        np.testing.assert_array_equal(first[f"latent_{suffix}"],
                                      parameters["rho"] * first["latent_base"]
                                      + parameters["beta"] * first[f"innovation_{suffix}"])
        assert not np.array_equal(first[f"amplitude_{suffix}"], first["amplitude_base"])
        assert np.max(np.abs(first[f"amplitude_{suffix}"])) < .005
    innovations = [first[f"innovation_{s}"] for s in ("center", "minus", "plus")]
    assert all(not np.array_equal(innovations[a], innovations[b])
               for a, b in ((0, 1), (0, 2), (1, 2)))


def test_rendered_su2_case_uses_recipe_physics_not_template_defaults(tmp_path: Path):
    config = load_config(REPOSITORY_ROOT / "data" / "NACA" / "config.input.json")
    template = tmp_path / "case.cfg"
    template.write_text(
        "SOLVER= NAVIER_STOKES\nMACH_NUMBER= 0.5\nAOA= 0\n"
        "FREESTREAM_PRESSURE= 80000\nFREESTREAM_TEMPERATURE= 300\nITER= 250\n",
        encoding="utf-8",
    )
    mesh = tmp_path / "mesh.su2"
    mesh.write_text("fixture", encoding="utf-8")
    solver_bin = tmp_path / "bin"
    solver_bin.mkdir()
    for executable in ("SU2_DEF.exe", "SU2_CFD.exe"):
        (solver_bin / executable).write_bytes(b"fixture")
    config["su2"].update(template=str(template), mesh=str(mesh), binary_dir=str(solver_bin))
    runner = SU2EndpointRunner(config, tmp_path)
    rendered = runner._render_config(np.zeros(38), flow=True)
    for line in (
        "SOLVER= EULER", "MACH_NUMBER= 0.80000000000000004", "AOA= 1.25",
        "FREESTREAM_PRESSURE= 101325", "FREESTREAM_TEMPERATURE= 288.14999999999998",
        "ITER= 500",
    ):
        assert line in rendered


def test_centered_test_plan_is_deterministic_and_symmetric():
    args = dict(count=128, dimension=38, bound=0.005,
                beta=np.sqrt(-np.expm1(-0.01)), seed=20261022)
    first = centered_samples(**args)
    second = centered_samples(**args)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    np.testing.assert_allclose(
        first["amplitude_plus"] - first["amplitude_center"],
        first["amplitude_center"] - first["amplitude_minus"], rtol=0, atol=1e-17,
    )
    assert first["inside_bounds"].sum() >= 64


def test_fresh_heldouts_have_required_fields_and_resume_by_hash(tmp_path: Path):
    config = load_config(REPOSITORY_ROOT / "data" / "NACA" / "config.input.json")
    config["data"]["local_pair_triples"]["validation"] = 2
    config["data"]["centered_triples"]["test"] = 2
    config_path = tmp_path / "config.input.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    basis = _shape_basis(config)
    baseline = np.zeros((3, 256))
    baseline[0] = 0.06
    baseline[1] = -0.06
    baseline[2] = np.linspace(0, 1, 256)

    class FakeRunner:
        dimension = 38
        residual_limit = -8.0

        def __init__(self):
            self.calls = 0

        def run(self, amplitude: np.ndarray, _path: Path):
            self.calls += 1
            geometry = baseline + np.einsum("d,dcp->cp", amplitude, basis)
            pressure = np.ones((2, 256)) * (0.5 + amplitude.sum())
            return SimpleNamespace(
                geometry=geometry, pressure=pressure,
                lift=0.33, drag=0.02, moment_z=0.01,
                maximum_thickness=float((geometry[0] - geometry[1]).max()),
                residual_log10=-9.0, iterations=50, wall_seconds=1.0,
            )

    runner = FakeRunner()
    source_hashes = {"mesh": "a", "template": "b", "SU2_CFD": "c", "SU2_DEF": "d"}
    kwargs = dict(config=config, output=tmp_path, runner=runner, basis=basis,
                  bound=0.005, config_path=config_path, source_hashes=source_hashes)
    first = prepare_heldout(**kwargs, baseline_holder={})
    assert runner.calls == 12
    assert first["validation"]["seed"] == 20261021
    assert first["test"]["seed"] == 20261022
    with np.load(tmp_path / "validation.npz") as validation:
        assert validation["geometry_center"].shape == (2, 3, 256)
    with np.load(tmp_path / "test.npz") as test:
        assert test["geometry_center"].shape == (2, 3, 256)
        np.testing.assert_allclose(
            test["direction_center"],
            (test["geometry_plus"] - test["geometry_minus"]) / float(test["beta"]),
        )
        np.testing.assert_allclose(
            test["pressure_derivative_center"],
            (test["pressure_plus"] - test["pressure_minus"]) / float(test["beta"]),
        )
    second = prepare_heldout(**kwargs, baseline_holder={})
    assert runner.calls == 12
    assert second == first


@pytest.mark.parametrize("rejected_prefix", (0, 4, 5))
@pytest.mark.parametrize("neighbor_only", (False, True))
def test_small_full_generation_respects_fixed_candidate_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    rejected_prefix: int, neighbor_only: bool,
):
    config = load_config(REPOSITORY_ROOT / "data" / "NACA" / "config.input.json")
    if neighbor_only:
        config["training_neighbors_without_base"].update(fno_points=12, fno_candidate_pool=16)
    else:
        config.pop("training_neighbors_without_base")
    config["data"]["local_pair_triples"] = {"train": 4, "validation": 2}
    config["data"]["centered_triples"] = {"test": 2}
    config["large_generation"]["shard_triples"] = 2
    config["large_generation"]["candidate_pool_size"] = 8
    config["large_generation"]["minimum_free_disk_gib"] = 0
    config_path = tmp_path / "recipe.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assets = [tmp_path / name for name in ("mesh", "template", "cfd", "def")]
    for asset in assets:
        asset.write_bytes(b"fake solver fixture")
    baseline = np.zeros((3, 256))
    baseline[0] = 0.06
    baseline[1] = -0.06
    baseline[2] = np.linspace(0, 1, 256)
    transport = config["local_pair_triple_transport"]
    seed = int(transport["scramble_seed"]) + int(transport["split_seed_offsets"]["train"])
    time = .0025 if neighbor_only else float(transport["time"])
    candidate_plan = (_three_neighbor_samples if neighbor_only else _local_pair_samples)(
        count=8, dimension=38, bound=0.005,
        rho=float(np.exp(-time)), beta=float(np.sqrt(-np.expm1(-2*time))),
        seed=seed, secondary_seed=seed + int(transport["secondary_direction_seed_offset"]),
        **({"third_seed": config["training_neighbors_without_base"]["third_direction_seed"]} if neighbor_only else {}),
    )
    rejected_amplitudes = [
        candidate_plan[f"amplitude_{suffix}"][index]
        for index in range(rejected_prefix)
        for suffix in ("center", "minus", "plus")
    ]

    class FakeRunner:
        dimension = 38
        residual_limit = -8.0

        def __init__(self, recipe: dict, _workspace: Path):
            self.basis = _shape_basis(recipe)
            self.mesh_path, self.template_path, self.su2_cfd, self.su2_def = assets

        def run(self, amplitude: np.ndarray, _path: Path):
            if neighbor_only and "shards" in _path.parts:
                assert not any(np.array_equal(amplitude, base) for base in candidate_plan["amplitude_base"])
            if any(np.array_equal(amplitude, rejected) for rejected in rejected_amplitudes):
                raise RuntimeError("Flow residual did not meet the quality gate")
            geometry = baseline + np.einsum("d,dcp->cp", amplitude, self.basis)
            return SimpleNamespace(
                geometry=geometry, pressure=np.ones((2, 256)) * (0.5 + amplitude.sum()),
                lift=0.33, drag=0.02, moment_z=0.01,
                maximum_thickness=float((geometry[0] - geometry[1]).max()),
                residual_log10=-9.0, iterations=50, wall_seconds=1.0,
            )

    monkeypatch.setattr(generate_data, "SU2EndpointRunner", FakeRunner)
    output = tmp_path / "run"
    output.mkdir()
    args = SimpleNamespace(
        config=config_path, output_dir=output, su2_template=None, su2_mesh=None,
        su2_bin_dir=None, minimum_free_disk_gib=None, training_triples=None,
        shard_triples=None, max_new_shards=1,
    )
    assert generate_data.generate(args) is None
    heldout_hash = generate_data._sha256(output / "test.npz")
    assert (output / "shards/train_0000/metadata.json").is_file()
    args.max_new_shards = None
    if rejected_prefix == 5:
        with pytest.raises(RuntimeError, match="Fixed candidate pool exhausted"):
            generate_data.generate(args)
        assert not (output / "train.npz").exists()
        assert not (output / "manifest.json").exists()
        return
    manifest = generate_data.generate(args)
    assert manifest is not None
    assert manifest["training_triples"] == 4
    assert manifest["training_successful_endpoint_labels"] == (24 if neighbor_only else 12)
    assert manifest["candidate_pool"] == 8
    assert manifest["splits"]["train"]["attempted_candidates"] == 4 + rejected_prefix
    assert manifest["unattempted_training_candidates"] == 4 - rejected_prefix
    assert (output / "protocol.json").is_file()
    assert json.loads((output / "protocol.json").read_text(encoding="utf-8"))["candidate_pool"] == 8
    assert manifest["splits"]["test"]["sha256"] == heldout_hash
    with np.load(output / "train.npz", allow_pickle=False) as train:
        assert train["geometry_center"].shape == (4, 3, 256)
        if neighbor_only:
            assert str(train["training_layout"]) == "three_neighbors_without_base"
            assert train["endpoint_roles"].tolist() == ["neighbor_1", "neighbor_2", "neighbor_3"]
            assert float(train["training_time"]) == pytest.approx(.0025)
            indices = train["candidate_indices"]
            for suffix in ("center", "minus", "plus"):
                np.testing.assert_array_equal(train[f"amplitude_{suffix}"], candidate_plan[f"amplitude_{suffix}"][indices])
            assert "pressure_base" not in train
    if neighbor_only:
        with np.load(output / "fno_train.npz") as fno:
            assert fno["geometry"].shape == (12, 3, 256)
            assert str(fno["endpoint_role"]) == "independent_fno"
        assert manifest["base_forward_solves"] == 0
        assert manifest["splits"]["fno_train"]["points"] == 12
        completed_hash = generate_data._sha256(output / "fno_train.npz")
        generate_data.generate(args)
        assert generate_data._sha256(output / "fno_train.npz") == completed_hash


def test_authenticated_training_prefix_import_resumes_without_training_solves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """Only authenticated old training shards are copied; held-outs are fresh."""
    config = load_config(REPOSITORY_ROOT / "data" / "NACA" / "config.input.json")
    config.pop("training_neighbors_without_base")  # Explicit legacy source-import coverage.
    config["data"]["local_pair_triples"] = {"train": 6, "validation": 2}
    config["data"]["centered_triples"] = {"test": 2}
    config["large_generation"].update(shard_triples=2, candidate_pool_size=16,
                                      minimum_free_disk_gib=0)
    old_recipe = tmp_path / "old_recipe.json"
    old_recipe.write_text(json.dumps(config), encoding="utf-8")
    assets = [tmp_path / name for name in ("mesh", "template", "cfd", "def")]
    for asset in assets:
        asset.write_bytes(b"fake solver fixture")
    baseline = np.zeros((3, 256))
    baseline[0], baseline[1], baseline[2] = (
        0.06, -0.06, np.linspace(0, 1, 256))

    class FakeRunner:
        dimension = 38
        residual_limit = -8.0
        training_calls = 0
        heldout_calls = 0

        def __init__(self, recipe: dict, _workspace: Path):
            self.basis = _shape_basis(recipe)
            self.mesh_path, self.template_path, self.su2_cfd, self.su2_def = assets

        def run(self, amplitude: np.ndarray, path: Path):
            if "shards" in path.parts:
                FakeRunner.training_calls += 1
            else:
                FakeRunner.heldout_calls += 1
            geometry = baseline + np.einsum("d,dcp->cp", amplitude, self.basis)
            return SimpleNamespace(
                geometry=geometry, pressure=np.ones((2, 256)) * (0.5 + amplitude.sum()),
                lift=0.33, drag=0.02, moment_z=0.01,
                maximum_thickness=float((geometry[0] - geometry[1]).max()),
                residual_log10=-9.0, iterations=50, wall_seconds=1.0,
            )

    monkeypatch.setattr(generate_data, "SU2EndpointRunner", FakeRunner)
    old_output = tmp_path / "old"
    old_output.mkdir()
    args = SimpleNamespace(
        config=old_recipe, output_dir=old_output, su2_template=None,
        su2_mesh=None, su2_bin_dir=None, minimum_free_disk_gib=None,
        training_triples=None, shard_triples=None, max_new_shards=None,
        reuse_training_shards_from=None,
    )
    assert generate_data.generate(args)["training_triples"] == 6
    assert FakeRunner.training_calls == 18
    assert FakeRunner.heldout_calls == 12

    config["data"]["local_pair_triples"]["train"] = 4
    config["large_generation"]["candidate_pool_size"] = 8
    new_recipe = tmp_path / "new_recipe.json"
    new_recipe.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "imported"
    output.mkdir()
    args.config = new_recipe
    args.output_dir = output
    args.reuse_training_shards_from = old_output
    args.max_new_shards = 1
    assert generate_data.generate(args) is None
    assert FakeRunner.training_calls == 18
    assert FakeRunner.heldout_calls == 24  # New validation/test were solved.
    first = output / "shards" / "train_0000"
    assert generate_data._sha256(first / "train.npz") == generate_data._sha256(
        old_output / "shards" / "train_0000" / "train.npz")
    assert json.loads((first / "metadata.json").read_text())["new_training_solver_calls"] == 0
    args.max_new_shards = None
    manifest = generate_data.generate(args)
    assert manifest["training_import"]["imported_training_triples"] == 4
    assert manifest["new_training_solver_calls"] == 0
    assert FakeRunner.training_calls == 18
    assert FakeRunner.heldout_calls == 24  # Held-outs and imported shards resumed.
    protocol = json.loads((output / "protocol.json").read_text())
    assert not protocol["fresh_training_solves"]
    with np.load(old_output / "train.npz") as old, np.load(output / "train.npz") as new:
        for field in ("candidate_indices", "amplitude_center", "pressure_center"):
            np.testing.assert_array_equal(new[field], old[field][:4])

    # Tampering with even one source shard must fail before any new SU2 call.
    source_meta = old_output / "shards" / "train_0000" / "metadata.json"
    altered = json.loads(source_meta.read_text())
    altered["candidate_offset"] = 1
    source_meta.write_text(json.dumps(altered), encoding="utf-8")
    args.output_dir = tmp_path / "rejected"
    args.output_dir.mkdir()
    with pytest.raises(ValueError, match="metadata or SHA failed"):
        generate_data.generate(args)
    assert FakeRunner.heldout_calls == 24
    assert not (args.output_dir / "test.npz").exists()
