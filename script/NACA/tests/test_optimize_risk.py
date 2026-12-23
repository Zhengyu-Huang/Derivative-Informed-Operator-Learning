"""Fast protocol and freeze checks; no model search or SU2 solve is run."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from script.NACA import optimize_risk


def test_default_output_root_is_in_data_directory() -> None:
    assert optimize_risk.DEFAULT_DATA_ROOT == REPOSITORY_ROOT / "data/NACA/data/m3_t2p5e-3_val512_test512_d1e-3"
    assert optimize_risk.DEFAULT_OUTPUT_ROOT == (
        optimize_risk.DEFAULT_DATA_ROOT / "optimization_risk_8starts_3sigma"
    )


def _dummy_inputs(root: Path) -> optimize_risk.Inputs:
    """A tiny input identity is sufficient for tests that never load weights."""
    return optimize_risk.Inputs(
        root=root, manifest_sha256="manifest", subset_plan_sha256="subsets",
        generation_protocol_sha256="protocol", generation_source_hashes={},
        geometry_fit=root / "fit.npz", geometry_fit_sha256="fit",
        config={}, config_sha256="config", heldout_sha256={}, train_sha256={},
        checkpoints={}, checkpoint_sha256={},
    )


@pytest.mark.parametrize("config", [{}, {"heldout_protocol": {"version": 1}},
                                   {"heldout_protocol": {"version": 3}}])
def test_optimization_requires_current_heldout_protocol(config: dict) -> None:
    with pytest.raises(ValueError, match="held-out protocol version 2"):
        optimize_risk._heldout_split_names(config)


@pytest.mark.parametrize("reuse_training", [False, True])
def test_prepare_inputs_binds_one_generated_run(tmp_path: Path, reuse_training: bool) -> None:
    # The published cohort reuses the original labels and separates the FNO
    # baseline. Independent runs can keep every method under their own root.
    baseline = tmp_path
    if reuse_training:
        baseline = tmp_path / "fno"
        baseline.mkdir()
        tmp_path = tmp_path / optimize_risk.DEFAULT_DATA_ROOT.name
        tmp_path.mkdir()
    config = {
        "shape": {"dimension": 38,
                  "primary_training_and_optimization_bounds_chords": [-0.005, 0.005]},
        "data": {"local_pair_triples": {"train": 8192}},
        "large_generation": {"candidate_pool_size": 16384},
        "training_neighbors_without_base": {"enabled": True, "count": 3, "time": 0.0025,
                                             "fno_points": 24576, "fno_candidate_pool": 32768},
        "optimization": {"constraints": {"CL_min": 0.327, "CMz_min": 0,
                                          "maximum_thickness_over_chord_min": 0.12}},
        "heldout_protocol": {"version": 2},
    }
    heldout_splits = optimize_risk._heldout_split_names(config)
    config_path = tmp_path / "config.input.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    source_hashes = {"config": optimize_risk._sha256(config_path)}
    source_paths = {}
    for name, filename in (("full_triples", "train.npz"),
                           ("fno_pool", "fno_train.npz"),
                           *((split, f"{split}.npz") for split in heldout_splits)):
        path = (baseline / filename[4:] if reuse_training and filename.startswith("fno_")
                else tmp_path / filename)
        source_paths[name] = path
        path.write_bytes(name.encode())
        source_hashes[name] = optimize_risk._sha256(path)
    layout = {"schema_version": 2, "training_layout": "three_neighbors_without_base",
              "endpoint_roles": ["neighbor_1", "neighbor_2", "neighbor_3"]}
    protocol = {**layout, "config_sha256": source_hashes["config"],
                "planned_training_triples": 8192,
                "planned_endpoint_labels": 24576,
                "candidate_pool": 16384, "time": 0.0025, "base_forward_solves": 0,
                "planned_fno_points": 24576, "planned_fno_candidate_pool": 32768,
                "planned_total_training_endpoint_labels": 49152,
                "source_hashes": {name: name * 8 for name in
                                  ("template", "mesh", "SU2_DEF", "SU2_CFD")}}
    if reuse_training:
        protocol["fresh_training_solves"] = False
        protocol["training_source"] = {
            "root": str(tmp_path / "original_run"),
            "manifest_sha256": "a" * 64, "protocol_sha256": "b" * 64,
            "config_sha256": "c" * 64, "train_sha256": source_hashes["full_triples"],
            "fno_train_sha256": source_hashes["fno_pool"],
        }
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    manifest = {
        **layout, "base_forward_solves": 0, "fno_points": 24576, "fno_candidate_pool": 32768,
        "training_triples": 8192,
        "training_successful_endpoint_labels": 49152,
        "candidate_pool": 16384,
        "protocol_sha256": optimize_risk._sha256(protocol_path),
        "splits": {name: {"sha256": source_hashes[key],
                          **({"triples": 8192,
                              "successful_endpoint_labels": 24576,
                              "attempted_candidates": 8195} if name == "train" else {})}
                   for name, key in (("train", "full_triples"),
                                     *((split, split) for split in heldout_splits))},
    }
    if reuse_training:
        manifest["training_source"] = deepcopy(protocol["training_source"])
    manifest["splits"]["fno_train"] = {
        "sha256": source_hashes["fno_pool"], "points": 24576, "candidate_pool": 32768,
        "attempted_candidates": 24580, "sampling_kind": "independent_scrambled_sobol",
        "protocol_sha256": (protocol["training_source"]["protocol_sha256"] if reuse_training
                            else optimize_risk._sha256(protocol_path)),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    plan = {**layout, "training_time": 0.0025, "source_sha256": source_hashes, "scales": {}}
    physical_root = tmp_path / "training"
    dt_root = tmp_path / "training"
    roots = {"diol": physical_root, "diol_dt": dt_root, "output": baseline / "training"}
    identities = {
        "diol": {"linearization_point": "transported_chord", "algorithm_version": "transported_chord"},
        "diol_dt": {"linearization_point": "gaussian_reference", "algorithm_version": "gaussian_reference"},
        "output": {},
    }
    for scale in optimize_risk.SCALES:
        expected_points = 3072 * scale
        plan["scales"][str(scale)] = {
            "diol_triples": 1024 * scale,
            "diol_su2_labels": expected_points,
            "output_points": expected_points,
            "output_su2_labels": expected_points,
            "shared_center_labels": 0,
            "train_sha256": {},
        }
        for arm in optimize_risk.ARMS:
            dataset_arm = "diol" if arm == "diol_dt" else arm
            validation_key = "fno_validation" if dataset_arm == "output" else "validation"
            parent = baseline if dataset_arm == "output" else tmp_path
            dataset = parent / "subsets" / f"x{scale}" / dataset_arm
            dataset.mkdir(parents=True, exist_ok=True)
            (dataset / "config.input.json").write_bytes(config_path.read_bytes())
            for split in ("validation", "test"):
                source_split = validation_key if split == "validation" else split
                (dataset / f"{split}.npz").write_bytes(source_paths[source_split].read_bytes())
            train = dataset / "train.npz"
            train.write_bytes(f"x{scale}/{dataset_arm}".encode())
            train_hash = optimize_risk._sha256(train)
            plan["scales"][str(scale)]["train_sha256"][dataset_arm] = train_hash
            for seed in optimize_risk.SEEDS:
                model = roots[arm] / f"x{scale}" / arm / f"seed{seed}" / arm / "best.pt"
                model.parent.mkdir(parents=True)
                model.write_bytes(f"x{scale}/{arm}/{seed}".encode())
                (model.parent.parent / "config.resolved.json").write_text(json.dumps({"seed": seed,
                    "training": {"epochs": 500, "derivative_geometry": identities[arm]}}))
                (model.parent / "history.json").write_text(json.dumps([{"epoch": n} for n in range(1, 501)]))
                (model.parent / "metrics.json").write_text(json.dumps({
                    **identities[arm],
                    "method": arm, "seed": seed,
                    "data_sha256": {
                        "train": train_hash,
                        "validation": source_hashes[validation_key],
                        "test": source_hashes["test"],
                    },
                    "checkpoint_sha256": optimize_risk._sha256(model),
                }), encoding="utf-8")
    (tmp_path / "subsets" / "subset_plan.json").write_text(json.dumps(plan), encoding="utf-8")

    inputs = optimize_risk.prepare_inputs(tmp_path)
    assert inputs.geometry_fit == tmp_path / "subsets/x1/diol/train.npz"
    assert len(inputs.checkpoints) == 12
    assert len(inputs.checkpoints[1, "diol"]) == 5
    assert len({path for paths in inputs.checkpoints.values() for path in paths}) == 60
    assert inputs.train_sha256[1, "diol_dt"] == inputs.train_sha256[1, "diol"]
    assert inputs.checkpoints[1, "diol_dt"] != inputs.checkpoints[1, "diol"]
    assert not (tmp_path / "subsets/x1/diol_dt").exists()
    assert optimize_risk._fingerprint(inputs, 1, "diol")["subset_plan_sha256"] == inputs.subset_plan_sha256
    assert optimize_risk._fingerprint(inputs, 1, "diol")["objective_normalization_scale"] == 0.02
    assert inputs.heldout_sha256 == {split: source_hashes[split] for split in heldout_splits}

    for arm, model_root in roots.items():
        assert all(p.is_relative_to(model_root) for p in inputs.checkpoints[1, arm])
    assert inputs.model_selection["dt_training_root"] == str(dt_root)
    for arm, expected_point, expected_version in (
            ("diol", "transported_chord", "transported_chord"),
            ("diol_dt", "gaussian_reference", "gaussian_reference"),
            ("output", None, "output_only")):
        fingerprint = optimize_risk._fingerprint(inputs, 1, arm)
        assert fingerprint["linearization_point"] == expected_point
        assert fingerprint["algorithm_version"] == expected_version
        assert fingerprint["starts"] == 8 and fingerprint["risk_multiplier"] == 3
        assert fingerprint["training_root"] == inputs.model_selection["arms"][arm]["training_root"]
    wrong_chord = physical_root / "x1/diol/seed20260920/diol/metrics.json"
    metadata = json.loads(wrong_chord.read_text())
    wrong_chord.write_text(json.dumps({**metadata, **identities["diol_dt"]}))
    with pytest.raises(ValueError, match="algorithm version"):
        optimize_risk.prepare_inputs(tmp_path, training_root=physical_root,
            dt_training_root=dt_root, linearization_point="transported_chord")
    wrong_chord.write_text(json.dumps(metadata))

    wrong_version = dt_root / "x1/diol_dt/seed20260920/diol_dt/metrics.json"
    metadata = json.loads(wrong_version.read_text())
    wrong_version.write_text(json.dumps({**metadata, "algorithm_version": "midpoint_v1"}))
    with pytest.raises(ValueError, match="algorithm version"):
        optimize_risk.prepare_inputs(tmp_path)
    wrong_version.write_text(json.dumps(metadata))

    output_validation = baseline / "subsets/x1/output/validation.npz"
    output_validation.write_bytes((tmp_path / "validation.npz").read_bytes())
    with pytest.raises(ValueError, match="x1 output subset differs"):
        optimize_risk.prepare_inputs(tmp_path)
    output_validation.write_bytes(source_paths["fno_validation"].read_bytes())

    output_metrics_path = baseline / "training/x1/output/seed20260920/output/metrics.json"
    output_metrics = json.loads(output_metrics_path.read_text(encoding="utf-8"))
    stale_metrics = deepcopy(output_metrics)
    stale_metrics["data_sha256"]["validation"] = source_hashes["validation"]
    output_metrics_path.write_text(json.dumps(stale_metrics), encoding="utf-8")
    with pytest.raises(ValueError, match="output.*does not match its training data"):
        optimize_risk.prepare_inputs(tmp_path)
    output_metrics_path.write_text(json.dumps(output_metrics), encoding="utf-8")

    del manifest["splits"]["fno_validation"]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="required held-out splits"):
        optimize_risk.prepare_inputs(tmp_path)
    manifest["splits"]["fno_validation"] = {"sha256": source_hashes["fno_validation"]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    if reuse_training:
        manifest["training_source"]["train_sha256"] = "d" * 64
        (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="Training reuse provenance"):
            optimize_risk.prepare_inputs(tmp_path)
        manifest["training_source"] = deepcopy(protocol["training_source"])
        (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    dt_metrics_path = dt_root / "x1/diol_dt/seed20260920/diol_dt/metrics.json"
    dt_metrics = json.loads(dt_metrics_path.read_text(encoding="utf-8"))
    dt_metrics_path.write_text(json.dumps({**dt_metrics, "method": "diol"}), encoding="utf-8")
    with pytest.raises(ValueError, match="diol_dt.*does not match its training data"):
        optimize_risk.prepare_inputs(tmp_path)
    dt_metrics_path.write_text(json.dumps(dt_metrics), encoding="utf-8")

    stale = physical_root / "x1/diol/seed20260920/diol/metrics.json"
    metrics = json.loads(stale.read_text(encoding="utf-8"))
    metrics["data_sha256"]["train"] = "0" * 64
    stale.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match its training data"):
        optimize_risk.prepare_inputs(tmp_path)
    metrics["data_sha256"]["train"] = plan["scales"]["1"]["train_sha256"]["diol"]
    stale.write_text(json.dumps(metrics), encoding="utf-8")

    manifest["candidate_pool"] = 65536
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="8192-triple/16384-candidate"):
        optimize_risk.prepare_inputs(tmp_path)
    manifest["candidate_pool"] = 16384
    manifest["splits"]["train"]["attempted_candidates"] = 16385
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="8192-triple/16384-candidate"):
        optimize_risk.prepare_inputs(tmp_path)
    manifest["splits"]["train"]["attempted_candidates"] = 8195
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    manifest["splits"]["fno_train"]["sampling_kind"] = "selected_old_centers"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="independent FNO pool"):
        optimize_risk.prepare_inputs(tmp_path)
    manifest["splits"]["fno_train"]["sampling_kind"] = "independent_scrambled_sobol"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    plan["scales"]["8"]["output_points"] = 24575
    (tmp_path / "subsets" / "subset_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="x8 equal-label subset counts"):
        optimize_risk.prepare_inputs(tmp_path)
    plan["scales"]["8"]["output_points"] = 24576
    (tmp_path / "subsets" / "subset_plan.json").write_text(json.dumps(plan), encoding="utf-8")

    (baseline / "subsets/x2/output/train.npz").write_bytes(b"different")
    with pytest.raises(ValueError, match="subset differs"):
        optimize_risk.prepare_inputs(tmp_path)


def _record(index: int, *, objective: float, feasible: bool,
            converged: bool) -> dict:
    point = optimize_risk.starts()[index]
    return {
        "start_index": index,
        "initial_normalized_design_variables": point.tolist(),
        "normalized_design_variables": point.tolist(),
        "physical_design_variables": (optimize_risk.TRAINING_BOUND * point).tolist(),
        "optimizer": {"success": converged},
        "surrogate": {
            "objective": objective,
            "scaled_margins": ([0.01, 0.01, 0.01] if feasible else [-0.1, 0.01, 0.01]),
            "feasible": feasible,
        },
    }


def test_starts_and_surrogate_only_selection() -> None:
    points = optimize_risk.starts()
    assert points.shape == (8, 38)
    np.testing.assert_array_equal(points[0], np.zeros(38))
    assert np.max(np.abs(points)) <= 0.5
    np.testing.assert_array_equal(points, optimize_risk.starts())
    # Generate the original 64-point scrambled sequence directly: the seven
    # live Sobol starts must remain its exact prefix.
    from scipy.stats import qmc
    unit = qmc.Sobol(d=38, scramble=True, seed=optimize_risk.SOBOL_SEED).random_base2(6)
    np.testing.assert_array_equal(
        points[1:], optimize_risk.NORMALIZED_BOUND * (2.0 * unit[:7] - 1.0)
    )

    rows = [
        _record(0, objective=0.2, feasible=False, converged=True),
        _record(1, objective=0.3, feasible=True, converged=False),
        _record(2, objective=0.4, feasible=True, converged=True),
    ]
    optimize_risk._validate_records(rows, complete=False)
    # A converged feasible result takes precedence over a lower-scoring
    # nonconverged endpoint; solver outcomes never enter this selection.
    assert optimize_risk.select_record(rows) == 2
    rows[2]["surrogate"]["feasible"] = False
    with pytest.raises(ValueError, match="feasibility"):
        optimize_risk._validate_records(rows, complete=False)


def test_reference_starts_reuse_the_small_box_physical_points() -> None:
    """Both direct-SU2 boxes must start from the same eight airfoils."""
    points = optimize_risk.reference_starts()
    assert points.shape == (8, optimize_risk.DIMENSION)
    np.testing.assert_array_equal(points[0], np.zeros(optimize_risk.DIMENSION))
    np.testing.assert_array_equal(
        points, optimize_risk.TRAINING_BOUND * optimize_risk.starts()
    )
    assert np.max(np.abs(points)) <= optimize_risk.SEARCH_BOUND
    assert np.max(np.abs(points)) > 0.0
    np.testing.assert_array_equal(points, optimize_risk.reference_starts())


def test_reference_selection_uses_only_quality_passing_feasible_su2_drag() -> None:
    """A failed or infeasible direct solve cannot become the box's best design."""
    records = [
        {"start_index": 0, "verification_status": "verified",
         "su2": {"quality_pass": True, "feasible": True, "drag": 0.030}},
        {"start_index": 1, "verification_status": "quality_failed",
         "su2": {"quality_pass": False, "feasible": False, "drag": 0.001}},
        {"start_index": 2, "verification_status": "verified",
         "su2": {"quality_pass": True, "feasible": False, "drag": 0.010}},
        {"start_index": 3, "verification_status": "verified",
         "su2": {"quality_pass": True, "feasible": True, "drag": 0.020}},
        {"start_index": 4, "verification_status": "verified",
         "su2": {"quality_pass": True, "feasible": True, "drag": 0.020}},
    ]
    assert optimize_risk._select_reference_record(records) == 3
    assert optimize_risk._select_reference_record(records[1:3]) is None


def test_reference_cli_is_available_without_a_subcommand() -> None:
    parser = optimize_risk.build_parser()
    args = parser.parse_args(["--reference", "--reference-dry-run"])
    assert args.reference is True
    assert args.reference_dry_run is True
    assert args.command is None


@pytest.mark.parametrize("multiplier", [2.0, 3.0])
def test_ensemble_problem_uses_sample_standard_deviations(
    monkeypatch: pytest.MonkeyPatch,
    multiplier: float,
) -> None:
    """The same multiplier governs drag, lift and moment."""
    member_lifts = np.array([0.35, 0.36, 0.37, 0.38, 0.39])
    member_drags = np.array([0.020, 0.025, 0.030, 0.035, 0.040])
    member_moments = np.array([0.010, 0.015, 0.020, 0.025, 0.030])

    class StubModel(torch.nn.Module):
        def __init__(self, lift: float, drag: float, moment: float) -> None:
            super().__init__()
            self.register_buffer(
                "coefficients",
                torch.tensor([lift, drag, moment, 0.0], dtype=torch.float32)[None, None],
            )

        def forward(self, geometry: torch.Tensor) -> torch.Tensor:
            return geometry[:, :1, :] + self.coefficients

    monkeypatch.setattr(
        optimize_risk, "pressure_functionals_torch",
        lambda geometry, pressure, **kwargs: (
            pressure[0, 0], pressure[0, 1], pressure[0, 2]
        ),
    )
    monkeypatch.setattr(
        optimize_risk, "_surface_quadrature_weights",
        lambda geometry: torch.ones_like(geometry[:, 0, :]),
    )
    baseline = np.zeros((2, 4), dtype=np.float32)
    baseline[1] = -0.2
    basis = np.zeros((38, 2, 4), dtype=np.float32)
    basis[0, 0] = 1.0
    models = [
        StubModel(lift, drag, moment)
        for lift, drag, moment in zip(member_lifts, member_drags, member_moments)
    ]
    problem = optimize_risk.EnsembleProblem(
        models, baseline, basis, lift_min=0.327, moment_min=0.0,
        thickness_min=0.12, aoa_deg=0.0, drag_reference=0.03,
        device=torch.device("cpu"), uncertainty_multiplier=multiplier,
    )
    design = np.zeros(38, dtype=np.float64)
    result = problem.evaluate(design)
    drag_std = member_drags.std(ddof=1)
    lift_std = member_lifts.std(ddof=1)
    moment_std = member_moments.std(ddof=1)
    expected_objective = (member_drags.mean() + multiplier * drag_std) / 0.03
    expected_constraints = np.array([
        (member_lifts.mean() - multiplier * lift_std - 0.327) / 0.327,
        (member_moments.mean() - multiplier * moment_std) / 0.03,
        (0.2 - 0.12) / 0.12,
    ])

    np.testing.assert_allclose(result["std_drag"], drag_std, rtol=1e-5)
    np.testing.assert_allclose(result["std_lift"], lift_std, rtol=1e-5)
    np.testing.assert_allclose(result["std_moment_z"], moment_std, rtol=1e-5)
    np.testing.assert_allclose(problem.objective(design), expected_objective, rtol=1e-5)
    np.testing.assert_allclose(problem.constraints(design), expected_constraints, rtol=1e-5)


def test_registered_starts_and_fingerprint(tmp_path: Path) -> None:
    np.testing.assert_array_equal(optimize_risk.starts(7), optimize_risk.starts())
    inputs = replace(_dummy_inputs(tmp_path),
                     train_sha256={(1, "diol"): "train"},
                     checkpoint_sha256={(1, "diol"): ("weight",) * 5})
    fingerprint = optimize_risk._fingerprint(inputs, 1, "diol")
    assert fingerprint["starts"] == 8 and fingerprint["risk_multiplier"] == 3.0
    assert fingerprint["constraints"].startswith("mean(CL)-3*sample_std(CL)")
    with pytest.raises(ValueError, match="sobol_starts"):
        optimize_risk.SearchSettings(sobol_starts=64)
    for multiplier in (2., float("nan")):
        with pytest.raises(ValueError, match="risk_multiplier"):
            optimize_risk.SearchSettings(risk_multiplier=multiplier)


def test_mapped_fingerprints_distinguish_old_training_arms(tmp_path: Path) -> None:
    source = tmp_path / optimize_risk.DEFAULT_DATA_ROOT.name
    physical = source / "physical_reference_v3/training_physical_reference_v3"
    gaussian = source / "gaussian_reference_v2/training_gaussian_reference_v2"
    with pytest.raises(ValueError, match="archived training root"):
        optimize_risk.local_fingerprint({"arm": "diol", "training_root": str(physical)})
    for arm, original in (("diol_dt", gaussian), ("output", source / "training")):
        identity = {"arm": arm, "training_root": str(original), "checkpoint_sha256": ["keep"]}
        local = optimize_risk.local_fingerprint(identity)
        expected = tmp_path / "fno/training" if arm == "output" else source / "training"
        assert local == {**identity, "training_root": str(expected)}
        assert identity["training_root"] == str(original)
        assert optimize_risk.local_fingerprint(local) == local
    with pytest.raises(ValueError, match="archived training root"):
        optimize_risk.local_fingerprint({"arm": "diol", "training_root": str(gaussian)})


def test_global_freeze_detects_one_changed_search(tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Every group hash is bound before any later verification can run."""
    inputs = _dummy_inputs(tmp_path)
    monkeypatch.setattr(optimize_risk, "_fingerprint", lambda *_: {})
    monkeypatch.setattr(optimize_risk, "_validate_search", lambda *_: None)
    for scale in optimize_risk.SCALES:
        for arm in optimize_risk.ARMS:
            path = optimize_risk._group_dir(tmp_path, scale, arm) / "search.json"
            optimize_risk._write_json_atomic(path, {
                "selected_start_index": 0,
                "records": [{"start_index": 0,
                             "physical_design_variables": [0.0] * 38}],
            })
    frozen = optimize_risk._expected_freeze(tmp_path, inputs)
    assert sum(len(groups) for groups in frozen["searches"].values()) == 12
    optimize_risk._write_json_atomic(tmp_path / "frozen_searches.json", frozen)
    assert optimize_risk._load_frozen(tmp_path, inputs) == frozen

    changed = optimize_risk._group_dir(tmp_path, 8, "output") / "search.json"
    contents = json.loads(changed.read_text(encoding="utf-8"))
    contents["records"][0]["physical_design_variables"][0] = 0.001
    optimize_risk._write_json_atomic(changed, contents)
    with pytest.raises(ValueError, match="Frozen selections"):
        optimize_risk._load_frozen(tmp_path, inputs)


def test_cli_dry_run_does_not_load_models_or_write_outputs(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(optimize_risk, "prepare_inputs", lambda _, **kwargs: _dummy_inputs(tmp_path))
    monkeypatch.setattr(optimize_risk, "search",
                        lambda *_: pytest.fail("dry-run launched the optimizer"))
    output = tmp_path / "data" / "NACA" / "data" / "optimization_risk"
    assert optimize_risk.main(["search", "--data-root", str(tmp_path),
                               "--output-root", str(output), "--dry-run"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["groups"] == 12
    assert summary["run_manifest_sha256"] == "manifest"
    assert summary["starts_per_group"] == 8
    assert summary["objective"] == "mean(CD)+3*sample_std(CD)"
    assert not summary["models_loaded"]
    assert summary["su2_calls"] == 0
    assert not output.exists()


def test_mixed_search_cli_forwards_dt_root_and_isolates_default_output(tmp_path, monkeypatch, capsys):
    dt_root = tmp_path / "old_dt"
    calls = []
    def prepare(root, **kwargs):
        calls.append(kwargs)
        return replace(_dummy_inputs(root), linearization_point="transported_chord")
    monkeypatch.setattr(optimize_risk, "prepare_inputs", prepare)
    monkeypatch.setattr(optimize_risk, "search", lambda *_: pytest.fail("dry-run launched search"))
    optimize_risk.main(["search", "--data-root", str(tmp_path), "--dt-training-root", str(dt_root),
                        "--linearization-point", "transported_chord", "--dry-run"])
    assert calls[0]["dt_training_root"] == dt_root
    assert calls[0]["linearization_point"] == "transported_chord"
    result = json.loads(capsys.readouterr().out)
    assert Path(result["output_root"]) == tmp_path / "optimization_risk_8starts_3sigma"
    assert not Path(result["output_root"]).exists()


@pytest.mark.parametrize("obsolete", [
    ["--sobol-starts", "64"],
    ["--import-prefix-from", "old_run"],
    ["--risk-multiplier", "2"],
])
def test_cli_rejects_removed_large_search_and_import_modes(obsolete: list[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        optimize_risk.build_parser().parse_args(["search", *obsolete])
    assert stopped.value.code == 2


def test_single_endpoint_verification_cli_is_removed():
    with pytest.raises(SystemExit) as stopped:
        optimize_risk.build_parser().parse_args(["verify"])
    assert stopped.value.code == 2


def test_prior_dt_search_and_current_evaluation_share_the_same_identity(tmp_path):
    current = optimize_risk.model_selection_metadata(
        tmp_path / "training", tmp_path / "fno", tmp_path / "dt", "transported_chord")
    archived = json.loads(json.dumps(current))
    dt = archived["arms"]["diol_dt"]
    dt["algorithm_version"] = "gaussian_reference_v2"
    assert optimize_risk.local_model_selection(archived) == current
    assert optimize_risk.local_fingerprint({"arm": "diol_dt", **dt}) == {
        "arm": "diol_dt", **current["arms"]["diol_dt"]}
    assert dt["algorithm_version"] == "gaussian_reference_v2"
