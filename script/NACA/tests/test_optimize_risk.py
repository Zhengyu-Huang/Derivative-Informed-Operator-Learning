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
    assert optimize_risk.DEFAULT_DATA_ROOT == REPOSITORY_ROOT / "data/NACA/data/m3_t2p5e-3"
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


def test_prepare_inputs_binds_one_generated_run(tmp_path: Path) -> None:
    config = {
        "shape": {"dimension": 38,
                  "primary_training_and_optimization_bounds_chords": [-0.005, 0.005]},
        "data": {"local_pair_triples": {"train": 8192}},
        "large_generation": {"candidate_pool_size": 16384},
        "training_neighbors_without_base": {"enabled": True, "count": 3, "time": 0.0025,
                                             "fno_points": 24576, "fno_candidate_pool": 32768},
        "optimization": {"constraints": {"CL_min": 0.327, "CMz_min": 0,
                                          "maximum_thickness_over_chord_min": 0.12}},
    }
    config_path = tmp_path / "config.input.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    source_hashes = {"config": optimize_risk._sha256(config_path)}
    for name, filename in (("full_triples", "train.npz"),
                           ("fno_pool", "fno_train.npz"),
                           ("validation", "validation.npz"), ("test", "test.npz")):
        path = tmp_path / filename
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
                                     ("validation", "validation"), ("test", "test"))},
    }
    manifest["splits"]["fno_train"] = {
        "sha256": source_hashes["fno_pool"], "points": 24576, "candidate_pool": 32768,
        "attempted_candidates": 24580, "sampling_kind": "independent_scrambled_sobol",
        "protocol_sha256": optimize_risk._sha256(protocol_path),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    plan = {**layout, "training_time": 0.0025, "source_sha256": source_hashes, "scales": {}}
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
            dataset = tmp_path / "subsets" / f"x{scale}" / dataset_arm
            dataset.mkdir(parents=True, exist_ok=True)
            (dataset / "config.input.json").write_bytes(config_path.read_bytes())
            for split in ("validation", "test"):
                (dataset / f"{split}.npz").write_bytes((tmp_path / f"{split}.npz").read_bytes())
            train = dataset / "train.npz"
            train.write_bytes(f"x{scale}/{dataset_arm}".encode())
            train_hash = optimize_risk._sha256(train)
            plan["scales"][str(scale)]["train_sha256"][dataset_arm] = train_hash
            for seed in optimize_risk.SEEDS:
                model = tmp_path / "training" / f"x{scale}" / arm / f"seed{seed}" / arm / "best.pt"
                model.parent.mkdir(parents=True)
                model.write_bytes(f"x{scale}/{arm}/{seed}".encode())
                (model.parent / "metrics.json").write_text(json.dumps({
                    "method": arm, "seed": seed,
                    "data_sha256": {
                        "train": train_hash,
                        "validation": source_hashes["validation"],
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

    dt_metrics_path = tmp_path / "training/x1/diol_dt/seed20260920/diol_dt/metrics.json"
    dt_metrics = json.loads(dt_metrics_path.read_text(encoding="utf-8"))
    dt_metrics_path.write_text(json.dumps({**dt_metrics, "method": "diol"}), encoding="utf-8")
    with pytest.raises(ValueError, match="diol_dt.*does not match its training data"):
        optimize_risk.prepare_inputs(tmp_path)
    dt_metrics_path.write_text(json.dumps(dt_metrics), encoding="utf-8")

    stale = tmp_path / "training/x1/diol/seed20260920/diol/metrics.json"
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

    (tmp_path / "subsets/x2/output/train.npz").write_bytes(b"different")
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


def test_variant_starts_and_fingerprint(tmp_path: Path) -> None:
    settings = optimize_risk.SearchSettings(risk_multiplier=2.0)
    np.testing.assert_array_equal(optimize_risk.starts(7), optimize_risk.starts())
    inputs = replace(_dummy_inputs(tmp_path),
                     train_sha256={(1, "diol"): "train"},
                     checkpoint_sha256={(1, "diol"): ("weight",) * 5})
    original = optimize_risk._fingerprint(inputs, 1, "diol")
    variant = optimize_risk._fingerprint(inputs, 1, "diol", settings)
    assert original["starts"] == 8 and original["risk_multiplier"] == 3.0
    assert original["constraints"].startswith("mean(CL)-3*sample_std(CL)")
    assert variant["starts"] == 8 and variant["risk_multiplier"] == 2.0
    assert variant["constraints"].startswith("mean(CL)-2*sample_std(CL)")
    with pytest.raises(ValueError, match="sobol_starts"):
        optimize_risk.SearchSettings(sobol_starts=64)
    with pytest.raises(ValueError, match="risk_multiplier"):
        optimize_risk.SearchSettings(risk_multiplier=float("nan"))


def _frozen_imported_eight(root: Path) -> tuple[Path, optimize_risk.Inputs]:
    """Make an eight-start 2σ freeze whose recorded old source does not exist."""
    destination = root / "eight_2sigma"
    settings = optimize_risk.SearchSettings(risk_multiplier=2.0)
    inputs = replace(
        _dummy_inputs(root),
        train_sha256={(scale, arm): f"train-{scale}-{arm}"
                      for scale in optimize_risk.SCALES for arm in optimize_risk.ARMS},
        checkpoint_sha256={(scale, arm): (f"weight-{scale}-{arm}",) * 5
                           for scale in optimize_risk.SCALES for arm in optimize_risk.ARMS},
    )
    rows = [_record(index, objective=0.2, feasible=True, converged=True)
            for index in range(8)]
    for row in rows:
        drag = 0.02
        lift = 0.4
        moment = 0.03
        std = 1.0e-8  # The numerical floor for identical members.
        robust_drag = drag + 2 * std
        conservative_lift = lift - 2 * std
        conservative_moment = moment - 2 * std
        row["surrogate"].update({
            "member_drag": [drag] * 5, "member_lift": [lift] * 5,
            "member_moment_z": [moment] * 5,
            "mean_drag": drag, "std_drag": std, "robust_drag": robust_drag,
            "mean_lift": lift, "std_lift": std,
            "conservative_lift": conservative_lift,
            "mean_moment_z": moment, "std_moment_z": std,
            "conservative_moment_z": conservative_moment,
            "maximum_thickness": 0.13,
            "cp_surface_relative_l1_disagreement": 0.01,
            "objective": robust_drag / optimize_risk.DRAG_SCALE,
            "scaled_margins": [
                (conservative_lift - 0.327) / 0.327,
                conservative_moment / 0.03,
                (0.13 - 0.12) / 0.12,
            ],
        })
    for scale in optimize_risk.SCALES:
        for arm in optimize_risk.ARMS:
            document = {
                "fingerprint": optimize_risk._fingerprint(inputs, scale, arm, settings),
                "strategy": "mean_std",
                "objective": "mean(CD)+2*sample_std(CD)",
                "su2_calls_during_search": 0,
                "nearest_training_data_queries_during_search": 0,
                "selected_start_index": optimize_risk.select_record(rows),
                "records": deepcopy(rows),
                "imported_prefix": {
                    "source_root": str(root / "deleted_old_source"),
                    "source_global_freeze_sha256": "a" * 64,
                    "source_search_sha256": (f"{scale}{int(arm == 'output')}" * 32),
                    "source_starts": 65,
                    "imported_start_indices": list(range(8)),
                },
            }
            optimize_risk._write_json_atomic(
                optimize_risk._group_dir(destination, scale, arm) / "search.json", document)
    optimize_risk._write_json_atomic(
        destination / "frozen_searches.json",
        optimize_risk._expected_freeze(destination, inputs, settings),
    )
    return destination, inputs


def test_imported_eight_freeze_validates_without_historical_source(tmp_path: Path) -> None:
    destination, inputs = _frozen_imported_eight(tmp_path)
    settings = optimize_risk.SearchSettings(risk_multiplier=2.0)
    assert not (tmp_path / "deleted_old_source").exists()
    frozen = optimize_risk._load_frozen(destination, inputs, settings)
    assert frozen == optimize_risk._load_frozen(destination, inputs, settings)
    assert frozen["sobol_starts"] == 7 and frozen["risk_multiplier"] == 2.0
    assert len(frozen["searches"]) == 4
    recorded = {
        (scale, arm): optimize_risk._read_json(
            optimize_risk._group_dir(destination, scale, arm) / "search.json")
        for scale in optimize_risk.SCALES for arm in optimize_risk.ARMS
    }
    provenance = optimize_risk._validate_import_provenance(recorded, settings)
    assert provenance is not None
    assert provenance["source_files_required"] is False
    assert provenance["source_starts_recorded"] == 65
    with pytest.raises(ValueError, match="Search does not match"):
        optimize_risk._load_frozen(destination, inputs,
                                   optimize_risk.SearchSettings(risk_multiplier=3.0))


def test_imported_eight_rejects_changed_embedded_statistics(tmp_path: Path) -> None:
    destination, inputs = _frozen_imported_eight(tmp_path)
    search_path = optimize_risk._group_dir(destination, 1, "diol") / "search.json"
    document = optimize_risk._read_json(search_path)
    document["records"][0]["surrogate"]["robust_drag"] += 0.01
    optimize_risk._write_json_atomic(search_path, document)
    with pytest.raises(ValueError, match="ensemble statistics"):
        optimize_risk._load_frozen(destination, inputs,
                                   optimize_risk.SearchSettings(risk_multiplier=2.0))


def test_imported_eight_rejects_changed_provenance_even_with_rewritten_search_hash(
    tmp_path: Path,
) -> None:
    destination, inputs = _frozen_imported_eight(tmp_path)
    changed = optimize_risk._group_dir(destination, 1, "diol") / "search.json"
    document = optimize_risk._read_json(changed)
    document["imported_prefix"]["source_global_freeze_sha256"] = "b" * 64
    optimize_risk._write_json_atomic(changed, document)
    with pytest.raises(ValueError, match="inconsistent historical source"):
        optimize_risk._expected_freeze(
            destination, inputs, optimize_risk.SearchSettings(risk_multiplier=2.0)
        )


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


def test_verify_requires_complete_freeze_before_su2(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """A verify request without frozen searches cannot instantiate SU2."""
    from script.NACA import data_utility

    calls: list[object] = []
    monkeypatch.setattr(data_utility, "SU2EndpointRunner",
                        lambda *args, **kwargs: calls.append((args, kwargs)))
    with pytest.raises(FileNotFoundError, match="freeze all twelve"):
        optimize_risk.verify(tmp_path, _dummy_inputs(tmp_path))
    assert calls == []


def test_verify_rejects_su2_assets_changed_since_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from script.NACA import data_utility

    assets = {}
    for name in ("template", "mesh", "SU2_DEF", "SU2_CFD"):
        path = tmp_path / name
        path.write_bytes(name.encode())
        assets[name] = path
    inputs = replace(_dummy_inputs(tmp_path), config={"su2": {}},
                     generation_source_hashes={name: "0" * 64 for name in assets})
    frozen = {"searches": {str(scale): {
        arm: {"selected_candidate": ({"start_index": 0} if scale == 1 and arm == "diol"
                                     else None)} for arm in optimize_risk.ARMS
    } for scale in optimize_risk.SCALES}}
    optimize_risk._write_json_atomic(tmp_path / "optimization_risk/frozen_searches.json", frozen)
    monkeypatch.setattr(optimize_risk, "_load_frozen", lambda *_: frozen)
    monkeypatch.setattr(data_utility, "SU2EndpointRunner", lambda *_: type("Runner", (), {
        "template_path": assets["template"], "mesh_path": assets["mesh"],
        "su2_def": assets["SU2_DEF"], "su2_cfd": assets["SU2_CFD"],
    })())
    monkeypatch.setattr(optimize_risk, "_verify_group",
                        lambda *_: pytest.fail("Changed SU2 assets reached selected candidate"))
    with pytest.raises(ValueError, match="differ from generation protocol"):
        optimize_risk.verify(tmp_path / "optimization_risk", inputs)


def test_quality_failure_is_recorded_without_replacement(tmp_path: Path) -> None:
    """Rerunning verification must retain the one frozen failed candidate."""
    inputs = _dummy_inputs(tmp_path)
    candidate = {"start_index": 0, "physical_design_variables": [0.0] * 38}
    directory = optimize_risk._group_dir(tmp_path, 1, "diol")
    search_path = directory / "search.json"
    optimize_risk._write_json_atomic(search_path, {
        "selected_start_index": 0, "records": [candidate],
    })
    frozen = {"searches": {"1": {"diol": {
        "search_sha256": optimize_risk._sha256(search_path),
        "selected_candidate": candidate,
    }}}}
    optimize_risk._write_json_atomic(tmp_path / "frozen_searches.json", frozen)

    class FailedRunner:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, design: np.ndarray, raw: Path) -> None:
            self.calls += 1
            np.testing.assert_array_equal(design, np.zeros(38))
            raw.mkdir(parents=True)
            raise RuntimeError("Flow residual -6 exceeds acceptance limit -8")

    runner = FailedRunner()
    first = optimize_risk._verify_group(tmp_path, inputs, frozen, 1, "diol",
                                        lambda: runner)
    second = optimize_risk._verify_group(tmp_path, inputs, frozen, 1, "diol",
                                         lambda: pytest.fail("quality failure was retried"))
    assert runner.calls == 1
    assert first == second
    assert first["result"]["verification_status"] == "quality_failed"
    assert first["result"]["su2"]["residual_log10"] == -6.0
    assert first["raw_attempt_directories"] == 1
    assert (directory / "raw" / "attempt_000").is_dir()
    with pytest.raises(ValueError, match="different inputs"):
        optimize_risk._verify_group(
            tmp_path, inputs, frozen, 1, "diol",
            lambda: pytest.fail("changed asset retried SU2"),
            {"mesh": "changed"},
        )


def test_solver_fault_remains_retryable_for_same_frozen_candidate(tmp_path: Path) -> None:
    inputs = _dummy_inputs(tmp_path)
    directory = optimize_risk._group_dir(tmp_path, 1, "diol")
    candidate = {"start_index": 0, "physical_design_variables": [0.0] * 38}
    search_path = directory / "search.json"
    optimize_risk._write_json_atomic(search_path, {
        "selected_start_index": 0, "records": [candidate],
    })
    frozen = {"searches": {"1": {"diol": {
        "search_sha256": optimize_risk._sha256(search_path),
        "selected_candidate": candidate,
    }}}}
    optimize_risk._write_json_atomic(tmp_path / "frozen_searches.json", frozen)

    class FaultThenQualityFailure:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, design: np.ndarray, raw: Path) -> None:
            self.calls += 1
            raw.mkdir(parents=True)
            if self.calls == 1:
                raise RuntimeError("Command failed (1): SU2_CFD.exe; see flow.log")
            raise RuntimeError(f"Invalid mesh cell area in {raw}")

    runner = FaultThenQualityFailure()
    with pytest.raises(RuntimeError, match="Command failed"):
        optimize_risk._verify_group(tmp_path, inputs, frozen, 1, "diol", lambda: runner)
    assert not (directory / "verification.json").exists()
    assert not (directory / "verification_progress.json").exists()
    assert (directory / "raw/attempt_000").is_dir()

    completed = optimize_risk._verify_group(tmp_path, inputs, frozen, 1, "diol", lambda: runner)
    assert runner.calls == 2
    assert completed["result"]["verification_status"] == "quality_failed"
    assert completed["result"]["start_index"] == 0
    assert (directory / "raw/attempt_001").is_dir()


def test_cli_dry_run_does_not_load_models_or_write_outputs(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(optimize_risk, "prepare_inputs", lambda _: _dummy_inputs(tmp_path))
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


@pytest.mark.parametrize("obsolete", [
    ["--sobol-starts", "64"],
    ["--import-prefix-from", "old_run"],
])
def test_cli_rejects_removed_large_search_and_import_modes(obsolete: list[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        optimize_risk.build_parser().parse_args(["search", *obsolete])
    assert stopped.value.code == 2
