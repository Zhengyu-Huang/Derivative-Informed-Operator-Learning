"""Offline plots read only the current generated ensemble and search records."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from script.NACA import plot_results


def test_default_plot_paths_use_the_three_method_experiment() -> None:
    root = plot_results.PROJECT_ROOT / "data/NACA/data/m3_t2p5e-3_val512_test512_d1e-3"
    assert plot_results.RUN_ROOT == root
    assert plot_results.DEFAULT_EVALUATION == root / "ensemble_metrics.json"
    assert plot_results.DEFAULT_TRAINING_ROOT == root / "training"
    assert plot_results.DEFAULT_DT_TRAINING_ROOT == root / "training"
    assert plot_results.DEFAULT_BASELINE_TRAINING_ROOT == root.parent / "fno/training"
    assert plot_results.DEFAULT_TEST == root / "test.npz"
    assert plot_results.DEFAULT_SU2_CONFIG == root / "config.input.json"
    assert plot_results.DEFAULT_OUTPUT == root / "figures"
    assert plot_results.DEFAULT_SELECTION_ROOT == root / "selection_all_candidates_su2"
    assert plot_results.DEFAULT_REFERENCE_ROOT == root / "reference_su2_8starts"
    assert (plot_results.DEFAULT_OPTIMIZATION_ROOT
            == plot_results.RUN_ROOT / "optimization_risk_8starts_3sigma")


def _write_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def test_risk_figure_can_show_no_selected_candidates(tmp_path: Path) -> None:
    rows = {(scale, arm): {"verification_status": "no_feasible_candidate",
                           "su2_drag": None, "surrogate_mean_drag": None,
                           "surrogate_std_drag": None}
            for scale in plot_results.SCALES for arm in plot_results.METHODS}
    output = tmp_path / "empty_risk.png"
    plot_results._plot_risk(rows, output)
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def _branch_identity(arm):
    return {"diol": {"linearization_point": "transported_chord", "algorithm_version": "transported_chord"},
            "diol_dt": {"linearization_point": "gaussian_reference", "algorithm_version": "gaussian_reference"},
            "output": {"linearization_point": None, "algorithm_version": "output_only"}}[arm]


def _test_error_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    test_path = tmp_path / "test.npz"
    # This mode verifies the archive hash; it does not load its pressure arrays.
    np.savez_compressed(test_path, marker=np.array([1]))
    test_hash = plot_results._sha256(test_path)
    training_root = tmp_path / "training"
    evaluation = {"schema_version": 1, "test_sha256": test_hash, "groups": {}}
    for scale in plot_results.SCALES:
        evaluation["groups"][str(scale)] = {}
        for arm in plot_results.METHODS:
            hashes = []
            for index, seed in enumerate(plot_results.SEEDS):
                directory = training_root / f"x{scale}" / arm / f"seed{seed}" / arm
                directory.mkdir(parents=True)
                checkpoint = directory / "best.pt"
                checkpoint.write_bytes(f"{scale}-{arm}-{seed}".encode())
                digest = plot_results._sha256(checkpoint)
                hashes.append(digest)
                _write_json(directory.parent / "config.resolved.json", {"training": {"epochs": 500, "derivative_geometry": _branch_identity(arm)}})
                _write_json(directory / "history.json", [{"epoch": n} for n in range(1, 501)])
                _write_json(directory / "metrics.json", {
                    "method": arm, "seed": seed,
                    **_branch_identity(arm),
                    "checkpoint_sha256": digest, "data_sha256": {"test": test_hash},
                    **{key: 0.01 * (index + 1) + {"diol": 0.0, "diol_dt": 0.02, "output": 0.04}[arm]
                       for _, key in plot_results.TEST_ERROR_METRICS},
                })
            evaluation["groups"][str(scale)][arm] = {
                "scale": scale, "arm": arm, "labels": 3072 * scale,
                "test_sha256": test_hash, "member_checkpoint_sha256": hashes,
                **_branch_identity(arm),
            }
    evaluation_path = tmp_path / "ensemble_metrics.json"
    _write_json(evaluation_path, evaluation)
    return evaluation_path, training_root, test_path


def test_member_error_summary_uses_sample_variance() -> None:
    summary = plot_results._test_error_summary([0.01, 0.02, 0.03, 0.04, 0.05])
    assert summary["mean_fraction"] == pytest.approx(0.03)
    assert summary["sample_variance_fraction_squared"] == pytest.approx(0.00025)
    assert summary["sample_std_fraction"] == pytest.approx(np.sqrt(0.00025))
    assert summary["sample_variance_percentage_points_squared"] == pytest.approx(2.5)
    assert summary["sample_std_percentage_points"] == pytest.approx(np.sqrt(2.5))


def test_test_error_writes_two_panels_and_member_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluation, training_root, test_path = _test_error_inputs(tmp_path)
    subplot_shapes = []
    subplot_axes = []
    original_subplots = plot_results.plt.subplots

    def record_subplots(rows, columns, **kwargs):
        subplot_shapes.append((rows, columns))
        figure, axes = original_subplots(rows, columns, **kwargs)
        subplot_axes.append(axes)
        return figure, axes

    monkeypatch.setattr(plot_results.plt, "subplots", record_subplots)
    paths = plot_results.test_error(evaluation, training_root, test_path,
                                    tmp_path / "figures")
    assert subplot_shapes == [(1, 2)]
    assert all(axis.get_xscale() == "log" and axis.get_yscale() == "log"
               for axis in subplot_axes[0])
    left_handles, left_labels = subplot_axes[0][0].get_legend_handles_labels()
    right_handles, right_labels = subplot_axes[0][1].get_legend_handles_labels()
    assert left_labels == ["FNO ($C_p$)", "FNO ($C_d$)",
                           "DIOL-FNO ($C_p$)", "DIOL-FNO ($C_d$)"]
    assert right_labels == ["FNO", "DIOL-FNO"]
    for handles, labels in ((left_handles, left_labels),
                            (right_handles, right_labels)):
        for handle, label in zip(handles, labels):
            line = handle.lines[0]
            expected_color = "#1f77b4" if label.startswith("DIOL-FNO") else "#d62728"
            assert line.get_color() == expected_color
            assert line.get_marker() == "o"
            assert line.get_markerfacecolor() == ("none" if label.startswith("DIOL-FNO") else expected_color)
            assert line.get_linestyle() == ("--" if label.endswith("($C_d$)") else "-")
            expected_mean = 5.0 if label.startswith("DIOL-FNO") else 7.0
            np.testing.assert_allclose(line.get_ydata(orig=False), np.full(len(plot_results.SCALES), expected_mean))
    for axis in subplot_axes[0]:
        assert axis.title.get_fontsize() == axis.xaxis.label.get_fontsize() == axis.yaxis.label.get_fontsize() == 12
        assert all(tick.get_fontsize() == 12 for tick in axis.get_xticklabels() + axis.get_yticklabels())
    assert paths["test_error_plot"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert paths["test_error_plot"].name == "NACA_test_error_mean_std.png"
    assert paths["test_error_statistics"].name == "NACA_test_error_statistics.csv"
    with paths["test_error_statistics"].open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(plot_results.SCALES) * len(plot_results.METHODS) * 3
    assert {row["metric"] for row in rows} == {"cp_l1", "cd", "jvp_l1"}
    cp = next(row for row in rows if row["scale"] == "1" and row["training"] == "diol"
              and row["metric"] == "cp_l1")
    assert float(cp["mean_percent"]) == pytest.approx(3.0)
    assert float(cp["sample_variance_percentage_points_squared"]) == pytest.approx(2.5)
    assert float(cp["sample_std_percentage_points"]) == pytest.approx(np.sqrt(2.5))


def test_test_error_cli_forwards_variant(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(sys, "argv", ["plot_results", "--test_error", "--linearization-point", "transported_chord"])
    monkeypatch.setattr(plot_results, "test_error", lambda *args, **kwargs: calls.append((args, kwargs)) or {})
    plot_results.main()
    assert calls == [((plot_results.DEFAULT_EVALUATION, plot_results.DEFAULT_TRAINING_ROOT,
                       plot_results.DEFAULT_TEST, plot_results.DEFAULT_OUTPUT), {
                           "baseline_training_root": plot_results.DEFAULT_BASELINE_TRAINING_ROOT,
                           "dt_training_root": plot_results.DEFAULT_DT_TRAINING_ROOT,
                           "linearization_point": "transported_chord"})]


@pytest.mark.parametrize("flags", [["--test_error", "--chord"], ["--optimization", "--chord"]])
def test_plot_cli_rejects_retired_chord_switch(monkeypatch: pytest.MonkeyPatch, capsys, flags) -> None:
    monkeypatch.setattr(sys, "argv", ["plot_results", *flags])
    with pytest.raises(SystemExit) as error:
        plot_results.main()
    assert error.value.code == 2
    assert "unrecognized arguments: --chord" in capsys.readouterr().err


def test_log_test_error_rejects_nonpositive_lower_error_bar(tmp_path: Path) -> None:
    rows = [
        {"scale": scale, "training": arm, "metric": name, "labels": 3072 * scale,
         "mean_percent": 2.0, "sample_std_percentage_points": 0.1}
        for scale in plot_results.SCALES for arm in plot_results.METHODS
        for name, _ in plot_results.TEST_ERROR_METRICS
    ]
    next(row for row in rows if row["training"] == "output")["sample_std_percentage_points"] = 2.0
    output = tmp_path / "test_error.png"
    with pytest.raises(ValueError, match="cannot be shown on a log axis"):
        plot_results._plot_test_error(rows, output)
    assert not output.exists()


def test_test_error_rejects_changed_checkpoint_before_writing(
    tmp_path: Path,
) -> None:
    evaluation, training_root, test_path = _test_error_inputs(tmp_path)
    checkpoint = training_root / "x4" / "output" / f"seed{plot_results.SEEDS[2]}" / "output" / "best.pt"
    checkpoint.write_bytes(b"modified checkpoint")
    output = tmp_path / "figures"
    with pytest.raises(ValueError, match="checkpoint/metrics/test mismatch"):
        plot_results.test_error(evaluation, training_root, test_path, output)
    assert not output.exists()


def _write_small_pressure_vtk(path: Path, *, offset: float = 0.0) -> None:
    path.write_text(
        "# vtk DataFile Version 3.0\n"
        "test pressure\nASCII\nDATASET UNSTRUCTURED_GRID\n"
        "POINTS 4 double\n"
        "-0.1 -0.2 0 1.1 -0.2 0 1.1 0.2 0 -0.1 0.2 0\n"
        "CELLS 1 5\n4 0 1 2 3\nCELL_TYPES 1\n9\n"
        "POINT_DATA 4\nSCALARS Pressure double 1\nLOOKUP_TABLE default\n"
        f"{1 + offset} {1.1 + offset} {0.9 + offset} {1.2 + offset}\n",
        encoding="utf-8",
    )


def _write_small_test_archive(path: Path) -> None:
    count = 4
    x = np.linspace(0.0, 1.0, 256)
    geometry = np.zeros((count, 3, 256), dtype=np.float64)
    geometry[:, 0, :] = 0.06 * np.sin(np.pi * x)
    geometry[:, 1, :] = -0.06 * np.sin(np.pi * x)
    geometry[:, 2, :] = x
    cp = np.ones((count, 2, 256), dtype=np.float64)
    cp[:, 0, :] += 0.1 * x
    amplitudes = np.repeat(np.arange(count, dtype=np.float64)[:, None], 38, axis=1)
    np.savez_compressed(
        path, geometry_center=geometry, pressure_center=cp,
        amplitude_center=amplitudes, candidate_indices=np.arange(10, 10 + count),
    )


def test_visualization_selects_two_distinct_matched_test_centers(tmp_path: Path) -> None:
    archive = tmp_path / "test.npz"
    _write_small_test_archive(archive)
    first = plot_results._visualization_samples(archive)
    second = plot_results._visualization_samples(archive)
    assert [sample["row_index"] for sample in first] == [
        sample["row_index"] for sample in second
    ]
    assert len({sample["row_index"] for sample in first}) == 2
    assert [sample["label"] for sample in first] == ["Airfoil 0", "Airfoil 1"]
    for sample in first:
        assert sample["candidate_index"] == sample["row_index"] + 10
        assert sample["amplitudes"][0] == sample["row_index"]


def test_ascii_vtk_pressure_uses_actual_cells_and_pressure(tmp_path: Path) -> None:
    path = tmp_path / "flow.vtk"
    _write_small_pressure_vtk(path)
    xy, triangles, pressure = plot_results._read_ascii_vtk_pressure(path)
    assert xy.shape == (4, 2)
    np.testing.assert_array_equal(triangles, [[0, 1, 2], [0, 2, 3]])
    np.testing.assert_allclose(pressure, [1.0, 1.1, 0.9, 1.2])
    path.write_text("surface Cp only", encoding="utf-8")
    with pytest.raises(ValueError, match="ASCII VTK"):
        plot_results._read_ascii_vtk_pressure(path)


def test_visualization_writes_two_by_two_panels_from_two_real_volume_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = tmp_path / "test.npz"
    _write_small_test_archive(archive)
    config_path = tmp_path / "config.input.json"
    _write_json(config_path, {"su2": {"dataset_only_overrides": {}}})
    asset = tmp_path / "solver_asset"
    asset.write_bytes(b"test asset")
    selected = {sample["label"]: sample for sample in plot_results._visualization_samples(archive)}

    class FakeRunner:
        def __init__(self, config, workspace):
            assert config["su2"]["dataset_only_overrides"]["OUTPUT_FILES"] == (
                "(SURFACE_CSV, PARAVIEW_ASCII)"
            )
            assert config["su2"]["cleanup_successful_endpoint_meshes"] is False
            self.template_path = self.mesh_path = self.su2_def = self.su2_cfd = asset

        def run(self, amplitudes, directory):
            sample = selected[directory.parent.name]
            np.testing.assert_array_equal(amplitudes, sample["amplitudes"])
            _write_small_pressure_vtk(
                directory / "flow.vtk", offset=0.1 if sample["label"] == "Airfoil 1" else 0.0,
            )
            _write_json(directory / "summary.json", {"success": True})
            return SimpleNamespace(geometry=sample["geometry"], pressure=sample["cp"])

    subplot_shape = []
    original_subplots = plot_results.plt.subplots

    def record_subplots(rows, columns, **kwargs):
        subplot_shape.append((rows, columns))
        return original_subplots(rows, columns, **kwargs)

    monkeypatch.setattr(plot_results, "SU2EndpointRunner", FakeRunner)
    monkeypatch.setattr(plot_results.plt, "subplots", record_subplots)
    outputs = plot_results.visualization_sample(archive, config_path, tmp_path / "figures")
    assert subplot_shape == [(2, 2)]
    assert outputs["png"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert outputs["svg"].is_file()
    metadata = json.loads(outputs["metadata"].read_text(encoding="utf-8"))
    assert metadata["layout"] == "2x2"
    assert [sample["label"] for sample in metadata["samples"]] == ["Airfoil 0", "Airfoil 1"]
    assert metadata["pressure_color_limits"] == pytest.approx([0.9, 1.3])


def _optimization_geometry_and_cp(design: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Small, distinguishable surface labels for three synthetic designs."""
    x = np.linspace(0.0, 1.0, 256)
    geometry = np.stack((
        (0.06 + 2.0 * design[0]) * np.sin(np.pi * x),
        -(0.06 - design[0]) * np.sin(np.pi * x),
        x,
    ))
    cp = np.stack((1.0 + 10.0 * design[0] + 0.1 * x,
                   0.9 + 10.0 * design[0] - 0.1 * x))
    return geometry, cp


def _write_optimization_endpoint(
    directory: Path, design: np.ndarray, coefficients: dict,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    geometry, cp = _optimization_geometry_and_cp(design)
    np.savez_compressed(directory / "endpoint.npz", geometry=geometry, pressure=cp)
    _write_json(directory / "summary.json", {
        "success": True, "amplitudes": design.tolist(),
        "drag": coefficients["drag"], "lift": coefficients["lift"],
        "moment_z": coefficients["moment_z"],
    })


def _optimization_inputs(tmp_path: Path, *, no_feasible_x8: bool = False):
    """All eight true endpoints, with the true winner different from proxy choice."""
    from script.NACA.verify_all_candidates import _digest, _group_result, _su2_values

    baseline, _ = _optimization_geometry_and_cp(np.zeros(38))
    test_path, config_path = tmp_path / "test.npz", tmp_path / "config.input.json"
    np.savez_compressed(test_path, baseline_geometry=baseline)
    _write_json(config_path, {
        "su2": {"mach": .8, "angle_of_attack_deg": 1.25,
                "maximum_inner_iterations": 500, "dataset_acceptance_residual_log10": -8.,
                "dataset_only_overrides": {"ITER": "500", "CONV_RESIDUAL_MINVAL": "-8"}},
        "shape": {"dimension": 38, "kind": "HICKS_HENNE", "surface_points_per_branch": 256},
        "optimization": {"moment_reference": [.25, 0., 0.], "constraints": {
            "CL_min": .327, "CMz_min": 0., "maximum_thickness_over_chord_min": .12}},
    })
    test_hash = plot_results._sha256(test_path)
    manifest_path = tmp_path / "manifest.json"
    _write_json(manifest_path, {"training_layout": "three_neighbors_without_base",
                               "base_forward_solves": 0, "splits": {"test": {"sha256": test_hash}}})
    manifest_hash = plot_results._sha256(manifest_path)
    asset = tmp_path / "solver_asset"
    asset.write_bytes(b"fixed synthetic SU2 asset")
    assets = {key: plot_results._sha256(asset) for key in ("template", "mesh", "SU2_DEF", "SU2_CFD")}
    evaluation = {"schema_version": 1, "test_sha256": test_hash, "groups": {}}
    frozen = {"strategy": "mean_std", "risk_multiplier": 3,
              "run_manifest_sha256": manifest_hash, "searches": {}}
    risk_root, selection_root = tmp_path / "searches", tmp_path / "selection"
    searches = {}
    for scale in plot_results.SCALES:
        evaluation["groups"][str(scale)] = {}
        frozen["searches"][str(scale)] = {}
        for method_index, arm in enumerate(("output", "diol", "diol_dt")):
            checkpoints = [f"{arm}-{scale}-{seed}" for seed in range(5)]
            evaluation["groups"][str(scale)][arm] = {
                "test_sha256": test_hash, "member_checkpoint_sha256": checkpoints,
                **_branch_identity(arm)}
            records = []
            for index in range(8):
                design = [0.001 + method_index * .0005 + (index - 2) * .00001] * 38
                records.append({
                    "start_index": index, "physical_design_variables": design,
                    "optimizer": {"success": index != 2},
                    "surrogate": {"mean_drag": .014 + index * .001, "std_drag": .0001,
                                  "mean_lift": .35, "std_lift": .001,
                                  "mean_moment_z": .024, "std_moment_z": .001}})
            search = {"fingerprint": {**_branch_identity(arm),
                "config_sha256": plot_results._sha256(config_path),
                "heldout_sha256": {"test": test_hash}, "run_manifest_sha256": manifest_hash,
                "checkpoint_sha256": checkpoints, "physical_bounds": [-.0025, .0025],
                "risk_multiplier": 3},
                "selected_start_index": 0, "su2_calls_during_search": 0, "records": records}
            path = risk_root / f"x{scale}/{arm}/search.json"
            _write_json(path, search)
            frozen["searches"][str(scale)][arm] = {"search_sha256": plot_results._sha256(path)}
            searches[(scale, arm)] = search
    freeze_path = risk_root / "frozen_searches.json"
    _write_json(freeze_path, frozen)
    plan = {"global_freeze_sha256": plot_results._sha256(freeze_path),
            "searches": frozen["searches"], "manifest_sha256": manifest_hash,
            "assets_sha256": assets, "physical_bound": .0025, "physical_margin_tolerance": 1e-4,
            "selection": "minimum (true SU2 drag,start_index) among all quality-passing physically feasible endpoints"}
    plan_path = selection_root / "plan.json"
    _write_json(plan_path, plan)
    report = {"status": "complete", "candidate_count": 96, "group_count": 12,
              "plan_sha256": plot_results._sha256(plan_path), "groups": {}}
    for scale in plot_results.SCALES:
        report["groups"][str(scale)] = {}
        for method_index, arm in enumerate(("output", "diol", "diol_dt")):
            search_hash = frozen["searches"][str(scale)][arm]["search_sha256"]
            candidates = []
            for record in searches[(scale, arm)]["records"]:
                index = record["start_index"]
                infeasible = (scale == 1 and arm == "diol") or (no_feasible_x8 and scale == 8)
                coefficients = {"drag": .014 - method_index * .001 + abs(index - 2) * .001,
                                "lift": .30 if infeasible else .35, "moment_z": .024,
                                "residual_log10": -9., "iterations": 100}
                su2 = _su2_values(coefficients, .12)
                fingerprint = {"scale": scale, "arm": arm, "start_index": index,
                               "plan_sha256": report["plan_sha256"], "source_search_sha256": search_hash,
                               "physical_design_variables": record["physical_design_variables"]}
                raw = selection_root / f"x{scale}/{arm}/start_{index:02d}/raw/attempt_000"
                _write_optimization_endpoint(raw, np.asarray(record["physical_design_variables"]), coefficients)
                _write_json(raw / "candidate_input.json", fingerprint)
                candidate = {**record, "fingerprint": fingerprint, "verification_status": "verified",
                             "su2": su2, "raw_path": raw.relative_to(selection_root).as_posix(),
                             "evidence": {path.relative_to(selection_root).as_posix(): plot_results._sha256(path)
                                          for path in raw.iterdir()}}
                candidate["result_sha256"] = _digest(candidate)
                _write_json(raw.parent.parent / "result.json", candidate)
                candidates.append(candidate)
            report["groups"][str(scale)][arm] = _group_result(selection_root, scale, arm, candidates, search_hash)
    _write_json(selection_root / "selection_report.json", report)
    evaluation_path = tmp_path / "ensemble_metrics.json"
    _write_json(evaluation_path, evaluation)
    reference = _optimization_reference_inputs(tmp_path, config_path, assets)
    return (evaluation_path, risk_root, selection_root, config_path,
            {"asset": asset, "test_path": test_path, "baseline": baseline,
             "report": report, "reference": reference})


def _optimization_reference_inputs(tmp_path: Path, config_path: Path, assets: dict) -> Path:
    """An independent direct-SU2 search, whose best design is not a neural candidate."""
    from script.NACA.verify_all_candidates import _su2_values

    root = tmp_path / "reference_su2_8starts"
    config = json.loads(config_path.read_text())
    # Direct optimization is independent of training; match physics, not training metadata.
    config["training_neighbors_without_base"] = {"enabled": False}
    source_config = root / "source_config.input.json"
    _write_json(source_config, config)
    starts = [[0.] * 38] + [[index * .0001] * 38 for index in range(1, 8)]
    plan = {
        "schema_version": 1, "kind": "direct_su2_reference_not_fno_risk_optimization",
        "source": {"config_sha256": plot_results._sha256(source_config),
                   "assets_sha256": assets},
        "objective": "minimize deterministic SU2 CD",
        "constraints": config["optimization"]["constraints"],
        "physical_bounds": [[-.0025, .0025], [-.005, .005]],
        "shared_physical_starts": starts,
        "selection": "minimum independently quality-checked, physically feasible SU2 CD per box; no replacement by FNO or test set",
        "feasibility_tolerance": 1e-4,
        "solver_fidelity": {
            "iterations": 500, "residual_limit_log10": -8.,
            "dataset_overrides_except_OUTPUT_FILES": config["su2"]["dataset_only_overrides"],
            "restart_output_retained_for_adjoint": True},
    }
    _write_json(root / "reference_plan.json", plan)
    plan_hash = plot_results._sha256(root / "reference_plan.json")
    results = []
    for index in range(8):
        directory = root / "box_0.0025" / f"start_{index:02d}"
        design = np.full(38, .0005 + (index - 3) * .00001)
        optimizer = {
            "plan_sha256": plan_hash, "physical_bound": .0025,
            "initial_physical_design_variables": starts[index],
            "physical_design_variables": design.tolist(),
            "optimizer": {"success": True},
        }
        _write_json(directory / "optimizer.json", optimizer)
        coefficients = {"drag": .011 + abs(index - 3) * .001, "lift": .35,
                        "moment_z": .024, "residual_log10": -9., "iterations": 100}
        raw = directory / "verification/attempt_000"
        _write_optimization_endpoint(raw, design, coefficients)
        result = {
            **optimizer, "start_index": index,
            "optimizer_sha256": plot_results._sha256(directory / "optimizer.json"),
            "verification_status": "verified", "raw_path": raw.relative_to(root).as_posix(),
            "su2": _su2_values(coefficients, .12),
        }
        _write_json(directory / "result.json", result)
        results.append(result)
    best = {
        "plan_sha256": plan_hash, "physical_bounds": [-.0025, .0025],
        "start_index": 3, "physical_design_variables": results[3]["physical_design_variables"],
        "su2": results[3]["su2"], "no_feasible_design": False,
        "selection": "lowest quality-passing physically feasible SU2 CD among eight starts",
        "result_sha256": plot_results._sha256(root / "box_0.0025/start_03/result.json"),
    }
    _write_json(root / "box_0.0025/best_design.json", best)
    bindings = [{"start_index": index, "result_sha256": plot_results._sha256(
        root / f"box_0.0025/start_{index:02d}/result.json")} for index in range(8)]
    _write_json(root / "box_0.0025/progress.json", {
        "plan_sha256": plan_hash, "completed_starts": 8, "results": bindings,
    })
    _write_json(root / "reference_report.json", {
        "plan_sha256": plan_hash, "global_optimum_claimed": False,
        "boxes": {"box_0.0025": {
            "bounds": [-.0025, .0025], "best": best,
            "best_design_sha256": plot_results._sha256(root / "box_0.0025/best_design.json"),
            "results": bindings,
        }},
    })
    return root


def _fake_optimization_runner(monkeypatch, asset):
    class FakeRunner:
        calls = []

        def __init__(self, config, workspace):
            assert config["su2"]["dataset_only_overrides"]["OUTPUT_FILES"] == "(SURFACE_CSV, PARAVIEW_ASCII)"
            assert config["su2"]["cleanup_successful_endpoint_meshes"] is False
            self.template_path = self.mesh_path = self.su2_def = self.su2_cfd = asset

        def run(self, amplitudes, directory):
            design = np.asarray(amplitudes)
            label = directory.parent.name
            expected = {"SU2": (.0005, .011), "DIOL-DT": (.002, .012)}
            amplitude, drag = expected[label]
            np.testing.assert_allclose(design, np.full(38, amplitude))
            self.calls.append((design.copy(), directory))
            coefficients = {"drag": drag, "lift": .35, "moment_z": .024}
            _write_optimization_endpoint(directory, design, coefficients)
            _write_small_pressure_vtk(directory / "flow.vtk", offset=100 * design[0])
            geometry, cp = _optimization_geometry_and_cp(design)
            return SimpleNamespace(geometry=geometry, pressure=cp, **coefficients)

    monkeypatch.setattr(plot_results, "SU2EndpointRunner", FakeRunner)
    return FakeRunner


@pytest.mark.parametrize("full_reference_report", [False, True], ids=["small_box_only", "full_report"])
def test_optimization_uses_direct_su2_and_true_diol_winners(
    tmp_path, monkeypatch, full_reference_report,
):
    evaluation, risk, selection, config, fixture = _optimization_inputs(tmp_path)
    reference_report = fixture["reference"] / "reference_report.json"
    if not full_reference_report:
        reference_report.unlink()
    runner = _fake_optimization_runner(monkeypatch, fixture["asset"])
    captured = []
    original = plot_results.plt.subplots

    def capture(*args, **kwargs):
        figure, axes = original(*args, **kwargs)
        captured.append(axes)
        return figure, axes

    monkeypatch.setattr(plot_results.plt, "subplots", capture)
    outputs = plot_results.optimization(evaluation, risk, selection, config, tmp_path / "figures",
                                        reference_root=fixture["reference"])
    arm, source_label, amplitude = "diol_dt", "DIOL-DT", .002
    assert not list(risk.rglob("verification.json"))
    assert [path.parent.name for _, path in runner.calls] == ["SU2", source_label]
    axes = captured[0]
    assert axes.shape == (2, 2)
    assert axes[0, 0].get_legend_handles_labels()[1] == ["NACA0012", "SU2", "DIOL-FNO"]
    assert axes[0, 1].get_legend_handles_labels()[1] == ["SU2", "DIOL-FNO"]
    assert [a.get_title() for a in axes[1]] == ["(c) Pressure: SU2", "(d) Pressure: DIOL-FNO"]
    np.testing.assert_allclose([a.collections[0].get_clim() for a in axes[1]],
                               [(0.95, 1.2 + 100 * amplitude)] * 2)
    direct_geometry, direct_cp = _optimization_geometry_and_cp(np.full(38, .0005))
    np.testing.assert_allclose(axes[0, 0].lines[2].get_ydata(), direct_geometry[0])
    np.testing.assert_allclose(axes[0, 1].lines[0].get_ydata(), direct_cp[0])
    diol_geometry, diol_cp = _optimization_geometry_and_cp(np.full(38, amplitude))
    np.testing.assert_allclose(axes[0, 0].lines[4].get_ydata(), diol_geometry[0])
    np.testing.assert_allclose(axes[0, 1].lines[2].get_ydata(), diol_cp[0])
    np.testing.assert_allclose(axes[1, 1].collections[0].get_array(),
                               np.array([1., 1.1, .9, 1.2]) + 100 * amplitude)
    metadata = json.loads(outputs["metadata"].read_text())
    assert reference_report.is_file() is full_reference_report
    assert "reference_report_sha256" not in metadata["source_sha256"]
    assert metadata["source_sha256"]["reference_small_box_progress_sha256"] == plot_results._sha256(
        fixture["reference"] / "box_0.0025/progress.json")
    assert metadata["layout"] == "2x2"
    assert metadata["displayed_methods"] == ["su2", arm]
    assert [c["label"] for c in metadata["cases"]] == ["SU2", source_label]
    assert [c["start_index"] for c in metadata["cases"]] == [3, 2]
    np.testing.assert_allclose(metadata["cases"][0]["physical_design_variables"], [.0005] * 38)
    np.testing.assert_allclose(metadata["cases"][1]["physical_design_variables"], [amplitude] * 38)
    assert "selection_report_sha256" in metadata["source_sha256"]
    assert outputs["png"].read_bytes().startswith(b"\x89PNG")
    assert outputs["svg"].is_file()
    for extension in ("png", "svg", "json"):
        key = "metadata" if extension == "json" else extension
        assert outputs[key].name == f"NACA_optimization.{extension}"
    assert outputs["displayed_csv"].name == "NACA_optimization_displayed_metrics.csv"
    assert outputs["csv"].name == "NACA_optimization_metrics.csv"
    with outputs["csv"].open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert rows[1]["verification_status"] == "no_feasible_candidate"
    assert rows[1]["su2_cd"] == ""
    assert rows[-1]["selected_start_index"] == "2"
    assert float(rows[-1]["predicted_cd"]) == pytest.approx(.016)
    assert float(rows[-1]["su2_cd"]) == pytest.approx(.012)
    with outputs["displayed_csv"].open(newline="") as stream:
        displayed = list(csv.DictReader(stream))
    assert [row["method"] for row in displayed] == ["SU2", source_label]
    assert displayed[0]["scale"] == displayed[0]["sample_size"] == ""
    assert displayed[1]["scale"] == "8" and displayed[1]["sample_size"] == "24576"
    assert float(displayed[0]["drag"]) == pytest.approx(.011)
    assert float(displayed[1]["drag"]) == pytest.approx(.012)


def test_optimization_reuses_pressure_cache_when_full_reference_report_appears(tmp_path, monkeypatch):
    evaluation, risk, selection, config, fixture = _optimization_inputs(tmp_path)
    runner = _fake_optimization_runner(monkeypatch, fixture["asset"])
    reference_report = fixture["reference"] / "reference_report.json"
    full_report_bytes = reference_report.read_bytes()
    reference_report.unlink()
    args = evaluation, risk, selection, config, tmp_path / "figures"
    first = plot_results.optimization(*args, reference_root=fixture["reference"])
    metadata = first["metadata"].read_text()
    assert [path.parent.name for _, path in runner.calls] == ["SU2", "DIOL-DT"]
    reference_report.write_bytes(full_report_bytes)
    second = plot_results.optimization(*args, reference_root=fixture["reference"])
    assert len(runner.calls) == 2
    assert second["metadata"].read_text() == metadata


@pytest.mark.parametrize("changed", [
    "missing_progress", "incomplete_starts", "missing_binding", "duplicate_start",
    "wrong_plan", "changed_result", "missing_result", "missing_best",
])
def test_optimization_rejects_incomplete_or_changed_small_box_without_full_report(
    tmp_path, monkeypatch, changed,
):
    evaluation, risk, selection, config, fixture = _optimization_inputs(tmp_path)
    runner = _fake_optimization_runner(monkeypatch, fixture["asset"])
    reference = fixture["reference"]
    (reference / "reference_report.json").unlink()
    progress_path = reference / "box_0.0025/progress.json"
    progress = json.loads(progress_path.read_text())
    if changed == "missing_progress":
        progress_path.unlink()
    elif changed == "missing_best":
        (reference / "box_0.0025/best_design.json").unlink()
    elif changed in ("changed_result", "missing_result"):
        result = reference / "box_0.0025/start_00/result.json"
        if changed == "missing_result":
            result.unlink()
        else:
            result.write_bytes(result.read_bytes() + b"\n")
    else:
        if changed == "incomplete_starts":
            progress["completed_starts"] = 7
        elif changed == "missing_binding":
            progress["results"].pop()
        elif changed == "duplicate_start":
            progress["results"][-1]["start_index"] = 6
        elif changed == "wrong_plan":
            progress["plan_sha256"] = "different"
        _write_json(progress_path, progress)
    with pytest.raises((ValueError, FileNotFoundError)):
        plot_results.optimization(evaluation, risk, selection, config, tmp_path / "figures",
                                  reference_root=reference)
    assert not runner.calls
    assert not (tmp_path / "figures").exists()


@pytest.mark.parametrize("changed", ["plan", "bounds", "best_hash", "best", "result_hash"])
def test_optimization_reference_rejects_conflicting_optional_full_report(tmp_path, changed):
    _, _, _, config, fixture = _optimization_inputs(tmp_path)
    reference = fixture["reference"]
    path = reference / "reference_report.json"
    report = json.loads(path.read_text())
    box = report["boxes"]["box_0.0025"]
    if changed == "plan":
        report["plan_sha256"] = "different"
    elif changed == "bounds":
        box["bounds"] = [-.005, .005]
    elif changed == "best_hash":
        box["best_design_sha256"] = "different"
    elif changed == "best":
        box["best"]["start_index"] = 0
    else:
        box["results"][0]["result_sha256"] = "different"
    _write_json(path, report)
    with pytest.raises(ValueError):
        plot_results._optimization_reference_case(reference, config)


@pytest.mark.parametrize("changed", ["search", "raw", "test", "config", "evaluation", "manifest", "report"])
def test_optimization_rejects_changed_evidence_before_solver(tmp_path, monkeypatch, changed):
    evaluation, risk, selection, config, fixture = _optimization_inputs(tmp_path)
    runner = _fake_optimization_runner(monkeypatch, fixture["asset"])
    paths = {"search": risk / "x8/output/search.json",
             "raw": selection / "x8/output/start_02/raw/attempt_000/endpoint.npz",
             "test": fixture["test_path"], "config": config, "evaluation": evaluation,
             "manifest": tmp_path / "manifest.json", "report": selection / "selection_report.json"}
    path = paths[changed]
    if changed in ("raw", "test"):
        path.write_bytes(path.read_bytes() + b"changed")
    else:
        doc = json.loads(path.read_text())
        if changed == "evaluation":
            doc["test_sha256"] = "different"
        elif changed == "report":
            doc["groups"]["8"]["output"]["selected_start_index"] = 0
        elif changed == "manifest":
            doc["base_forward_solves"] = 8192
        else:
            doc["changed"] = True
        _write_json(path, doc)
    with pytest.raises(ValueError):
        plot_results.optimization(evaluation, risk, selection, config, tmp_path / "figures",
                                  reference_root=fixture["reference"])
    assert not runner.calls
    assert not (tmp_path / "figures").exists()


def test_optimization_all_infeasible_x8_retains_missing_status(tmp_path, monkeypatch):
    evaluation, risk, selection, config, fixture = _optimization_inputs(tmp_path, no_feasible_x8=True)
    runner = _fake_optimization_runner(monkeypatch, fixture["asset"])
    outputs = plot_results.optimization(evaluation, risk, selection, config, tmp_path / "figures",
                                        reference_root=fixture["reference"])
    assert [path.parent.name for _, path in runner.calls] == ["SU2"]
    metadata = json.loads(outputs["metadata"].read_text())
    assert [case["label"] for case in metadata["cases"]] == ["SU2"]
    assert set(metadata["selected_groups"].values()) == {"no_feasible_candidate"}


def test_optimization_cli_routes_all_paths(tmp_path, monkeypatch, capsys):
    requested = [tmp_path / name for name in (
        "evaluation.json", "searches", "selection", "config.json", "figures", "test.npz", "reference")]
    called = []
    monkeypatch.setattr(plot_results, "optimization",
                        lambda *paths, **kwargs: called.append((paths, kwargs)) or {"png": tmp_path / "figure.png"})
    monkeypatch.setattr(sys, "argv", [
        "plot_results", "--optimization", "--evaluation", str(requested[0]),
        "--optimization-root", str(requested[1]), "--selection-root", str(requested[2]),
        "--su2-config", str(requested[3]), "--output-dir", str(requested[4]),
        "--test-npz", str(requested[5]), "--reference-root", str(requested[6])])
    plot_results.main()
    assert called == [(tuple(requested), {"linearization_point": "transported_chord"})]
    assert "png:" in capsys.readouterr().out


@pytest.mark.parametrize("changed", ["wrong_box", "nonminimum_winner", "raw_coefficients", "flow_physics"])
def test_optimization_reference_rejects_incompatible_or_wrong_best(tmp_path, changed):
    _, _, _, config, fixture = _optimization_inputs(tmp_path)
    reference = fixture["reference"]
    if changed in ("wrong_box", "nonminimum_winner"):
        best_path = reference / "box_0.0025/best_design.json"
        report_path = reference / "reference_report.json"
        best = json.loads(best_path.read_text())
        report = json.loads(report_path.read_text())
        if changed == "wrong_box":
            best["physical_bounds"] = [-.005, .005]
            report["boxes"]["box_0.0025"]["bounds"] = [-.005, .005]
        else:
            result_path = reference / "box_0.0025/start_00/result.json"
            result = json.loads(result_path.read_text())
            best.update({key: result[key] for key in ("start_index", "physical_design_variables", "su2")})
            best["result_sha256"] = plot_results._sha256(result_path)
        _write_json(best_path, best)
        report["boxes"]["box_0.0025"].update({
            "best": best, "best_design_sha256": plot_results._sha256(best_path)})
        _write_json(report_path, report)
    elif changed == "raw_coefficients":
        path = reference / "box_0.0025/start_03/verification/attempt_000/summary.json"
        summary = json.loads(path.read_text())
        summary["drag"] += .01
        _write_json(path, summary)
    else:
        source = json.loads(config.read_text())
        source["su2"]["mach"] = .7
        _write_json(config, source)
    with pytest.raises(ValueError):
        plot_results._optimization_reference_case(reference, config)


def test_render_plots_exports_current_true_selection(tmp_path):
    evaluation, risk, selection, config, fixture = _optimization_inputs(tmp_path)
    document = json.loads(evaluation.read_text())
    for scale in plot_results.SCALES:
        for arm in plot_results.METHODS:
            document["groups"][str(scale)][arm].update({
                "scale": scale, "arm": arm, "labels": 3072 * scale,
                "test_metrics": {key: .01 for key in plot_results.METRICS.values()},
                "test_member_prediction_std": {key: .001 for key in plot_results.PREDICTION_STD_METRICS.values()},
            })
    _write_json(evaluation, document)
    paths = plot_results.render_plots(evaluation, risk, tmp_path / "figures", selection, data_root=config.parent)
    with paths["risk_csv"].open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert all(row["verification_status"] != "not_run" for row in rows)
    assert rows[-1]["selected_start_index"] == "2"
    assert float(rows[-1]["su2_drag"]) == pytest.approx(.012)
    assert float(rows[-1]["surrogate_mean_drag"]) == pytest.approx(.016)


def _current_plot_inputs(tmp_path):
    evaluation, risk, selection, _, fixture = _optimization_inputs(tmp_path)
    document = json.loads(evaluation.read_text())
    for scale in plot_results.SCALES:
        for arm in plot_results.METHODS:
            document["groups"][str(scale)][arm].update({
                "scale": scale, "arm": arm, "labels": 3072 * scale,
                "test_metrics": {key: .01 for key in plot_results.METRICS.values()},
                "test_member_prediction_std": {key: .001 for key in plot_results.PREDICTION_STD_METRICS.values()},
            })
    _write_json(evaluation, document)
    return evaluation, risk, selection, fixture


@pytest.mark.parametrize("changed", ("search", "evaluation", "missing_selection"))
def test_render_plots_authenticates_current_inputs_before_writing(tmp_path, changed):
    evaluation, risk, selection, _ = _current_plot_inputs(tmp_path)
    if changed == "search":
        path = risk / "x8/output/search.json"
        data = json.loads(path.read_text())
        data["records"][0]["surrogate"]["mean_drag"] = -99
        _write_json(path, data)
        message = "differs from frozen search"
    elif changed == "evaluation":
        data = json.loads(evaluation.read_text())
        data["groups"]["2"]["diol"]["member_checkpoint_sha256"][0] = "changed"
        _write_json(evaluation, data)
        message = "different experiment inputs"
    else:
        selection = tmp_path / "missing_selection"
        message = "requires selection_all_candidates"
    output = tmp_path / "figures"
    with pytest.raises(ValueError, match=message):
        plot_results.render_plots(evaluation, risk, output, selection, data_root=risk.parent)
    assert not output.exists()


def test_current_metrics_distinguish_strict_margin_from_solver_tolerance(tmp_path):
    _, _, _, fixture = _current_plot_inputs(tmp_path)
    report = fixture["report"]
    su2 = report["groups"]["4"]["output"]["selected_candidate"]["su2"]
    su2.update(feasible=True, maximum_thickness=.11999989,
               margins={"lift": .001, "moment_z": .03, "maximum_thickness": -1.1e-7})
    rows = plot_results._optimization_metrics_rows(report)
    row = next(row for row in rows if row["scale"] == 4 and row["training"] == "output")
    assert row["su2_feasible"] is True
    assert row["su2_strict_feasible"] is False


def test_summary_curves_and_drag_bars_show_dt_only(tmp_path, monkeypatch):
    values = {"output": 2., "diol": 9., "diol_dt": 1.}
    rows = {(scale, arm): {"error": val, "su2_drag": val / 1000, "su2_feasible": True,
                           "verification_status": "verified", "surrogate_mean_drag": val / 1000,
                           "surrogate_std_drag": 0.00005}
            for scale in plot_results.SCALES for arm, val in values.items()}
    fig, axis = plot_results.plt.subplots()
    try:
        plot_results._line_panel(axis, rows, "error", "JVP")
        assert axis.get_legend_handles_labels()[1] == ["FNO", "DIOL-FNO"]
        np.testing.assert_allclose(axis.lines[1].get_ydata(), 1.)
    finally:
        plot_results.plt.close(fig)
    original = plot_results.plt.subplots
    captured = []
    def capture(*args, **kwargs):
        figure, axes = original(*args, **kwargs)
        captured.append(axes)
        return figure, axes
    monkeypatch.setattr(plot_results.plt, "subplots", capture)
    plot_results._plot_risk(rows, tmp_path / "risk.png")
    left, right = captured[0]
    for panel in (left, right):
        assert panel.get_legend_handles_labels()[1] == ["FNO", "DIOL-FNO"]
    np.testing.assert_allclose([bar.get_height() for bar in left.patches], [2.] * 4 + [1.] * 4)


def test_paper_export_requires_both_displayed_methods_at_every_scale(tmp_path):
    evaluation, training, test = _test_error_inputs(tmp_path)
    document = json.loads(evaluation.read_text())
    document["paper_only"] = True
    for groups in document["groups"].values():
        del groups["diol"]
    _write_json(evaluation, document)
    rows = plot_results._test_error_rows(evaluation, training, test)
    assert len(rows) == 24
    assert {row["training"] for row in rows} == {"output", "diol_dt"}
    del document["groups"]["4"]["diol_dt"]
    _write_json(evaluation, document)
    with pytest.raises(ValueError, match="Incomplete or mixed"):
        plot_results._test_error_rows(evaluation, training, test)


def test_paper_export_is_not_accepted_as_a_full_optimization(tmp_path):
    evaluation, risk, selection, config, fixture = _optimization_inputs(tmp_path)
    for path in (evaluation, selection / "selection_report.json"):
        document = json.loads(path.read_text())
        document["paper_only"] = True
        for groups in document["groups"].values():
            del groups["diol"]
        if path != evaluation:
            document.update(group_count=8, candidate_count=64)
        _write_json(path, document)
    with pytest.raises(ValueError, match="96-endpoint"):
        plot_results.load_report(selection)
    _, _, _, report = plot_results._optimization_cases(
        evaluation, risk, selection, config, fixture["test_path"])
    rows = plot_results._optimization_metrics_rows(report)
    assert len(rows) == 8
    assert {row["training"] for row in rows} == {"output", "diol_dt"}


@pytest.mark.parametrize("flags, function, output_index", [
    (["--test-error"], "test_error", 3), (["--optimization"], "optimization", 4),
    ([], "render_plots", 2),
])
def test_standalone_paper_plot_uses_shared_figure_directory_and_prefers_current_run(
    tmp_path, monkeypatch, flags, function, output_index,
):
    calls = []
    paper = tmp_path / "pipeline" / "paper" / "ensemble_metrics.json"
    _write_json(paper, {"paper_only": True})
    monkeypatch.setattr(plot_results, function, lambda *args, **kwargs: calls.append(args) or {})
    monkeypatch.setattr(sys, "argv", ["plot_results", *flags, "--data-root", str(tmp_path)])
    plot_results.main()
    assert calls[-1][0] == paper
    assert calls[-1][output_index] == tmp_path / "figures"
    current = tmp_path / "ensemble_metrics.json"
    implicit = sys.argv
    monkeypatch.setattr(sys, "argv", implicit + ["--linearization-point", "transported_chord"])
    plot_results.main()
    assert calls[-1][0] == current
    monkeypatch.setattr(sys, "argv", implicit)
    _write_json(current, {})
    plot_results.main()
    assert calls[-1][0] == current
