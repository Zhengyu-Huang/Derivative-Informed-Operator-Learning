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


def test_default_figures_path_is_sibling_of_run_data_directory() -> None:
    assert plot_results.DEFAULT_OUTPUT == plot_results.RUN_ROOT.parent / "figures"
    assert (plot_results.DEFAULT_OPTIMIZATION_ROOT
            == plot_results.RUN_ROOT / "optimization_risk_8starts_3sigma")


def _write_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def _inputs(tmp_path: Path, test_hash: str = "t" * 64) -> tuple[Path, Path]:
    evaluation_path = tmp_path / "ensemble_metrics.json"
    risk_root = tmp_path / "optimization_risk"
    evaluation = {"schema_version": 1, "test_sha256": test_hash, "groups": {}}
    frozen = {"schema_version": 1, "strategy": "mean_std", "searches": {}}
    for scale in plot_results.SCALES:
        evaluation["groups"][str(scale)] = {}
        frozen["searches"][str(scale)] = {}
        for arm in plot_results.METHODS:
            member_hashes = [f"{index + 1:x}" * 64 for index in range(5)]
            evaluation["groups"][str(scale)][arm] = {
                "scale": scale, "arm": arm, "labels": 3072 * scale,
                "test_sha256": test_hash,
                "member_checkpoint_sha256": member_hashes,
                "test_metrics": {
                    key: 0.01 * (index + 1)
                    for index, key in enumerate(plot_results.METRICS.values())
                },
                "test_member_prediction_std": {
                    key: 0.001 * (index + 1)
                    for index, key in enumerate(plot_results.PREDICTION_STD_METRICS.values())
                },
            }
            no_candidate = scale == 1 and arm == "diol"
            mean = 0.001 + 0.0001 * scale
            candidate = None if no_candidate else {
                "start_index": 0,
                "physical_design_variables": [0.0] * 38,
            }
            record = None if no_candidate else {
                **candidate,
                "surrogate": {"mean_drag": mean, "std_drag": 0.00003,
                              "robust_drag": mean + 0.00006},
            }
            search = {
                "fingerprint": {
                    "scale": scale, "arm": arm,
                    "checkpoint_sha256": member_hashes,
                    "heldout_sha256": {"test": test_hash},
                },
                "strategy": "mean_std", "su2_calls_during_search": 0,
                "selected_start_index": None if no_candidate else 0,
                "records": [] if no_candidate else [record],
            }
            directory = risk_root / f"x{scale}" / arm
            search_path = directory / "search.json"
            _write_json(search_path, search)
            frozen["searches"][str(scale)][arm] = {
                "search_sha256": plot_results._sha256(search_path),
                "selected_candidate": candidate,
            }
    _write_json(evaluation_path, evaluation)
    freeze_path = risk_root / "frozen_searches.json"
    _write_json(freeze_path, frozen)
    freeze_hash = plot_results._sha256(freeze_path)
    for scale in plot_results.SCALES:
        for arm in plot_results.METHODS:
            if scale == 4 and arm == "diol":
                continue  # Search completed; SU2 verification has not run.
            group = frozen["searches"][str(scale)][arm]
            if group["selected_candidate"] is None:
                result = {"verification_status": "no_surrogate_feasible_candidate",
                          "start_index": None, "su2": None}
            elif scale == 2 and arm == "output":
                result = {"verification_status": "quality_failed", "start_index": 0,
                          "su2": {"quality_pass": False, "drag": None, "lift": None,
                                  "moment_z": None, "maximum_thickness": None,
                                  "feasible": None}}
            else:
                result = {"verification_status": "verified", "start_index": 0,
                          "su2": {"quality_pass": True, "drag": 0.0015,
                                  "lift": 0.33, "moment_z": 0.02,
                                  "maximum_thickness": 0.12,
                                  "feasible": not (scale == 8 and arm == "output")}}
            _write_json(risk_root / f"x{scale}" / arm / "verification.json", {
                "global_freeze_sha256": freeze_hash,
                "frozen_search_sha256": group["search_sha256"],
                "selected_by_fno": group["selected_candidate"],
                "su2_used_to_select_candidate": False,
                "verification_assets_sha256": {"mesh": "m" * 64},
                "result": result,
            })
    return evaluation_path, risk_root


def test_plot_exports_fresh_risk_and_handles_missing_su2(tmp_path: Path) -> None:
    evaluation, risk_root = _inputs(tmp_path)
    paths = plot_results.render_plots(evaluation, risk_root, tmp_path / "figures")
    assert set(paths) == {
        "accuracy_csv", "risk_csv", "cp_plot", "jvp_plot", "drag_plot", "lift_plot", "risk_plot",
    }
    assert all(path.is_file() for path in paths.values())
    for name in ("cp_plot", "jvp_plot", "drag_plot", "lift_plot", "risk_plot"):
        assert paths[name].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with paths["risk_csv"].open(newline="", encoding="utf-8") as stream:
        risk_rows = list(csv.DictReader(stream))
    assert len(risk_rows) == 8
    assert [row["training"] for row in risk_rows[:2]] == ["diol", "output"]
    assert risk_rows[0]["verification_status"] == "no_surrogate_feasible_candidate"
    assert risk_rows[0]["selected_start_index"] == ""
    assert risk_rows[0]["su2_drag"] == ""
    assert risk_rows[3]["verification_status"] == "quality_failed"
    assert risk_rows[3]["su2_drag"] == ""
    assert risk_rows[4]["verification_status"] == "not_run"
    assert risk_rows[7]["su2_feasible"] == "False"
    with paths["accuracy_csv"].open(newline="", encoding="utf-8") as stream:
        accuracy_rows = list(csv.DictReader(stream))
    assert len(accuracy_rows) == 8
    assert float(accuracy_rows[0]["cp_l1_percent"]) == pytest.approx(1.0)
    assert float(accuracy_rows[0]["cp_prediction_std_percent"]) == pytest.approx(0.1)


def test_plot_rejects_changed_frozen_search_before_writing(tmp_path: Path) -> None:
    evaluation, risk_root = _inputs(tmp_path)
    changed = risk_root / "x8/output/search.json"
    search = json.loads(changed.read_text(encoding="utf-8"))
    search["records"][0]["surrogate"]["mean_drag"] = -99
    _write_json(changed, search)
    output = tmp_path / "figures"
    with pytest.raises(ValueError, match="Frozen search hash differs"):
        plot_results.render_plots(evaluation, risk_root, output)
    assert not output.exists()


def test_plot_accepts_completed_global_verification(tmp_path: Path) -> None:
    evaluation, risk_root = _inputs(tmp_path)
    frozen = json.loads((risk_root / "frozen_searches.json").read_text(encoding="utf-8"))
    missing_group = frozen["searches"]["4"]["diol"]
    _write_json(risk_root / "x4/diol/verification.json", {
        "global_freeze_sha256": plot_results._sha256(risk_root / "frozen_searches.json"),
        "frozen_search_sha256": missing_group["search_sha256"],
        "selected_by_fno": missing_group["selected_candidate"],
        "su2_used_to_select_candidate": False,
        "verification_assets_sha256": {"mesh": "m" * 64},
        "result": {"verification_status": "verified", "start_index": 0,
                   "su2": {"quality_pass": True, "drag": 0.0015, "lift": 0.33,
                           "moment_z": 0.02, "maximum_thickness": 0.12,
                           "feasible": True}},
    })
    summary = {
        "global_freeze_sha256": plot_results._sha256(risk_root / "frozen_searches.json"),
        "verification_assets_sha256": {"mesh": "m" * 64},
        "groups": {},
    }
    for scale in plot_results.SCALES:
        summary["groups"][str(scale)] = {}
        for arm in plot_results.METHODS:
            path = risk_root / f"x{scale}" / arm / "verification.json"
            verification = json.loads(path.read_text(encoding="utf-8"))
            summary["groups"][str(scale)][arm] = {
                "verification_sha256": plot_results._sha256(path),
                "result": verification["result"],
            }
    _write_json(risk_root / "verification.json", summary)
    paths = plot_results.render_plots(evaluation, risk_root, tmp_path / "figures")
    assert paths["risk_plot"].is_file()


def test_plot_marks_strict_thickness_violation_despite_solver_tolerance(
    tmp_path: Path,
) -> None:
    evaluation, risk_root = _inputs(tmp_path)
    path = risk_root / "x4/output/verification.json"
    verification = json.loads(path.read_text(encoding="utf-8"))
    verification["result"]["su2"].update({
        "feasible": True,
        "maximum_thickness": 0.11999989,
        "margins": {"lift": 0.001, "moment_z": 0.03,
                    "maximum_thickness": -1.1e-7},
    })
    _write_json(path, verification)
    rows = plot_results._risk_rows(risk_root, evaluation)
    row = next(row for row in rows if row["scale"] == 4 and row["training"] == "output")
    assert row["su2_feasible"] is True
    assert row["su2_strict_feasible"] is False


def test_plot_rejects_evaluation_from_other_models(tmp_path: Path) -> None:
    evaluation, risk_root = _inputs(tmp_path)
    document = json.loads(evaluation.read_text(encoding="utf-8"))
    document["groups"]["2"]["diol"]["member_checkpoint_sha256"][0] = "0" * 64
    _write_json(evaluation, document)
    with pytest.raises(ValueError, match="different inputs"):
        plot_results.render_plots(evaluation, risk_root, tmp_path / "figures")


def test_risk_figure_can_show_no_selected_candidates(tmp_path: Path) -> None:
    rows = {(scale, arm): {"verification_status": "no_surrogate_feasible_candidate",
                           "su2_drag": None, "surrogate_mean_drag": None,
                           "surrogate_std_drag": None}
            for scale in plot_results.SCALES for arm in plot_results.METHODS}
    output = tmp_path / "empty_risk.png"
    plot_results._plot_risk(rows, output)
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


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
                _write_json(directory / "metrics.json", {
                    "method": arm, "seed": seed,
                    "checkpoint_sha256": digest, "data_sha256": {"test": test_hash},
                    **{key: 0.01 * (index + 1)
                       for _, key in plot_results.TEST_ERROR_METRICS},
                })
            evaluation["groups"][str(scale)][arm] = {
                "scale": scale, "arm": arm, "labels": 3072 * scale,
                "test_sha256": test_hash, "member_checkpoint_sha256": hashes,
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
    assert left_labels == ["FNO (Cp)", "FNO (Cd)",
                           "DIOL-FNO (Cp)", "DIOL-FNO (Cd)"]
    assert right_labels == ["FNO", "DIOL-FNO"]
    for handles, labels in ((left_handles, left_labels),
                            (right_handles, right_labels)):
        for handle, label in zip(handles, labels):
            line = handle.lines[0]
            assert line.get_color() == ("#d62728" if label.startswith("FNO")
                                        else "#1f77b4")
            assert line.get_marker() == "o"
            assert line.get_linestyle() == ("--" if label.endswith("(Cd)") else "-")
    assert paths["test_error_plot"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with paths["test_error_statistics"].open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(plot_results.SCALES) * len(plot_results.METHODS) * 3
    assert {row["metric"] for row in rows} == {"cp_l1", "cd", "jvp_l1"}
    cp = next(row for row in rows if row["scale"] == "1" and row["training"] == "diol"
              and row["metric"] == "cp_l1")
    assert float(cp["mean_percent"]) == pytest.approx(3.0)
    assert float(cp["sample_variance_percentage_points_squared"]) == pytest.approx(2.5)
    assert float(cp["sample_std_percentage_points"]) == pytest.approx(np.sqrt(2.5))


def test_log_test_error_rejects_nonpositive_lower_error_bar(tmp_path: Path) -> None:
    rows = [
        {"scale": scale, "training": arm, "metric": name, "labels": 3072 * scale,
         "mean_percent": 2.0, "sample_std_percentage_points": 0.1}
        for scale in plot_results.SCALES for arm in plot_results.METHODS
        for name, _ in plot_results.TEST_ERROR_METRICS
    ]
    rows[0]["sample_std_percentage_points"] = 2.0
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


def _optimization_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path, dict]:
    """Complete synthetic frozen x8 searches and both direct SU2 box reports."""
    baseline_geometry, _ = _optimization_geometry_and_cp(np.zeros(38))
    test_path = tmp_path / "test.npz"
    np.savez_compressed(test_path, baseline_geometry=baseline_geometry)
    test_hash = plot_results._sha256(test_path)
    evaluation, risk_root = _inputs(tmp_path, test_hash=test_hash)
    config_path = tmp_path / "config.input.json"
    _write_json(config_path, {"su2": {"dataset_only_overrides": {}}})
    asset = tmp_path / "solver_asset"
    asset.write_bytes(b"fixed synthetic SU2 asset")
    asset_hash = plot_results._sha256(asset)
    assets = {key: asset_hash for key in ("template", "mesh", "SU2_DEF", "SU2_CFD")}
    designs = {
        "SU2": np.full(38, 0.0005),
        "FNO": np.full(38, 0.0010),
        "DIOL-FNO": np.full(38, 0.0015),
    }
    coefficients = {
        "SU2": {"quality_pass": True, "drag": 0.012, "lift": 0.34,
                "moment_z": 0.025, "maximum_thickness": 0.12, "feasible": True},
        "FNO": {"quality_pass": True, "drag": 0.014, "lift": 0.35,
                "moment_z": 0.024, "maximum_thickness": 0.12, "feasible": True},
        "DIOL-FNO": {"quality_pass": True, "drag": 0.013, "lift": 0.36,
                     "moment_z": 0.026, "maximum_thickness": 0.12, "feasible": True},
    }
    frozen_path = risk_root / "frozen_searches.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    surrogates = {}
    for scale in plot_results.SCALES:
        for arm in ("output", "diol"):
            search_path = risk_root / f"x{scale}" / arm / "search.json"
            search = json.loads(search_path.read_text(encoding="utf-8"))
            selected_index = search["selected_start_index"]
            if selected_index is not None:
                arm_offset = 0 if arm == "output" else 1
                surrogate = search["records"][selected_index]["surrogate"]
                surrogate.update({
                    "mean_drag": 0.010 + scale * 0.001 + arm_offset * 0.0001,
                    "std_drag": 0.0001 + scale * 0.00001 + arm_offset * 0.000001,
                    "mean_lift": 0.330 + scale * 0.001 + arm_offset * 0.0001,
                    "std_lift": 0.001 + scale * 0.0001 + arm_offset * 0.00001,
                    "mean_moment_z": 0.010 + scale * 0.0005 + arm_offset * 0.0001,
                    "std_moment_z": 0.0002 + scale * 0.00002 + arm_offset * 0.00001,
                })
                surrogate["robust_drag"] = surrogate["mean_drag"] + 3 * surrogate["std_drag"]
                surrogates[(scale, arm)] = surrogate.copy()
                if scale == 8:
                    label = "FNO" if arm == "output" else "DIOL-FNO"
                    search["records"][selected_index]["physical_design_variables"] = (
                        designs[label].tolist()
                    )
                    frozen["searches"]["8"][arm]["selected_candidate"] = {
                        "start_index": selected_index,
                        "physical_design_variables": designs[label].tolist(),
                    }
            _write_json(search_path, search)
            frozen["searches"][str(scale)][arm]["search_sha256"] = (
                plot_results._sha256(search_path)
            )
    _write_json(frozen_path, frozen)
    freeze_hash = plot_results._sha256(frozen_path)
    for scale in plot_results.SCALES:
        for arm in plot_results.METHODS:
            path = risk_root / f"x{scale}" / arm / "verification.json"
            if not path.exists():
                continue
            verification = json.loads(path.read_text(encoding="utf-8"))
            verification["global_freeze_sha256"] = freeze_hash
            verification["frozen_search_sha256"] = (
                frozen["searches"][str(scale)][arm]["search_sha256"]
            )
            verification["selected_by_fno"] = frozen["searches"][str(scale)][arm]["selected_candidate"]
            verification["verification_assets_sha256"] = assets
            if scale == 8:
                label = "FNO" if arm == "output" else "DIOL-FNO"
                raw_relative = f"x8/{arm}/raw/attempt_000"
                verification["result"].update({
                    "verification_status": "verified", "start_index": 0,
                    "raw_path": raw_relative, "su2": coefficients[label],
                })
                _write_optimization_endpoint(risk_root / raw_relative,
                                             designs[label], coefficients[label])
            _write_json(path, verification)

    reference_root = tmp_path / "reference_su2_8starts"
    plan_path = reference_root / "reference_plan.json"
    _write_json(plan_path, {"source": {
        "config_sha256": plot_results._sha256(config_path),
        "assets_sha256": assets,
        "heldout_sha256": {"test": test_hash},
    }})
    plan_hash = plot_results._sha256(plan_path)
    boxes = {}
    for bound, selected_index in ((0.0025, 2), (0.005, 3)):
        box_label = f"box_{bound:.4f}"
        box_dir = reference_root / box_label
        results = []
        selected_result = None
        for index in range(8):
            # The large box deliberately has a lower CD, but the requested
            # SU2 plot must show the small-box optimum.
            design = (designs["SU2"] if bound == 0.0025 and index == selected_index
                      else np.full(38, bound * (index + 1) / 10.0))
            su2 = (coefficients["SU2"] if bound == 0.0025 and index == selected_index
                   else {"quality_pass": True, "drag": 0.015 + index / 1000
                         if bound == 0.0025 else 0.005 + index / 1000,
                         "lift": 0.34, "moment_z": 0.02,
                         "maximum_thickness": 0.12, "feasible": True})
            raw_relative = f"{box_label}/start_{index:02d}/verification/raw/attempt_000"
            result_path = box_dir / f"start_{index:02d}" / "result.json"
            result = {
                "plan_sha256": plan_hash, "start_index": index,
                "physical_design_variables": design.tolist(),
                "verification_status": "verified", "raw_path": raw_relative,
                "su2": su2,
            }
            _write_json(result_path, result)
            results.append({"start_index": index,
                            "result_sha256": plot_results._sha256(result_path)})
            if index == selected_index:
                selected_result = result
                _write_optimization_endpoint(reference_root / raw_relative,
                                             design, su2)
        assert selected_result is not None
        best = {
            "plan_sha256": plan_hash, "physical_bounds": [-bound, bound],
            "start_index": selected_index,
            "physical_design_variables": selected_result["physical_design_variables"],
            "su2": selected_result["su2"], "no_feasible_design": False,
            "result_sha256": results[selected_index]["result_sha256"],
        }
        best_path = box_dir / "best_design.json"
        _write_json(best_path, best)
        boxes[box_label] = {
            "bounds": [-bound, bound],
            "best_design_sha256": plot_results._sha256(best_path),
            "best": best, "results": results,
        }
    _write_json(reference_root / "reference_report.json",
                {"plan_sha256": plan_hash, "boxes": boxes})
    return evaluation, risk_root, reference_root, config_path, {
        "asset": asset, "designs": designs, "coefficients": coefficients,
        "test_path": test_path, "baseline_geometry": baseline_geometry,
        "surrogates": surrogates,
    }


def _fake_optimization_runner(monkeypatch: pytest.MonkeyPatch, asset: Path) -> type:
    class FakeRunner:
        calls: list[tuple[np.ndarray, Path]] = []

        def __init__(self, config, workspace):
            assert config["su2"]["dataset_only_overrides"]["OUTPUT_FILES"] == (
                "(SURFACE_CSV, PARAVIEW_ASCII)"
            )
            assert config["su2"]["cleanup_successful_endpoint_meshes"] is False
            self.template_path = self.mesh_path = self.su2_def = self.su2_cfd = asset

        def run(self, amplitudes, directory):
            design = np.asarray(amplitudes, dtype=np.float64)
            label = directory.parent.name
            expected = {"SU2": 0.0005, "FNO": 0.0010, "DIOL-FNO": 0.0015}
            assert design.shape == (38,)
            assert design == pytest.approx(np.full(38, expected[label]))
            self.calls.append((design.copy(), directory))
            coefficients = {
                "SU2": {"drag": 0.012, "lift": 0.34, "moment_z": 0.025},
                "FNO": {"drag": 0.014, "lift": 0.35, "moment_z": 0.024},
                "DIOL-FNO": {"drag": 0.013, "lift": 0.36, "moment_z": 0.026},
            }[label]
            _write_optimization_endpoint(directory, design, coefficients)
            _write_small_pressure_vtk(directory / "flow.vtk", offset=100 * design[0])
            geometry, cp = _optimization_geometry_and_cp(design)
            return SimpleNamespace(geometry=geometry, pressure=cp, **coefficients)

    monkeypatch.setattr(plot_results, "SU2EndpointRunner", FakeRunner)
    return FakeRunner


def test_optimization_four_panels_use_exact_frozen_designs_and_one_pressure_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluation, risk_root, reference_root, config_path, fixture = _optimization_inputs(tmp_path)
    runner = _fake_optimization_runner(monkeypatch, fixture["asset"])
    subplot_shapes = []
    subplot_axes = []
    original_subplots = plot_results.plt.subplots

    def record_subplots(rows, columns, **kwargs):
        subplot_shapes.append((rows, columns))
        figure, axes = original_subplots(rows, columns, **kwargs)
        subplot_axes.append(axes)
        return figure, axes

    monkeypatch.setattr(plot_results.plt, "subplots", record_subplots)
    outputs = plot_results.optimization(
        evaluation, risk_root, reference_root, config_path, tmp_path / "figures",
    )
    assert set(outputs) == {"png", "svg", "metadata", "csv"}
    assert outputs["png"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "<svg" in outputs["svg"].read_text(encoding="utf-8")
    assert subplot_shapes == [(2, 2)]
    axes = subplot_axes[0]
    assert [axes[0, 0].get_title(), axes[0, 1].get_title(),
            axes[1, 0].get_title(), axes[1, 1].get_title()] == [
        "(a) Optimized airfoils", "(b) SU2 pressure",
        "(c) FNO pressure", "(d) DIOL-FNO pressure",
    ]
    assert axes[0, 0].get_legend_handles_labels()[1] == [
        "NACA0012", "SU2", "FNO", "DIOL-FNO",
    ]
    lines = axes[0, 0].get_lines()
    assert len(lines) == 8
    for surface in range(2):
        np.testing.assert_allclose(lines[surface].get_ydata(),
                                   fixture["baseline_geometry"][surface])
        assert lines[surface].get_color() == "0.6"
        assert lines[surface].get_linestyle() == "-"
    for index, label in enumerate(("SU2", "FNO", "DIOL-FNO")):
        expected_geometry, _ = _optimization_geometry_and_cp(fixture["designs"][label])
        np.testing.assert_allclose(lines[2 * (index + 1)].get_ydata(),
                                   expected_geometry[0])
        np.testing.assert_allclose(lines[2 * (index + 1) + 1].get_ydata(),
                                   expected_geometry[1])
        assert lines[2 * (index + 1)].get_linestyle() == "--"
        assert lines[2 * (index + 1) + 1].get_linestyle() == "--"
    assert [directory.parent.name for _, directory in runner.calls] == [
        "SU2", "FNO", "DIOL-FNO",
    ]
    for (actual, _), label in zip(runner.calls, ("SU2", "FNO", "DIOL-FNO")):
        np.testing.assert_array_equal(actual, fixture["designs"][label])
    color_limits = [axis.collections[0].get_clim()
                    for axis in (axes[0, 1], axes[1, 0], axes[1, 1])]
    assert color_limits == [color_limits[0]] * 3
    assert color_limits[0] == pytest.approx((0.95, 1.35))

    metadata = json.loads(outputs["metadata"].read_text(encoding="utf-8"))
    assert metadata["layout"] == "2x2"
    assert metadata["baseline"] == {
        "label": "NACA0012", "source": str(fixture["test_path"]),
        "source_sha256": plot_results._sha256(fixture["test_path"]),
    }
    assert metadata["pressure_color_limits"] == pytest.approx([0.95, 1.35])
    assert [case["label"] for case in metadata["cases"]] == [
        "SU2", "FNO", "DIOL-FNO",
    ]
    assert metadata["cases"][0]["source_record"].endswith(
        "box_0.0025\\best_design.json"
    ) or metadata["cases"][0]["source_record"].endswith(
        "box_0.0025/best_design.json"
    )
    for case, label in zip(metadata["cases"], ("SU2", "FNO", "DIOL-FNO")):
        np.testing.assert_array_equal(case["physical_design_variables"],
                                      fixture["designs"][label])
        assert case["verified_su2"]["drag"] == fixture["coefficients"][label]["drag"]
        assert Path(case["volume_path"]).is_file()
        assert case["volume_sha256"] == plot_results._sha256(Path(case["volume_path"]))
        assert case["replay_difference"]["geometry_max_abs"] == pytest.approx(0.0)
        assert case["replay_difference"]["cp_relative_l1"] == pytest.approx(0.0)


def test_optimization_csv_reports_all_eight_selected_predictions_and_su2_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluation, risk_root, reference_root, config_path, fixture = _optimization_inputs(tmp_path)
    _fake_optimization_runner(monkeypatch, fixture["asset"])
    outputs = plot_results.optimization(
        evaluation, risk_root, reference_root, config_path, tmp_path / "figures",
    )
    assert outputs["csv"].name == "NACA_optimization_metrics.csv"
    with outputs["csv"].open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == [
            "scale", "training", "selected_start_index", "verification_status",
            "predicted_cd", "predicted_cd_sample_std",
            "predicted_cl", "predicted_cl_sample_std",
            "predicted_cmz", "predicted_cmz_sample_std",
            "su2_cd", "su2_cl", "su2_cmz", "su2_maximum_thickness",
            "su2_quality_pass", "su2_feasible", "su2_strict_feasible",
        ]
        rows = list(reader)
    assert [(int(row["scale"]), row["training"]) for row in rows] == [
        (scale, arm) for scale in (1, 2, 4, 8) for arm in ("output", "diol")
    ]
    statuses = {
        (1, "diol"): "no_surrogate_feasible_candidate",
        (2, "output"): "quality_failed",
        (4, "diol"): "not_run",
    }
    prediction_columns = {
        "predicted_cd": "mean_drag",
        "predicted_cd_sample_std": "std_drag",
        "predicted_cl": "mean_lift",
        "predicted_cl_sample_std": "std_lift",
        "predicted_cmz": "mean_moment_z",
        "predicted_cmz_sample_std": "std_moment_z",
    }
    su2_columns = ("su2_cd", "su2_cl", "su2_cmz", "su2_maximum_thickness",
                   "su2_quality_pass", "su2_feasible", "su2_strict_feasible")
    for row in rows:
        key = (int(row["scale"]), row["training"])
        status = statuses.get(key, "verified")
        assert row["verification_status"] == status
        if key == (1, "diol"):
            assert row["selected_start_index"] == ""
            assert all(row[column] == "" for column in prediction_columns)
        else:
            assert row["selected_start_index"] == "0"
            surrogate = fixture["surrogates"][key]
            for column, source_key in prediction_columns.items():
                assert float(row[column]) == pytest.approx(surrogate[source_key])
        if status == "verified":
            if key[0] == 8:
                label = "FNO" if key[1] == "output" else "DIOL-FNO"
                expected_su2 = fixture["coefficients"][label]
            else:
                expected_su2 = {"drag": 0.0015, "lift": 0.33,
                                "moment_z": 0.02, "maximum_thickness": 0.12}
            for column, source_key in (("su2_cd", "drag"), ("su2_cl", "lift"),
                                       ("su2_cmz", "moment_z"),
                                       ("su2_maximum_thickness", "maximum_thickness")):
                assert float(row[column]) == pytest.approx(expected_su2[source_key])
            assert [row[column] for column in su2_columns[4:]] == ["True"] * 3
        elif status == "quality_failed":
            assert [row[column] for column in su2_columns] == [
                "", "", "", "", "False", "", "",
            ]
        else:
            assert all(row[column] == "" for column in su2_columns)


def test_optimization_reuses_complete_pressure_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluation, risk_root, reference_root, config_path, fixture = _optimization_inputs(tmp_path)
    runner = _fake_optimization_runner(monkeypatch, fixture["asset"])
    args = (evaluation, risk_root, reference_root, config_path, tmp_path / "figures")
    first = plot_results.optimization(*args)
    first_metadata = json.loads(first["metadata"].read_text(encoding="utf-8"))
    assert len(runner.calls) == 3
    second = plot_results.optimization(*args)
    second_metadata = json.loads(second["metadata"].read_text(encoding="utf-8"))
    assert len(runner.calls) == 3
    assert first_metadata == second_metadata
    for case in second_metadata["cases"]:
        volume = Path(case["volume_path"])
        assert volume.parent.name == "attempt_000"
        assert not volume.parent.with_name("attempt_001").exists()


@pytest.mark.parametrize("changed", ["geometry", "pressure", "drag", "lift", "moment_z"])
def test_optimization_rejects_volume_replay_that_disagrees_with_saved_su2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str,
) -> None:
    evaluation, risk_root, reference_root, config_path, fixture = _optimization_inputs(tmp_path)
    runner = _fake_optimization_runner(monkeypatch, fixture["asset"])
    original_run = runner.run

    def inconsistent_run(self, amplitudes, directory):
        result = original_run(self, amplitudes, directory)
        if directory.parent.name == "SU2":
            if changed in ("geometry", "pressure"):
                value = getattr(result, changed).copy()
                value[0, 50] += 2.0 if changed == "pressure" else 0.02
            else:
                value = getattr(result, changed) + 0.02
            setattr(result, changed, value)
        return result

    monkeypatch.setattr(runner, "run", inconsistent_run)
    with pytest.raises(ValueError, match="volume replay differs"):
        plot_results.optimization(
            evaluation, risk_root, reference_root, config_path, tmp_path / "figures",
        )
    assert [directory.parent.name for _, directory in runner.calls] == ["SU2"]
    assert runner.calls[0][1].is_dir()  # Preserve failed raw evidence.
    assert not (tmp_path / "figures").exists()


@pytest.mark.parametrize("tamper", ["search_hash", "reference_hash", "raw_design"])
def test_optimization_rejects_tampered_sources_before_su2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: str,
) -> None:
    evaluation, risk_root, reference_root, config_path, fixture = _optimization_inputs(tmp_path)
    runner = _fake_optimization_runner(monkeypatch, fixture["asset"])
    if tamper == "search_hash":
        search = risk_root / "x8" / "output" / "search.json"
        document = json.loads(search.read_text(encoding="utf-8"))
        document["records"][0]["physical_design_variables"][0] = -0.002
        _write_json(search, document)
    elif tamper == "reference_hash":
        best = reference_root / "box_0.0025" / "best_design.json"
        document = json.loads(best.read_text(encoding="utf-8"))
        document["physical_design_variables"][0] = -0.002
        _write_json(best, document)
    else:
        raw_summary = (risk_root / "x8" / "diol" / "raw" /
                       "attempt_000" / "summary.json")
        document = json.loads(raw_summary.read_text(encoding="utf-8"))
        document["amplitudes"][0] = -0.002
        _write_json(raw_summary, document)
    with pytest.raises(ValueError):
        plot_results.optimization(
            evaluation, risk_root, reference_root, config_path, tmp_path / "figures",
        )
    assert runner.calls == []
    assert not (tmp_path / "figures").exists()


def test_optimization_rejects_changed_baseline_archive_before_su2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluation, risk_root, reference_root, config_path, fixture = _optimization_inputs(tmp_path)
    runner = _fake_optimization_runner(monkeypatch, fixture["asset"])
    changed = fixture["baseline_geometry"].copy()
    changed[0, 50] += 0.01
    np.savez_compressed(fixture["test_path"], baseline_geometry=changed)
    with pytest.raises(ValueError, match="baseline archive differs"):
        plot_results.optimization(
            evaluation, risk_root, reference_root, config_path, tmp_path / "figures",
        )
    assert runner.calls == []
    assert not (tmp_path / "figures").exists()


def test_optimization_cli_routes_all_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    requested = [tmp_path / name for name in (
        "evaluation.json", "searches", "reference", "config.json", "figures",
        "test.npz",
    )]
    called = []

    def fake_optimization(*paths):
        called.append(paths)
        return {"png": tmp_path / "figure.png"}

    monkeypatch.setattr(plot_results, "optimization", fake_optimization)
    monkeypatch.setattr(sys, "argv", [
        "plot_results", "--optimization",
        "--evaluation", str(requested[0]),
        "--optimization-root", str(requested[1]),
        "--reference-root", str(requested[2]),
        "--su2-config", str(requested[3]),
        "--output-dir", str(requested[4]),
        "--test-npz", str(requested[5]),
    ])
    plot_results.main()
    assert called == [tuple(requested)]
    assert "png:" in capsys.readouterr().out
