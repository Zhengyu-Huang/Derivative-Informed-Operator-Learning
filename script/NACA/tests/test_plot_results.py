"""Offline plots read only the current generated ensemble and search records."""

from __future__ import annotations

import csv
import json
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


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    evaluation_path = tmp_path / "ensemble_metrics.json"
    risk_root = tmp_path / "optimization_risk"
    evaluation = {"schema_version": 1, "test_sha256": "t" * 64, "groups": {}}
    frozen = {"schema_version": 1, "strategy": "mean_std", "searches": {}}
    for scale in plot_results.SCALES:
        evaluation["groups"][str(scale)] = {}
        frozen["searches"][str(scale)] = {}
        for arm in plot_results.METHODS:
            member_hashes = [f"{index + 1:x}" * 64 for index in range(5)]
            evaluation["groups"][str(scale)][arm] = {
                "scale": scale, "arm": arm, "labels": 3072 * scale,
                "test_sha256": "t" * 64,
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
                    "heldout_sha256": {"test": "t" * 64},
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
