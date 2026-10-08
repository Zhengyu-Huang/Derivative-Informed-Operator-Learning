"""Offline plots read only the current generated ensemble and search records."""

from __future__ import annotations

import csv
import json
from pathlib import Path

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
