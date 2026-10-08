"""Plots consume fixed-input prediction arrays without model/PDE evaluations."""
import csv
from pathlib import Path

import numpy as np
import pytest

from script.NRD import optimize_risk, plot_results as plotting
from script.NRD.data_utility import atomic_write_npz, file_sha256, load_npz


@pytest.fixture
def prediction_export(tmp_path, monkeypatch):
    root = tmp_path / "predictions"
    protocol = {"kind": "test-fixed-input-export", "specification": {"observation_noise_std": .1}}
    report = {"status": "complete", "groups": {}}
    nodes = np.linspace(0., 1., 5)
    base = np.outer(np.sin(np.pi*nodes), np.sin(np.pi*nodes))
    seeds = np.arange(20260920, 20260925)
    for arm in ("output", "diol"):
        group = f"x1/{arm}"
        states = np.stack([(1. + i*.1)*base for i in range(5)])
        observations = states[:, (1, 2, 3), (1, 2, 3)]
        relative = f"{group}/predictions.npz"
        path = root / relative
        atomic_write_npz(path, xi=np.zeros(25), log_diffusivity=np.zeros_like(base), seeds=seeds,
            member_states=states, member_observations=observations,
            mean_state=states.mean(axis=0), mean_observations=observations.mean(axis=0),
            state_sample_variance=states.var(axis=0, ddof=1), state_sample_std=states.std(axis=0, ddof=1),
            observation_sample_variance=observations.var(axis=0, ddof=1),
            observation_sample_std=observations.std(axis=0, ddof=1),
            observation_coordinates=np.asarray([[.25, .25], [.5, .5], [.75, .75]]),
            observed_data=observations.mean(axis=0), pde_state=1.3*base,
            pde_observations=1.3*base[(1, 2, 3), (1, 2, 3)])
        report["groups"][group] = {"scale": 1, "arm": arm, "selected_start": 2, "noise_std": .1,
            "arrays_file": relative, "arrays_sha256": file_sha256(path),
            "members": [{"seed": int(seed), "state_relative_l2_to_mean": .05,
                         "state_relative_l2_to_PDE_at_input": .06,
                         "observation_relative_l2_to_PDE_at_input": .07, "data_misfit": 12.}
                        for seed in seeds],
            "state_prediction_std_relative_l2": .03, "observation_prediction_std_relative_l2": .04,
            "mean_state_relative_l2_to_PDE_at_input": .01, "mean_observation_relative_l2_to_PDE_at_input": .02}
    monkeypatch.setattr(optimize_risk, "read_member_predictions", lambda path: (protocol, report), raising=False)
    monkeypatch.setattr(plotting, "make_solver", lambda *a, **k: pytest.fail("Plotting constructed a PDE solver"))
    for name in ("search", "verify", "_load_models"):
        monkeypatch.setattr(optimize_risk, name, lambda *a, **k: pytest.fail("Plotting evaluated a model/PDE"))
    return root, protocol, report


def test_member_prediction_panels_csv_and_no_source_changes(prediction_export, tmp_path, monkeypatch):
    root, _, report = prediction_export
    before = {path: file_sha256(path) for path in root.rglob("*") if path.is_file()}
    saves = []
    original = plotting._save_figure

    def inspect(figure, stem, dpi):
        if stem.name == "state_predictions":
            assert len(figure.axes) == 10  # Eight panels and two colorbars.
            titles = [axis.get_title() for axis in figure.axes[:8]]
            assert sum("seed 202609" in title for title in titles) == 5
            assert titles[5:] == ["Physical prediction mean", "Pointwise sample SD (ddof=1)", "PDE at the same input"]
            limits = [axis.collections[0].get_clim() for index, axis in enumerate(figure.axes[:8]) if index != 6]
            assert all(value == limits[0] for value in limits)
            assert figure.axes[6].collections[0].get_clim()[0] == 0.
        else:
            assert len(figure.axes[0].lines) == 6  # Five members and a zero line.
            assert [line.get_label() for line in figure.axes[0].lines[:5]] == [f"seed {seed}" for seed in range(20260920, 20260925)]
        saves.append(stem)
        return original(figure, stem, dpi)

    monkeypatch.setattr(plotting, "_save_figure", inspect)
    result = plotting.member_predictions(root, tmp_path / "plots", scales=(1,), dpi=35)
    assert result["status"] == "complete" and result["groups"] == ["x1/output", "x1/diol"]
    assert result["pde_solves"] == result["model_evaluations"] == result["optimization_runs"] == 0
    assert not result["selection_changed"] and result["sample_ddof"] == 1
    assert len(saves) == 4 and len(result["members"]) == 10 and len(result["group_summary"]) == 2
    for group in result["groups"]:
        assert result["layouts"][group]["panel_count"] == 8
        assert result["layouts"][group]["state_panels_with_shared_scale"] == 7
        for files in result["files"][group].values():
            assert all(Path(path).stat().st_size > 0 for path in files.values())
    with open(result["files"]["members_csv"], newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10 and float(rows[0]["state_relative_l2_to_mean_percent"]) == 5.
    assert float(rows[0]["data_misfit"]) == 12. and rows[0]["selected_start"] == '2'
    with open(result["files"]["group_summary_csv"], newline="") as stream:
        summary = list(csv.DictReader(stream))
    assert float(summary[0]["state_prediction_std_relative_l2_percent"]) == 3.
    assert before == {path: file_sha256(path) for path in before}


@pytest.mark.parametrize("problem", ["hash", "mean", "variance", "std", "seed", "noise", "escape"])
def test_invalid_member_prediction_exports_rejected_before_plotting(prediction_export, tmp_path, problem):
    root, _, report = prediction_export
    row = report["groups"]["x1/output"]
    path = root / row["arrays_file"]
    if problem == "hash":
        row["arrays_sha256"] = '0'*64
    elif problem == "escape":
        row["arrays_file"] = str(tmp_path / 'outside.npz')
    elif problem in ("mean", "variance", "std"):
        arrays = load_npz(path)
        key = {"mean": "mean_state", "variance": "state_sample_variance", "std": "observation_sample_std"}[problem]
        arrays[key] = arrays[key] + .1
        atomic_write_npz(path, **arrays)
        row["arrays_sha256"] = file_sha256(path)
    elif problem == "seed":
        row["members"][0]["seed"] = 42
    else:
        row["noise_std"] = 0.
    with pytest.raises(ValueError):
        plotting.member_predictions(root, tmp_path / "plots", scales=(1,), dpi=25)
    assert not (tmp_path / "plots").exists()


def test_incomplete_export_requested_groups_and_output_protection(prediction_export, tmp_path):
    root, _, report = prediction_export
    with pytest.raises(ValueError, match="requested"):
        plotting.member_predictions(root, tmp_path / "plots", scales=(.25,), dpi=25)
    report["status"] = "partial"
    with pytest.raises(ValueError, match="complete"):
        plotting.member_predictions(root, tmp_path / "plots", scales=(1,), dpi=25)
    report["status"] = "complete"
    with pytest.raises(ValueError, match="separate"):
        plotting.member_predictions(root, root / "figures", scales=(1,), dpi=25)
    output = tmp_path / "old_figures"
    output.mkdir()
    original = output / "keep.txt"
    original.write_text("unknown existing figure directory")
    with pytest.raises(ValueError, match="unrecognized"):
        plotting.member_predictions(root, output, scales=(1,), dpi=25)
    assert original.read_text() == "unknown existing figure directory"


def test_member_prediction_cli_default_scales_and_explicit_filter(tmp_path, monkeypatch):
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return {"status": "complete", "groups": [], "files": {}}

    monkeypatch.setattr(plotting, "member_predictions", record)
    plotting.main(["--member-predictions"])
    assert calls[-1][1]["scales"] == [.25, .5, 1, 2]
    plotting.main(["--member-predictions", "--member-predictions-dir", str(tmp_path),
                   "--output-dir", str(tmp_path / 'figures'), "--scales", "1", "2"])
    assert calls[-1][0] == (tmp_path, tmp_path / 'figures')
    assert calls[-1][1]["scales"] == [1., 2.]


@pytest.mark.parametrize("dpi", [False, 0, -1, 1.5])
def test_member_prediction_invalid_dpi(prediction_export, tmp_path, dpi):
    with pytest.raises(ValueError, match="dpi"):
        plotting.member_predictions(prediction_export[0], tmp_path / "plots", scales=(1,), dpi=dpi)
