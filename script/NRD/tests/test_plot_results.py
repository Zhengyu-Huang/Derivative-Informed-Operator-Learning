"""Plotting reads authenticated artifacts and never computes missing labels."""
import json
import csv
from pathlib import Path

import numpy as np
import pytest

from script.NRD import plot_results as plotting
from script.NRD.tests.training_inputs import REFERENCE_LOSS
from script.NRD.data_utility import atomic_write_json, atomic_write_npz, canonical_hash, file_sha256, load_config, scale_label
from script.NRD.fem_solver import NRDFEMSolver


def write_envelope(path, protocol):
    digest = canonical_hash(protocol)
    atomic_write_json(path, {"protocol": protocol, "protocol_hash": digest})
    return digest


def make_saved_results(tmp_path, monkeypatch, *, scale, reference=None, fingerprint=None):
    monkeypatch.setattr(NRDFEMSolver, "solve", lambda *a, **k: pytest.fail("Plotting called the PDE solver"))
    surrogate = tmp_path / "surrogate"
    nodes = np.linspace(0, 1, 5)
    truth = nodes[:, None] + 2 * nodes[None, :]
    if reference is None:
        reference = tmp_path / "reference"
        config = load_config()
        config["pde"]["cells_per_axis"] = 4
        config["inverse"]["parameter_dimension"] = 25
        digest = write_envelope(reference / "protocol.json", {"config": config})
        atomic_write_npz(reference / "observations.npz", log_diffusivity=truth)
        atomic_write_npz(reference / "map.npz", log_diffusivity=.8 * truth, selected_start=np.asarray(0))
        report = {"protocol_hash": digest, "selected_start": 0, "selected_objective": 12., "converged": True,
                  "map_file": "map.npz", "map_sha256": file_sha256(reference / "map.npz"),
                  "inputs": {"observations": {"file": "observations.npz", "sha256": file_sha256(reference / "observations.npz"), "protocol_hash": digest}},
                  "starts": [{"id": 0, "relative_parameter_l2_error_to_truth": .2}]}
        atomic_write_json(reference / "report.json", report)
    identity = {key: file_sha256(reference / name) for name, key in
                (("report.json", "pde_report_sha256"), ("protocol.json", "pde_protocol_sha256"), ("map.npz", "pde_map_sha256"))}
    fingerprint = fingerprint or {"protocol_hash": "test-fingerprint"}
    cohort = {"scales": [scale], "arms": ["output", "diol"]}
    members = {}
    for arm in cohort["arms"]:
        group = f"x{scale_label(scale)}/{arm}"
        members[group] = []
        for seed in range(20260920, 20260925):
            directory = surrogate / "checkpoints" / arm / f"seed{seed}"
            directory.mkdir(parents=True)
            checkpoint = directory / "best.pt"
            checkpoint.write_bytes(f"plot fixture {group} {seed}".encode())
            atomic_write_json(directory / "metrics.json", {"fixture": True})
            members[group].append({"seed": seed, "file": str(checkpoint), "sha256": file_sha256(checkpoint),
                "metrics_file": str(directory / "metrics.json"), "metrics_sha256": file_sha256(directory / "metrics.json"),
                "protocol": {"scale": scale, "arm": arm, "seed": seed, "epochs": 500,
                             "training_config": {"base_diol_triples": 1024, "loss": REFERENCE_LOSS.copy()},
                             "training_samples": int(scale * (1024 if arm == "diol" else 3072)),
                             "training_forward_labels": int(3072 * scale)}})
    protocol = {"expected_groups": list(members), "members": members, "reference": identity,
                "formal_experiment": True, "selected_cohort": cohort, "dataset_fingerprint": fingerprint}
    digest = write_envelope(surrogate / "protocol.json", protocol)
    groups = {}
    for arm, factor in (("output", .6), ("diol", .7)):
        group = f"x{scale_label(scale)}/{arm}"
        path = surrogate / group / "map.npz"
        atomic_write_npz(path, log_diffusivity=factor * truth, xi=np.full(25, factor), selected_start=np.asarray(0))
        name = f"{group}/map.npz"
        groups[group] = {"selected_start": 0, "selected_objective": 10., "converged": True,
                         "map_file": name, "files": {name: file_sha256(path)}}
    frozen = {"protocol_hash": digest, "groups": groups, "formal_experiment": True, "selected_cohort": cohort}
    freeze_hash = canonical_hash(frozen)
    atomic_write_json(surrogate / "all_candidates_frozen.json", {"freeze": frozen, "freeze_hash": freeze_hash})
    validation = surrogate / "true_validation"
    digest = write_envelope(validation / "protocol.json", {"freeze_hash": freeze_hash, "reference": identity})
    checked = {}
    for index, (group, selected) in enumerate(groups.items()):
        with np.load(surrogate / selected["map_file"]) as arrays:
            atomic_write_npz(validation / group / "pde_check.npz", xi=arrays["xi"], log_diffusivity=arrays["log_diffusivity"])
        row = {"protocol_hash": digest, "selected_start": 0, "selection_changed": False, "status": "verified",
               "file": "pde_check.npz", "sha256": file_sha256(validation / group / "pde_check.npz"),
               "true_objective": 15. - index, "true_objective_minus_PDE_MAP": 3. - index,
               "relative_parameter_l2_to_PDE_MAP": .12 - .04 * index,
               "relative_parameter_l2_to_truth": .4 - .1 * index,
               "relative_state_l2_to_truth": .2, "relative_sensor_error_to_clean_truth": .3}
        checked[group] = row
        atomic_write_json(validation / group / "metrics.json", row)
    atomic_write_json(validation / "report.json", {"protocol_hash": digest, "freeze_hash": freeze_hash,
                      "status": "complete", "selection_changed": False, "groups": checked})
    return reference, surrogate, fingerprint


@pytest.fixture
def ensemble_inverse_results(tmp_path, monkeypatch):
    """Four authenticated cohorts with different priors and saved physical states."""
    from script.NRD import optimize_risk as optimization
    reference, root, fingerprint = make_saved_results(tmp_path, monkeypatch, scale=2)
    config = json.loads((reference / "protocol.json").read_text())["protocol"]["config"]
    solver = plotting.make_solver(config)
    grid = np.meshgrid(solver.nodes, solver.nodes)
    state = np.prod([coordinate*(1-coordinate) for coordinate in grid], axis=0)
    coordinates = np.array([[.25, .25], [.5, .5], [.75, .75]])
    H = plotting.observation_matrix(solver.nodes, coordinates)
    y, sigma = H @ state.ravel() + np.array([.001, -.001, .002]), .02
    pde = plotting.load_npz(reference / "map.npz")
    pde.update(xi=np.linspace(.1, .3, 25), state=state, predicted_observations=H @ state.ravel())
    atomic_write_npz(reference / "map.npz", **pde)
    truth = np.broadcast_to(-4 + 6*solver.nodes[:, None], (5, 5)).copy()
    atomic_write_npz(reference / "observations.npz", log_diffusivity=truth, state=state,
                     observation_coordinates=coordinates, observations=y, noise_std=np.asarray(sigma))
    pde_report = json.loads((reference / "report.json").read_text())
    pde_report["map_sha256"] = file_sha256(reference / "map.npz")
    pde_report["inputs"]["observations"]["sha256"] = file_sha256(reference / "observations.npz")
    J = lambda observations, xi: .5*float(np.square((observations-y)/sigma).sum()) + .5*float(xi @ xi)
    pde_report["selected_objective"] = J(pde["predicted_observations"], pde["xi"])
    atomic_write_json(reference / "report.json", pde_report)
    identity = {key: file_sha256(reference / name) for name, key in
                (("report.json", "pde_report_sha256"), ("protocol.json", "pde_protocol_sha256"),
                 ("map.npz", "pde_map_sha256"))}
    roots = {2: root}
    for value in (.25, .5, 1):
        _, roots[value], _ = make_saved_results(tmp_path / f"arbitrary_{value}", monkeypatch,
            scale=value, reference=reference, fingerprint=fingerprint)
    prediction_root = tmp_path / "predictions"
    specification = {"reference": identity, "dataset_fingerprint": fingerprint, "member_count": 5,
                     "observation_noise_std": sigma, "input_kind": "selected_ensemble_MAP_same_input",
                     "groups": {}, "source_roots": list(map(str, roots.values()))}
    prediction_report = {"status": "complete", "groups": {}}
    protocols, freezes, validations = {}, {}, {}
    expected = {"PDE_MAP": pde_report["selected_objective"]}
    for value, directory in roots.items():
        protocol = json.loads((directory / "protocol.json").read_text())["protocol"]
        protocol["reference"] = identity
        frozen = json.loads((directory / "all_candidates_frozen.json").read_text())["freeze"]
        validation = json.loads((directory / "true_validation/report.json").read_text())
        for index, (arm, factor) in enumerate((("output", 1.2), ("diol", .9))):
            group = f"x{scale_label(value)}/{arm}"
            selected = frozen["groups"][group]
            candidate_path = directory / selected["map_file"]
            candidate = plotting.load_npz(candidate_path)
            candidate["xi"] = np.full(25, .01*(value+index+1))
            if value == .25:
                candidate["log_diffusivity"] *= 50  # Must not alter the x2 figure's shared color range.
            member_states = (factor + .1*value + np.array([-.6, -.3, 0., .3, .6]))[:, None, None]*state
            observations = (H @ member_states.reshape(5, -1).T).T
            mean_state, mean_observations = member_states.mean(axis=0), observations.mean(axis=0)
            candidate.update(surrogate_state=mean_state, predicted_observations=mean_observations,
                             observation_residual=mean_observations-y)
            atomic_write_npz(candidate_path, **candidate)
            checksum = file_sha256(candidate_path)
            selected["files"][selected["map_file"]] = checksum
            selected["selected_objective"] = J(mean_observations, candidate["xi"])
            true_state = (.9+.2*value+.1*index)*state
            true_observations = H @ true_state.ravel()
            checked_path = directory / "true_validation" / group / "pde_check.npz"
            atomic_write_npz(checked_path, xi=candidate["xi"], log_diffusivity=candidate["log_diffusivity"],
                state=true_state, predicted_observations=true_observations,
                observation_residual=true_observations-y)
            arrays = {"seeds": np.array(optimization.SEEDS), "xi": candidate["xi"],
                      "log_diffusivity": candidate["log_diffusivity"], "member_states": member_states,
                      "member_observations": observations, "mean_state": mean_state, "mean_observations": mean_observations,
                      "observed_data": y, "observation_coordinates": coordinates}
            path = prediction_root / group / "predictions.npz"
            atomic_write_npz(path, **arrays)
            prediction_report["groups"][group] = {"selected_start": selected["selected_start"], "noise_std": sigma,
                "arrays_file": f"{group}/predictions.npz", "arrays_sha256": file_sha256(path)}
            specification["groups"][group] = {"source_root": str(directory),
                "source_protocol_hash": canonical_hash(protocol), "selected_start": selected["selected_start"],
                "selected_map_file": str(candidate_path), "selected_map_sha256": checksum,
                "members": protocol["members"][group]}
            difference, ref = (candidate["log_diffusivity"]-pde["log_diffusivity"]).ravel(), pde["log_diffusivity"].ravel()
            error = float(np.sqrt(difference @ (solver.mass_matrix @ difference)/(ref @ (solver.mass_matrix @ ref))))
            prior = .5*float(candidate["xi"] @ candidate["xi"])
            true_objective = J(true_observations, candidate["xi"])
            validation["groups"][group].update(relative_parameter_l2_to_PDE_MAP=error,
                sha256=file_sha256(checked_path), surrogate_objective=selected["selected_objective"],
                true_objective=true_objective, true_misfit=true_objective-prior, prior=prior,
                true_objective_minus_PDE_MAP=true_objective-expected["PDE_MAP"])
            expected[group] = {"field": candidate["log_diffusivity"].copy(), "error": error, "prior": prior,
                              "mean_objective": J(mean_observations, candidate["xi"]), "true_objective": true_objective}
        atomic_write_json(directory / "true_validation/report.json", validation)
        freeze_hash = canonical_hash(frozen)
        for group in frozen["groups"]:
            specification["groups"][group].update(freeze_hash=freeze_hash,
                source_validation_report_sha256=file_sha256(directory / "true_validation/report.json"))
        protocols[directory], freezes[directory], validations[directory] = protocol, (frozen, freeze_hash), validation
    calls = []
    def frozen_reader(path):
        path = Path(path)
        calls.append(("frozen", path))
        return protocols[path], *freezes[path]
    def validation_reader(path):
        path = Path(path)
        calls.append(("validation", path))
        return validations[path]
    def prediction_reader(path):
        assert Path(path) == prediction_root
        calls.append(("predictions", path))
        return {"specification": specification}, prediction_report
    monkeypatch.setattr(optimization, "read_frozen_candidates", frozen_reader)
    monkeypatch.setattr(optimization, "read_true_validation", validation_reader)
    monkeypatch.setattr(optimization, "read_member_predictions", prediction_reader)
    for name in ("_load_models", "search", "verify", "minimize_newton_cg"):
        monkeypatch.setattr(optimization, name, lambda *a, **k: pytest.fail("Inversion plot ran optimization/PDE/models"))
    return reference, roots, prediction_root, protocols, freezes, specification, prediction_report, validations, expected, calls


def test_ensemble_inversion_plots_x2_and_exports_all_eight_errors_and_seventeen_objectives(
        ensemble_inverse_results, tmp_path, monkeypatch):
    reference, roots, predictions, _, _, _, _, _, expected, calls = ensemble_inverse_results
    initial = {str(path): file_sha256(path) for directory in (reference, *roots.values(), predictions)
               for path in directory.rglob("*") if path.is_file()}
    output, captured = tmp_path / "figures", []
    original = plotting._draw_panel
    def draw(*args, **kwargs):
        captured.append({"field": args[3].copy(), "title": args[4], **kwargs})
        result = original(*args, **kwargs)
        assert args[1].title.get_fontsize() == 18
        assert args[1].title.get_fontname() == "cmr10"
        return result
    monkeypatch.setattr(plotting, "_draw_panel", draw)
    result = plotting.ensemble_inversion(reference, output, surrogate_results_dir=roots[2],
                                         member_predictions_dir=predictions, scale=2, dpi=40)
    assert calls[0] == ("predictions", predictions)
    assert {path for kind, path in calls if kind == "frozen"} == set(roots.values())
    assert {path for kind, path in calls if kind == "validation"} == set(roots.values())
    assert result["pde_solves"] == result["optimization_runs"] == result["model_forward_calls"] == 0
    assert result["scale"] == 2 and result["scales"] == [.25, .5, 1, 2]
    assert {path.name for path in output.iterdir()} == {"NRD_inversion_x2.png", "NRD_inversion_errors_x2.csv",
                                                       "NRD_inversion_objectives_x2.csv"}
    assert [panel["title"] for panel in captured] == ["Truth", "Reference", "FNO", "DIOL-FNO"]
    for arm, panel in zip(("output", "diol"), captured[2:]):
        np.testing.assert_array_equal(panel["field"], expected[f"x2/{arm}"]["field"])
    assert all(panel["color_limits"] == pytest.approx((-4., 2.4)) for panel in captured)
    assert expected["x0.25/output"]["field"].max() > 2.4
    assert captured[0]["colorbar_ticks"] == [-4., -3., -2., -1., 0., 1., 2.]
    with Path(result["files"]["errors_csv"]).open(newline="") as stream:
        errors = list(csv.DictReader(stream))
    assert len(errors) == 8 and not any("truth" in key for key in errors[0])
    with Path(result["files"]["objectives_csv"]).open(newline="") as stream:
        objectives = list(csv.DictReader(stream))
    assert len(objectives) == 17 and not any(row["row_type"] == "member" for row in objectives)
    reference_row = objectives[0]
    assert reference_row["row_type"] == "reference" and reference_row["input_kind"] == "PDE_MAP"
    assert reference_row["scale"] == "" and float(reference_row["objective"]) == pytest.approx(expected["PDE_MAP"])
    assert len({float(record["prior"]) for group, record in expected.items() if group != "PDE_MAP"}) > 2
    for value in (.25, .5, 1, 2):
        for arm in ("output", "diol"):
            target = expected[f"x{scale_label(value)}/{arm}"]
            error = next(row for row in errors if row["arm"] == arm and float(row["scale"]) == value)
            assert int(error["training_forward_labels"]) == 3072*value
            assert float(error["relative_parameter_l2_to_PDE_MAP"]) == pytest.approx(target["error"])
            assert float(error["parameter_error_percent_to_PDE_MAP"]) == pytest.approx(100*target["error"])
            rows = [row for row in objectives if row["arm"] == arm and float(row["scale"]) == value]
            assert len(rows) == 2 and all(row["input_kind"] == "selected_ensemble_MAP_same_input" for row in rows)
            assert all(float(row["prior_penalty"]) == pytest.approx(target["prior"]) for row in rows)
            assert rows[0]["row_type"] == "ensemble_mean" and rows[1]["row_type"] == "PDE_at_ensemble_MAP"
            assert float(rows[0]["objective"]) == pytest.approx(target["mean_objective"])
            assert float(rows[1]["objective"]) == pytest.approx(target["true_objective"])
            for row in rows:
                assert row["additive_normalization_constant_omitted"] == "True"
                assert float(row["objective"]) == pytest.approx(float(row["data_misfit"])+float(row["prior_penalty"]))
                assert float(row["objective_minus_PDE_MAP"]) == pytest.approx(float(row["objective"])-expected["PDE_MAP"])
    assert any(float(row["objective_minus_PDE_MAP"]) < 0 for row in objectives), "Keep signed differences"
    assert initial == {path: file_sha256(path) for path in initial}


@pytest.mark.parametrize("corruption", ["checksum", "source", "xi", "PDE_state", "PDE_objective", "mean",
                                        "seeds", "missing_group", "failed_PDE", "duplicate_group", "dataset", "mode"])
def test_ensemble_inversion_rejects_any_incomplete_or_inconsistent_cohort_before_output(
        ensemble_inverse_results, tmp_path, corruption):
    reference, roots, predictions, protocols, freezes, specification, prediction_report, validations, _, _ = ensemble_inverse_results
    root, group = roots[.25], "x0.25/output"  # Failure in a scale that is tabulated but not drawn must still stop output.
    checked = validations[root]["groups"][group]
    path = root / "true_validation" / group / checked["file"]
    if corruption == "checksum":
        with path.open("ab") as stream:
            stream.write(b"changed")
    elif corruption == "source":
        specification["groups"][group]["source_root"] = str(tmp_path / "unregistered")
    elif corruption == "PDE_objective":
        checked["true_objective"] += 1
    elif corruption == "missing_group":
        prediction_report["groups"].pop(group)
    elif corruption == "failed_PDE":
        checked["status"] = "PDE_verification_failed"
    elif corruption == "duplicate_group":
        other_root = roots[.5]
        freezes[other_root][0]["groups"][group] = freezes[root][0]["groups"][group]
        validations[other_root]["groups"][group] = checked
        protocols[other_root]["members"][group] = protocols[root]["members"][group]
    elif corruption in ("dataset", "mode"):
        if corruption == "dataset":
            protocols[root]["dataset_fingerprint"] = {"different": True}
        else:
            protocols[root]["formal_experiment"] = False
    elif corruption in ("xi", "PDE_state"):
        arrays = plotting.load_npz(path)
        if corruption == "xi":
            arrays["xi"][0] += 1
        else:
            arrays["state"][2, 2] += 1  # This node is observed, so saved H(state) must change.
        atomic_write_npz(path, **arrays)
        checked["sha256"] = file_sha256(path)
    else:
        record = prediction_report["groups"][group]
        path = predictions / record["arrays_file"]
        arrays = plotting.load_npz(path)
        arrays["seeds" if corruption == "seeds" else "mean_state"].flat[0] += 1
        atomic_write_npz(path, **arrays)
        record["arrays_sha256"] = file_sha256(path)
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        plotting.ensemble_inversion(reference, output, surrogate_results_dir=roots[2],
                                     member_predictions_dir=predictions, scale=2, dpi=40)
    assert not output.exists()


def test_ensemble_inversion_accepts_explicit_cohorts_and_rejects_unplotted_scale(ensemble_inverse_results, tmp_path):
    reference, roots, predictions, *_ = ensemble_inverse_results
    with pytest.raises(ValueError, match="included"):
        plotting.ensemble_inversion(reference, tmp_path / "invalid", scale=2, scales=(1,))
    with pytest.raises(ValueError, match="Duplicate surrogate"):
        plotting.ensemble_inversion(reference, tmp_path / "invalid", surrogate_results_dir=roots[2],
            member_predictions_dir=predictions, additional_surrogate_results_dirs=[roots[2]])
    result = plotting.ensemble_inversion(reference, tmp_path / "explicit", surrogate_results_dir=roots[2],
        member_predictions_dir=predictions, additional_surrogate_results_dirs=[roots[1]], scales=(1, 2), dpi=40)
    assert len(result["errors"]) == 4 and len(result["objectives"]) == 9


def test_existing_inversion_cli_keeps_x2_figure_and_defaults_to_four_scale_tables(tmp_path, monkeypatch):
    calls = []
    def ensemble(reference, output, *, surrogate_results_dir, member_predictions_dir,
                 additional_surrogate_results_dirs, scale, scales, dpi):
        calls.append((reference, output, surrogate_results_dir, member_predictions_dir,
                      additional_surrogate_results_dirs, scale, scales, dpi))
        return {"status": "complete", "mode": "formal", "scale": scale, "scales": list(scales),
                "files": {}, "errors": [], "objectives": []}
    monkeypatch.setattr(plotting, "ensemble_inversion", ensemble)
    plotting.main(["--inversion", "--scale", "2", "--surrogate-results-dir", str(tmp_path / "maps"),
                   "--member-predictions-dir", str(tmp_path / "predictions"),
                   "--results-dir", str(tmp_path / "PDE"), "--output-dir", str(tmp_path / "figures")])
    assert calls == [(tmp_path / "PDE", tmp_path / "figures", tmp_path / "maps", tmp_path / "predictions",
                       [], 2, [.25, .5, 1, 2], 250)]


@pytest.mark.parametrize("explicit_paths", [False, True])
def test_test_errors_writes_only_root_png_and_summary_csv(tmp_path, monkeypatch, explicit_paths):
    from script.NRD import evaluate_ensembles as evaluation
    def forbidden(*args, **kwargs):
        pytest.fail("Test-error plots must not read MAP/history/prediction arrays or run models")

    for name in ("make_solver", "ensemble_inversion", "visualization_sample"):
        monkeypatch.setattr(plotting, name, forbidden)
    monkeypatch.setattr(evaluation, "load_ensemble_members", forbidden)
    root = tmp_path / "data"
    output = tmp_path / "figures" if explicit_paths else root / "figures"
    path = root / ("custom_report.json" if explicit_paths else "ensemble_metrics.json")
    original_report = {"fixture": "The statistics helper authenticates all model sources"}
    atomic_write_json(path, original_report)
    source_hash = file_sha256(path)
    groups = []
    for scale in (.25, .5, 1, 2):
        for arm in ("diol", "output"):
            values = {"state": np.array([.01, .02, .03, .04, .05]) if arm == "diol" else np.full(5, .02),
                      "jvp": np.array([0., 0., 0., 0., .5]) if arm == "diol" else np.full(5, .2)}
            members = [{"seed": 20260920 + i, **{f"{q}_sample_relative_l2_mean": float(v[i]) for q, v in values.items()}}
                       for i in range(5)]
            stats = {f"{q}_sample_relative_l2_mean": {"values": list(v), "mean": float(v.mean()),
                     "sample_variance": float(v.var(ddof=1)), "sample_std": float(v.std(ddof=1)), "count": 5, "ddof": 1}
                     for q, v in values.items()}
            groups.append({"scale": scale, "arm": arm, "training_forward_labels": int(3072*scale), "members": members, "statistics": stats})
    authenticated = {"mode": "formal", "scales": [.25, .5, 1, 2], "member_count": 5, "ddof": 1,
                     "test": {"endpoint_count": 192, "jvp_count": 64}, "results": groups,
                     "statistical_unit": "trained_model_test_mean_error"}
    calls = []
    def statistics(report):
        assert report == original_report
        calls.append(report)
        return authenticated
    monkeypatch.setattr(evaluation, "member_test_error_statistics", statistics)
    captured = {}
    original_save = plotting.plt.Figure.savefig
    def inspect(figure, filename, *args, **kwargs):
        assert Path(filename) == output / "NRD_test_error_mean_std.png"
        captured["figure_number"] = figure.number
        captured["means"] = [{container.get_label(): container.lines[0].get_ydata().tolist() for container in axis.containers}
                              for axis in figure.axes]
        captured["bars"] = [{container.get_label(): container.lines[2][0].get_segments()[0][:, 1].tolist() for container in axis.containers}
                             for axis in figure.axes]
        assert all(axis.get_yscale() == "linear" for axis in figure.axes)
        for axis in figure.axes:
            assert axis.title.get_fontsize() == axis.yaxis.label.get_fontsize() == 15
            assert axis.title.get_fontname() == "cmr10"
            assert axis.yaxis.label.get_math_fontfamily() == "cm"
        legend = figure.axes[0].get_legend()
        assert legend is not None and len(legend.get_texts()) == 5
        assert all(text.get_fontsize() == 13 for text in legend.get_texts())
        assert figure.axes[1].get_legend() is None and not figure.legends
        assert figure.axes[1].get_ylim()[0] < 0, "Show the full mean ± SD, including a negative lower bar"
        return original_save(figure, filename, *args, **kwargs)
    monkeypatch.setattr(plotting.plt.Figure, "savefig", inspect)
    args = ["--test-errors", "--data-dir", str(root), "--dpi", "40"]
    requested = [1] if explicit_paths else [.25, .5, 1, 2]
    if explicit_paths:
        args += ["--ensemble-metrics", str(path), "--output-dir", str(output), "--scales", "1"]
    report = plotting.main(args)
    assert len(calls) == 1
    assert report["status"] == "complete" and report["scales"] == requested
    assert report["pde_solves"] == report["model_forward_calls"] == 0
    assert report["training_histories_read"] is False
    assert report["error_bars_are_standard_errors_or_confidence_intervals"] is False
    assert set(report["files"]) == {"test_error_mean_std", "test_error_statistics"}
    assert report["files"]["test_error_mean_std"] == {"png": str(output / "NRD_test_error_mean_std.png")}
    assert report["files"]["test_error_statistics"] == {"csv": str(output / "NRD_test_error_statistics.csv")}
    assert {p.name for p in output.iterdir()} == {"NRD_test_error_mean_std.png", "NRD_test_error_statistics.csv"}
    assert all(p.is_file() for p in output.iterdir()), "No automatic subdirectory is allowed"
    assert captured["figure_number"] not in plotting.plt.get_fignums()
    n = len(requested)
    np.testing.assert_allclose([[entry[label] for label in ("DIOL-FNO", "FNO")] for entry in captured["means"]],
                               [[[3.]*n, [2.]*n], [[10.]*n, [20.]*n]])
    for i, quantity in enumerate(("state", "jvp")):
        for group in groups[:2]:
            stat = group["statistics"][f"{quantity}_sample_relative_l2_mean"]
            label = "DIOL-FNO" if group["arm"] == "diol" else "FNO"
            np.testing.assert_allclose(captured["bars"][i][label],
                                       100 * np.array([stat["mean"] - stat["sample_std"], stat["mean"] + stat["sample_std"]]))
    with Path(report["files"]["test_error_statistics"]["csv"]).open(newline="") as stream:
        summaries = list(csv.DictReader(stream))
    selected = [group for group in groups if group["scale"] in requested]
    assert len(summaries) == 2 * n
    for row, group in zip(summaries, selected):
        assert row["member_count"] == "5" and row["ddof"] == "1"
        for quantity in ("state", "jvp"):
            stat = group["statistics"][f"{quantity}_sample_relative_l2_mean"]
            assert float(row[f"{quantity}_error_mean"]) == stat["mean"]
            assert float(row[f"{quantity}_error_sample_variance"]) == stat["sample_variance"]
            assert float(row[f"{quantity}_error_mean_percent"]) == pytest.approx(100 * stat["mean"])
            assert float(row[f"{quantity}_error_sample_variance_percentage_points_squared"]) == pytest.approx(10000 * stat["sample_variance"])
    assert file_sha256(path) == source_hash
    # Old artifacts do not control this two-file redraw and are left untouched.
    legacy = output / "test_accuracy.json"
    legacy.write_text("unchanged old report", encoding="utf-8")
    old_figure = output / "old.svg"
    old_figure.write_bytes(b"unchanged old figure")
    plotting.test_errors(root, output, ensemble_metrics_path=path, scales=[.5], dpi=40)
    assert legacy.read_text(encoding="utf-8") == "unchanged old report"
    assert old_figure.read_bytes() == b"unchanged old figure"
    assert {p.name for p in output.iterdir()} == {"NRD_test_error_mean_std.png", "NRD_test_error_statistics.csv", "test_accuracy.json", "old.svg"}


def test_test_errors_writes_nothing_when_member_authentication_fails(tmp_path, monkeypatch):
    from script.NRD import evaluate_ensembles as evaluation
    root, output = tmp_path / "data", tmp_path / "figures"
    atomic_write_json(root / "ensemble_metrics.json", {"fixture": True})
    def invalid_members(report):
        raise ValueError("Missing model test member")
    monkeypatch.setattr(evaluation, "member_test_error_statistics", invalid_members)
    with pytest.raises(ValueError, match="Missing model test member"):
        plotting.test_errors(root, output, scales=[1])
    assert not output.exists()


def test_test_errors_missing_report_fails_before_creating_output(tmp_path):
    output = tmp_path / "figures"
    with pytest.raises(FileNotFoundError, match="Missing ensemble evaluation"):
        plotting.main(["--test-errors", "--data-dir", str(tmp_path / "absent"), "--output-dir", str(output)])
    assert not output.exists()


def test_plot_cli_selects_case_for_all_inputs_and_figures(tmp_path, monkeypatch):
    from script.NRD import data_utility
    monkeypatch.setattr(data_utility, "DATA_ROOT", tmp_path)
    data = tmp_path / data_utility.case_name(4, .025)
    args = ["--M", "4", "--t", ".025"]
    seen = {}
    def capture(*inputs, **kwargs):
        seen.clear()
        seen.update(kwargs)
        seen["inputs"] = inputs
        return dict.fromkeys(("status", "mode", "scale", "scales", "files", "errors", "objectives", "missing",
                              "seed", "stream", "sample_id", "observation_count", "solver_quality"))
    for method in ("ensemble_inversion", "test_errors", "visualization_sample"):
        monkeypatch.setattr(plotting, method, capture)
    monkeypatch.setattr(plotting, "load_config", lambda config: config)
    plotting.main(["--inversion", *args])
    assert seen["inputs"] == (data / "optimize_risk_newton_cg_8starts", data / "figures")
    assert seen["surrogate_results_dir"] == data / "optimization_map_8starts"
    assert seen["member_predictions_dir"] == data / "member_predictions_at_ensemble_map"
    plotting.main(["--visualization-sample", *args])
    assert seen["inputs"] == (data / "triples_config.input.json", data / "figures")
    plotting.main(["--test-errors", *args])
    assert seen["inputs"] == (data, data / "figures")


def test_sensitivity_plot_rejects_missing_runs_and_cross_dataset_reports(tmp_path):
    from script.NRD import evaluate_ensembles
    root = tmp_path / "case"
    atomic_write_json(root / "triples_config.input.json", {"data": {"triple_dataset": {"arms": ["diol"]}}})
    with pytest.raises(ValueError, match="--test-errors"):
        evaluate_ensembles.run_evaluation(root)
    with pytest.raises(ValueError, match="four budgets and five complete"):
        plotting.test_errors(root, scales=(1,))
    atomic_write_json(tmp_path / "foreign.json", {"data_dir": str(tmp_path / "other")})
    with pytest.raises(ValueError, match="different dataset"):
        plotting.test_errors(root, ensemble_metrics_path=tmp_path / "foreign.json")
    assert not (root / "figures").exists()
