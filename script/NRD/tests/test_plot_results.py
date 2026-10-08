"""Plotting reads authenticated artifacts and never computes missing labels."""
import json
import csv
from pathlib import Path
import shutil

import numpy as np
import pytest

from script.NRD import plot_results as plotting
from script.NRD.data_utility import atomic_write_json, atomic_write_npz, canonical_hash, file_sha256, load_config, scale_label
from script.NRD.fem_solver import NRDFEMSolver


def write_envelope(path, protocol):
    digest = canonical_hash(protocol)
    atomic_write_json(path, {"protocol": protocol, "protocol_hash": digest})
    return digest


def make_saved_results(tmp_path, monkeypatch, *, scale=1, formal=False, reference=None, fingerprint=None):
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
                "protocol": {"scale": scale, "arm": arm, "seed": seed, "epochs": 500 if formal else 2,
                             "training_config": {"base_diol_triples": 1024},
                             "training_samples": int(scale * (1024 if arm == "diol" else 3072)),
                             "training_forward_labels": int(3072 * scale)}})
    protocol = {"expected_groups": list(members), "members": members, "reference": identity,
                "formal_experiment": formal, "selected_cohort": cohort, "dataset_fingerprint": fingerprint}
    digest = write_envelope(surrogate / "protocol.json", protocol)
    groups = {}
    for arm, factor in (("output", .6), ("diol", .7)):
        group = f"x{scale_label(scale)}/{arm}"
        path = surrogate / group / "map.npz"
        atomic_write_npz(path, log_diffusivity=factor * truth, xi=np.full(25, factor), selected_start=np.asarray(0))
        name = f"{group}/map.npz"
        groups[group] = {"selected_start": 0, "selected_objective": 10., "converged": True,
                         "map_file": name, "files": {name: file_sha256(path)}}
    frozen = {"protocol_hash": digest, "groups": groups, "formal_experiment": formal, "selected_cohort": cohort}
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
def saved_results(tmp_path, monkeypatch):
    return make_saved_results(tmp_path, monkeypatch)


def test_pde_only_inversion_still_works_and_surrogate_panels_require_frozen_hashes(saved_results, tmp_path):
    reference, surrogate, _ = saved_results
    original = plotting.inversion(reference, tmp_path / "pde_only", dpi=50)
    assert [row["available"] for row in original["panels"]] == [True, True, False, False]
    combined = plotting.inversion(reference, tmp_path / "combined", surrogate_results_dir=surrogate, scale=1, dpi=50)
    assert all(row["available"] for row in combined["panels"])
    assert combined["surrogate"]["scale"] == 1
    for filename in combined["files"].values():
        assert Path(filename).is_file()
    with (surrogate / "x1/output/map.npz").open("ab") as stream:
        stream.write(b"altered")
    with pytest.raises(ValueError):
        plotting.inversion(reference, tmp_path / "bad", surrogate_results_dir=surrogate, scale=1)


def test_missing_comparison_products_are_reported_without_fabricating_figures(tmp_path):
    result = plotting.comparison(tmp_path / "no_data", tmp_path / "figures", scales=(1,), dpi=50)
    assert result["status"] == "partial" and result["files"] == {} and result["missing"]
    assert result["pde_solves"] == 0
    assert not list((tmp_path / "figures").glob("*.png"))


def test_default_inversion_discovers_frozen_surrogates_and_never_hides_corruption(saved_results, tmp_path):
    reference, surrogate, _ = saved_results
    inferred = reference.parent / "optimization_map_8starts"
    shutil.copytree(surrogate, inferred)
    result = plotting.inversion(reference, tmp_path / "automatic", scale=1, dpi=40)
    assert all(panel["available"] for panel in result["panels"])
    assert result["surrogate"]["mode"] == "smoke"
    with (inferred / "x1/diol/map.npz").open("ab") as stream:
        stream.write(b"damaged")
    with pytest.raises(ValueError):
        plotting.inversion(reference, tmp_path / "automatic_bad", scale=1, dpi=40)


@pytest.mark.parametrize("formal", [False, True])
def test_comparison_writes_all_three_figure_sets_and_csv_with_authentication(saved_results, tmp_path, formal):
    reference, surrogate, fingerprint = saved_results
    if formal:
        envelope = json.loads((surrogate / "protocol.json").read_text())
        protocol = envelope["protocol"]
        protocol["formal_experiment"] = True
        for records in protocol["members"].values():
            for member in records:
                member["protocol"]["epochs"] = 500
        digest = write_envelope(surrogate / "protocol.json", protocol)
        frozen = json.loads((surrogate / "all_candidates_frozen.json").read_text())["freeze"]
        frozen.update(protocol_hash=digest, formal_experiment=True)
        freeze_hash = canonical_hash(frozen)
        atomic_write_json(surrogate / "all_candidates_frozen.json", {"freeze": frozen, "freeze_hash": freeze_hash})
        validation = surrogate / "true_validation"
        check = json.loads((validation / "protocol.json").read_text())["protocol"]
        check["freeze_hash"] = freeze_hash
        digest = write_envelope(validation / "protocol.json", check)
        verified = json.loads((validation / "report.json").read_text())
        verified.update(protocol_hash=digest, freeze_hash=freeze_hash)
        for group, row in verified["groups"].items():
            row["protocol_hash"] = digest
            atomic_write_json(validation / group / "metrics.json", row)
        atomic_write_json(validation / "report.json", verified)
    data = tmp_path / "data"
    results = []
    for arm in ("diol", "output"):
        members = []
        for seed in range(5):
            directory = data / "training" / "x1" / arm / f"seed{seed}"
            directory.mkdir(parents=True)
            (directory / "best.pt").write_bytes(f"plot-only fixture {arm}/{seed}".encode())
            atomic_write_json(directory / "metrics.json", {"fixture": True})
            atomic_write_json(directory / "history.json", [
                {"epoch": 1, "train_total": .8, "validation_total": .9},
                {"epoch": 2, "train_total": .4, "validation_total": .5}])
            members.append({"scale": 1, "arm": arm, "seed": seed,
                            **{key: str(directory / name) for name, key in
                               (("best.pt", "checkpoint"), ("metrics.json", "metrics_file"), ("history.json", "history_file"))},
                            **{key: file_sha256(directory / name) for name, key in
                               (("best.pt", "checkpoint_sha256"), ("metrics.json", "metrics_sha256"), ("history.json", "history_sha256"))}})
        results.append({"scale": 1, "arm": arm, "training_forward_labels": 3072, "members": members,
                        "metrics": {"state_sample_relative_l2_mean": .2, "jvp_sample_relative_l2_mean": .3}})
    evaluation = {"kind": "NRD_five_member_physical_mean_evaluation", "status": "complete", "mode": "formal" if formal else "smoke",
                  "scales": [1],
                  "dataset_fingerprint": fingerprint, "test": {"endpoint_count": 6}, "results": results}
    atomic_write_json(data / "ensemble_metrics_x1.json", evaluation)
    report = plotting.comparison(data, tmp_path / "figures", surrogate_results_dir=surrogate,
                                 results_dir=reference, scales=(1,), dpi=50)
    assert report["status"] == "complete" and report["mode"] == ("formal" if formal else "smoke")
    assert report["scales"] == [1]
    assert set(report["files"]) == {"training_validation_curves", "ensemble_test_errors", "map_comparison"}
    for group in report["files"].values():
        assert set(group) == {"png", "svg", "csv"}
        for path in group.values():
            assert Path(path).stat().st_size > 0
    with Path(report["accuracy_csv"]).open(newline="") as stream:
        accuracy = list(csv.DictReader(stream))
    assert set(accuracy[0]) == set(plotting.ACCURACY_COLUMNS)
    assert all(float(row["state_l2_percent"]) == 20. for row in accuracy)
    assert all(float(row["jvp_l2_percent"]) == 30. for row in accuracy)
    assert all(row["state_prediction_std_percent"] == row["jvp_prediction_std_percent"] == ""
               for row in accuracy)
    assert set(report["prediction_disagreement_missing_groups"]) == {"x1/diol", "x1/output"}
    history = data / "training/x1/diol/seed0/history.json"
    history.write_text("[]")
    with pytest.raises(ValueError, match="checksum mismatch"):
        plotting.comparison(data, tmp_path / "bad", surrogate_results_dir=surrogate,
                            results_dir=reference, scales=(1,), dpi=50)


def comparison_evaluation(path, roots, fingerprint):
    """Build plot-only evaluation sources from the same authenticated members."""
    results, scales = [], []
    for root in roots:
        protocol = json.loads((root / "protocol.json").read_text())["protocol"]
        scales.extend(protocol["selected_cohort"]["scales"])
        for group, records in protocol["members"].items():
            members = []
            for record in records:
                p = record["protocol"]
                history = Path(record["file"]).with_name("history.json")
                atomic_write_json(history, [{"epoch": 1, "train_total": .8, "validation_total": .9},
                                           {"epoch": 500, "train_total": .4, "validation_total": .5}])
                members.append({"scale": p["scale"], "arm": p["arm"], "seed": p["seed"],
                                "checkpoint": record["file"], "checkpoint_sha256": record["sha256"],
                                "metrics_file": record["metrics_file"], "metrics_sha256": record["metrics_sha256"],
                                "history_file": str(history), "history_sha256": file_sha256(history)})
            results.append({"scale": p["scale"], "arm": p["arm"], "members": members,
                            "training_forward_labels": p["training_forward_labels"],
                            "metrics": {"state_sample_relative_l2_mean": .2, "jvp_sample_relative_l2_mean": .3}})
    atomic_write_json(path, {"kind": "NRD_five_member_physical_mean_evaluation", "status": "complete", "mode": "formal",
                            "scales": scales, "dataset_fingerprint": fingerprint, "test": {"endpoint_count": 192}, "results": results})


def test_current_default_report_exports_mean_errors_and_member_disagreement_percent(tmp_path, monkeypatch):
    root = tmp_path / "data"
    results = []
    for scale in (.25, .5, 1, 2):
        for arm in ("diol", "output"):
            results.append({"scale": scale, "arm": arm, "training_forward_labels": int(3072*scale),
                "members": [{"scale": scale, "arm": arm, "seed": seed} for seed in range(5)],
                "test_metrics": {"state_sample_relative_l2_mean": .012, "jvp_sample_relative_l2_mean": .034},
                "test_member_prediction_std": {"state_sample_relative_l2_mean": .005,
                                               "jvp_sample_relative_l2_mean": .007}})
    evaluation = {"schema_version": 2, "kind": "NRD_five_member_physical_mean_evaluation",
        "status": "complete", "mode": "formal", "scales": [.25, .5, 1, 2],
        "dataset_fingerprint": {"fixture": True}, "test": {"endpoint_count": 192}, "results": results}
    path = root / "ensemble_metrics.json"
    atomic_write_json(path, evaluation)
    source_hash = file_sha256(path)
    captured = {}
    original = plotting._save_figure

    def inspect(figure, stem, dpi):
        if stem.name == "ensemble_test_errors":
            captured["values"] = [[line.get_ydata().tolist() for line in axis.lines] for axis in figure.axes]
            captured["labels"] = [axis.get_ylabel() for axis in figure.axes]
            assert all(not axis.collections for axis in figure.axes), "Disagreement is not an error bar"
        return original(figure, stem, dpi)

    monkeypatch.setattr(plotting, "_save_figure", inspect)
    report = plotting.comparison(root, tmp_path / "figures", dpi=40)
    assert report["scales"] == [.25, .5, 1, 2]
    assert report["sources"][0] == {"file": str(path.resolve()), "sha256": source_hash}
    with Path(report["accuracy_csv"]).open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == plotting.ACCURACY_COLUMNS
        accuracy = list(reader)
    assert len(accuracy) == 8
    for row in accuracy:
        assert float(row["state_l2_percent"]) == pytest.approx(1.2)
        assert float(row["jvp_l2_percent"]) == pytest.approx(3.4)
        assert float(row["state_prediction_std_percent"]) == pytest.approx(.5)
        assert float(row["jvp_prediction_std_percent"]) == pytest.approx(.7)
    assert report["prediction_disagreement_missing_groups"] == []
    assert report["accuracy_units"] == "percent"
    np.testing.assert_allclose(captured["values"], [[[1.2]*4]*2, [[3.4]*4]*2])
    assert all(label.endswith("(%)") for label in captured["labels"])
    with Path(report["files"]["ensemble_test_errors"]["csv"]).open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    assert set(raw[0]) == {"scale", "arm", "training_forward_labels", "state_sample_relative_l2_mean",
                          "jvp_sample_relative_l2_mean"}
    assert float(raw[0]["state_sample_relative_l2_mean"]) == .012
    assert file_sha256(path) == source_hash


@pytest.mark.parametrize("block,key,value", [
    ("test_metrics", "state_sample_relative_l2_mean", None),
    ("test_metrics", "jvp_sample_relative_l2_mean", float("nan")),
    ("test_member_prediction_std", "state_sample_relative_l2_mean", -1.),
    ("test_member_prediction_std", "jvp_sample_relative_l2_mean", True),
])
def test_invalid_mean_or_disagreement_is_not_exported_as_zero(block, key, value):
    entry = {"scale": 1, "arm": "diol", "training_forward_labels": 3072,
        "test_metrics": {"state_sample_relative_l2_mean": .1, "jvp_sample_relative_l2_mean": .2},
        "test_member_prediction_std": {"state_sample_relative_l2_mean": .03,
                                       "jvp_sample_relative_l2_mean": .04}}
    entry[block][key] = value
    with pytest.raises(ValueError, match="Invalid"):
        plotting._ensemble_test_rows({"results": [entry]}, [1])


def reseal_risk_fixture(root, protocol, *, starts=True):
    """Rebind synthetic frozen metadata after an intentional fixture change."""
    digest = write_envelope(root / "protocol.json", protocol)
    frozen = json.loads((root / "all_candidates_frozen.json").read_text())["freeze"]
    frozen["protocol_hash"] = digest
    if "risk" in protocol:
        frozen["risk"] = protocol["risk"]
    if starts:
        for group, selected in frozen["groups"].items():
            path = root / group / "report.json"
            attempts = [{"id": index, "strictly_converged": index < 6,
                         "status": "converged" if index < 6 else "not_converged" if index == 6 else "failed"}
                        for index in range(8)]
            atomic_write_json(path, {"status": "complete", "protocol_hash": digest,
                "group": group, "selected_start": selected["selected_start"], "starts": attempts,
                "completed_starts": 8, "converged_starts": 6, "failed_starts": 1})
            selected["files"][f"{group}/report.json"] = file_sha256(path)
    else:
        for group, selected in frozen["groups"].items():
            selected["files"].pop(f"{group}/report.json", None)
    freeze_hash = canonical_hash(frozen)
    atomic_write_json(root / "all_candidates_frozen.json", {"freeze": frozen, "freeze_hash": freeze_hash})
    validation = root / "true_validation"
    check = json.loads((validation / "protocol.json").read_text())["protocol"]
    check.update(freeze_hash=freeze_hash, reference=protocol["reference"])
    if "risk" in protocol:
        check["risk"] = protocol["risk"]
    check_hash = write_envelope(validation / "protocol.json", check)
    report = json.loads((validation / "report.json").read_text())
    report.update(protocol_hash=check_hash, freeze_hash=freeze_hash)
    for group, row in report["groups"].items():
        row["protocol_hash"] = check_hash
        atomic_write_json(validation / group / "metrics.json", row)
    atomic_write_json(validation / "report.json", report)


@pytest.fixture
def risk_pair(tmp_path, monkeypatch):
    from script.NRD import optimize_risk
    monkeypatch.setattr(optimize_risk, "search", lambda *a, **k: pytest.fail("Risk plots cannot optimize"))
    monkeypatch.setattr(optimize_risk, "verify", lambda *a, **k: pytest.fail("Risk plots cannot solve PDEs"))
    reference, zero, _ = make_saved_results(tmp_path / "risk_zero", monkeypatch, formal=True)
    initial = reference / "initial_points.npz"
    atomic_write_npz(initial, xi=np.zeros((8, 25)))
    pde = json.loads((reference / "report.json").read_text())
    pde["inputs"]["initial_points"] = {"file": initial.name, "sha256": file_sha256(initial)}
    atomic_write_json(reference / "report.json", pde)
    protocol = json.loads((zero / "protocol.json").read_text())["protocol"]
    protocol["reference"].update(pde_report_sha256=file_sha256(reference / "report.json"),
        inverse_data_sha256=file_sha256(reference / "observations.npz"), initial_points_sha256=file_sha256(initial))
    reseal_risk_fixture(zero, protocol)
    three = tmp_path / "risk_three"
    shutil.copytree(zero, three)
    protocol = json.loads((three / "protocol.json").read_text())["protocol"]
    protocol["risk"] = 3
    protocol["optimization_settings"] = {"risk": 3}
    reseal_risk_fixture(three, protocol)
    report = json.loads((three / "true_validation/report.json").read_text())
    for group, row in report["groups"].items():
        row.update(true_objective=11.5 if group.endswith("output") else 13.,
                   true_objective_minus_PDE_MAP=-.5 if group.endswith("output") else 1.,
                   relative_parameter_l2_to_PDE_MAP=.06)
        atomic_write_json(three / "true_validation" / group / "metrics.json", row)
    atomic_write_json(three / "true_validation/report.json", report)
    return reference, zero, three


def test_risk_comparison_reads_one_budget_two_arms_without_changing_sources(risk_pair, tmp_path, monkeypatch):
    reference, zero, three = risk_pair
    before = {str(path): file_sha256(path) for root in (reference, zero, three)
              for path in root.rglob("*") if path.is_file()}
    captured = {}
    original = plotting._save_figure

    def inspect(figure, stem, dpi):
        if stem.name == "risk_comparison":
            captured["axes"] = len(figure.axes)
            captured["lines"] = [(ax.get_title(), [line.get_ydata().tolist() if hasattr(line.get_ydata(), "tolist")
                                                   else line.get_ydata() for line in ax.lines]) for ax in figure.axes]
            captured["limits"] = [ax.get_ylim() for ax in figure.axes]
        return original(figure, stem, dpi)

    monkeypatch.setattr(plotting, "_save_figure", inspect)
    report = plotting.risk_comparison([zero], [three], data_dir=tmp_path, results_dir=reference,
                                       output_dir=tmp_path / "figures", scales=[1], dpi=40)
    assert report["status"] == "complete" and report["risks"] == [0, 3]
    assert report["pde_solves"] == report["optimization_runs"] == 0
    assert not report["selection_changed"] and len(report["paired_input_checks"]) == 2
    assert captured["axes"] == 4
    assert [title for title, _ in captured["lines"]] == ["FNO", "FNO", "DIOL-FNO", "DIOL-FNO"]
    np.testing.assert_allclose(captured["lines"][0][1][:2], [[12.], [6.]])
    np.testing.assert_allclose(captured["lines"][1][1][:2], [[3.], [-.5]])
    assert captured["limits"][1][0] < -.5
    with Path(report["files"]["csv"]).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 and {row["training_forward_labels"] for row in rows} == {"3072"}
    assert all(row["completed_starts"] == "8" and row["strictly_converged_starts"] == "6"
               and row["failed_starts"] == "1" for row in rows)
    assert not any("truth" in column or column == "selected_objective" for column in rows[0])
    assert all(Path(path).is_file() for path in report["files"].values())
    assert {path: file_sha256(path) for path in before} == before


@pytest.mark.parametrize("problem", ["wrong_risk", "checkpoint", "initials", "observations", "dataset"])
def test_risk_comparison_rejects_different_paired_inputs(risk_pair, tmp_path, problem):
    reference, zero, three = risk_pair
    protocol = json.loads((three / "protocol.json").read_text())["protocol"]
    if problem == "wrong_risk":
        protocol["risk"] = 0
        protocol["optimization_settings"]["risk"] = 0
    elif problem == "checkpoint":
        member = protocol["members"]["x1/output"][0]
        replacement = tmp_path / "other-checkpoint.pt"
        replacement.write_bytes(b"different scientific model")
        member.update(file=str(replacement), sha256=file_sha256(replacement))
    elif problem in ("initials", "observations"):
        protocol["reference"]["initial_points_sha256" if problem == "initials" else "inverse_data_sha256"] = "0"*64
    else:
        protocol["dataset_fingerprint"] = {"protocol_hash": "another dataset"}
    reseal_risk_fixture(three, protocol)
    output = tmp_path / "rejected"
    with pytest.raises(ValueError):
        plotting.risk_comparison([zero], [three], data_dir=tmp_path, results_dir=reference,
                                  output_dir=output, scales=[1], dpi=40)
    assert not output.exists()


def test_risk_comparison_rejects_missing_or_duplicate_selected_groups(risk_pair, tmp_path):
    reference, zero, three = risk_pair
    for zeros, threes, scales in (([zero], [three], [1, 2]), ([zero, zero], [three], [1]),
                                  ([zero], [], [1]), ([zero], [tmp_path / "missing"], [1])):
        with pytest.raises(ValueError):
            plotting.risk_comparison(zeros, threes, data_dir=tmp_path, results_dir=reference,
                                      output_dir=tmp_path / "absent", scales=scales, dpi=40)
    assert not (tmp_path / "absent").exists()


def test_risk_comparison_default_output_and_repeatable_cli(tmp_path, monkeypatch):
    recorded = {}

    def compare(zero, three, **kwargs):
        recorded.update(zero=zero, three=three, **kwargs)
        return {"status": "complete", "mode": "formal", "files": {}}

    monkeypatch.setattr(plotting, "risk_comparison", compare)
    plotting.main(["--risk-comparison", "--scales", "1", "--risk-zero-results-dir", str(tmp_path / "zero"),
                   "--risk-zero-results-dir", str(tmp_path / "zero-extra"),
                   "--risk-three-results-dir", str(tmp_path / "three")])
    assert recorded["zero"] == [tmp_path / "zero", tmp_path / "zero-extra"]
    assert recorded["three"] == [tmp_path / "three"] and recorded["scales"] == [1.]
    assert recorded["output_dir"] == plotting.DEFAULT_OUTPUT
    with pytest.raises(SystemExit):
        plotting.main(["--risk-comparison", "--scales", "1"])


def test_risk_comparison_default_output_is_separate_and_missing_counts_stay_blank(risk_pair, tmp_path, monkeypatch):
    reference, zero, three = risk_pair
    for root in (zero, three):
        protocol = json.loads((root / "protocol.json").read_text())["protocol"]
        reseal_risk_fixture(root, protocol, starts=False)
    output = tmp_path / "standard-figures"
    monkeypatch.setattr(plotting, "DEFAULT_OUTPUT", output)
    report = plotting.risk_comparison([zero], [three], data_dir=tmp_path, results_dir=reference, scales=[1], dpi=40)
    assert Path(report["files"]["json"]) == output / "risk0_vs_risk3/x1/risk_comparison.json"
    with Path(report["files"]["csv"]).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert all(row["completed_starts"] == row["strictly_converged_starts"] == row["failed_starts"] == ""
               for row in rows)
    assert all(row["completed_starts"] is None for row in report["rows"])


def test_combined_half_and_x1_plots_authenticate_independent_formal_cohorts(tmp_path, monkeypatch):
    reference, half, fingerprint = make_saved_results(tmp_path / "half", monkeypatch, scale=.5, formal=True)
    _, full, _ = make_saved_results(tmp_path / "full", monkeypatch, formal=True, reference=reference)
    data = tmp_path / "data"
    evaluation_file = data / "ensemble_metrics_x0.5_x1.json"
    comparison_evaluation(evaluation_file, [half, full], fingerprint)
    previous = data / "ensemble_metrics_x1.json"
    atomic_write_json(previous, {"sentinel": "old x1 report"})
    previous_hash = file_sha256(previous)
    report = plotting.comparison(data, tmp_path / "combined", ensemble_metrics_path=evaluation_file,
                                 surrogate_results_dir=half, additional_surrogate_results_dirs=[full],
                                 results_dir=reference, scales=(.5, 1.0), dpi=40)
    assert report["status"] == "complete" and report["mode"] == "formal"
    assert report["scales"] == [.5, 1] and isinstance(report["scales"][1], int)
    assert len(report["map_cohorts"]) == 2 and "independently frozen" in report["map_cohort_aggregation"]
    assert {tuple(item["selected_cohort"]["scales"]) for item in report["map_cohorts"]} == {(.5,), (1,)}
    assert all(item["freeze_hash"] and len(item["sources"]) == 4 for item in report["map_cohorts"])
    assert set(report["files"]) == {"training_validation_curves", "ensemble_test_errors", "map_comparison"}
    with Path(report["files"]["map_comparison"]["csv"]).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 and {row["training_forward_labels"] for row in rows} == {"1536", "3072"}
    assert len({row["source_directory"] for row in rows}) == 2
    assert file_sha256(previous) == previous_hash
    assert "data_utility.py" in report["code_sha256"] and "scale_utility.py" not in report["code_sha256"]
    inversion = plotting.inversion(reference, tmp_path / "half_inversion", surrogate_results_dir=half, scale=.5, dpi=40)
    assert all(panel["available"] for panel in inversion["panels"])
    with pytest.raises(ValueError, match="different scale cohort"):
        plotting.comparison(data, tmp_path / "combined", scales=(1,))
    with (full / "x1/output/map.npz").open("ab") as stream:
        stream.write(b"tampered second cohort")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        plotting.comparison(data, tmp_path / "corrupt", ensemble_metrics_path=evaluation_file,
                            surrogate_results_dir=half, additional_surrogate_results_dirs=[full],
                            results_dir=reference, scales=(.5, 1))


@pytest.mark.parametrize("mismatch", ["dataset", "reference", "mode", "groups", "directory"])
def test_map_cohort_merge_rejects_incompatible_or_duplicate_sources(tmp_path, monkeypatch, mismatch):
    reference, half, _ = make_saved_results(tmp_path / "half", monkeypatch, scale=.5, formal=True)
    _, other, _ = make_saved_results(tmp_path / "other", monkeypatch,
                                    scale=.5 if mismatch == "groups" else 1,
                                    formal=mismatch != "mode", reference=reference,
                                    fingerprint={"protocol_hash": "other-data"} if mismatch == "dataset" else None)
    if mismatch == "reference":
        # A new recorded start ensemble is another inverse reference even with
        # unchanged PDE MAP files; preserve valid envelope hashes in this test.
        protocol = json.loads((other / "protocol.json").read_text())["protocol"]
        protocol["reference"]["initial_points_sha256"] = "different-starts"
        digest = write_envelope(other / "protocol.json", protocol)
        frozen = json.loads((other / "all_candidates_frozen.json").read_text())["freeze"]
        frozen["protocol_hash"] = digest
        atomic_write_json(other / "all_candidates_frozen.json", {"freeze": frozen, "freeze_hash": canonical_hash(frozen)})
    if mismatch == "directory":
        other = half
    with pytest.raises(ValueError, match="different PDE references|Duplicate"):
        plotting._map_comparisons([half, other], reference, tmp_path, None, (.5, 1), [])


def test_comparison_cli_supports_half_scale_and_repeatable_extra_map_dirs(tmp_path, monkeypatch):
    recorded = {}
    def compare(*args, **kwargs):
        recorded.update(kwargs)
        return {"status": "complete", "mode": "formal", "files": {}, "missing": []}
    monkeypatch.setattr(plotting, "comparison", compare)
    plotting.main(["--comparison", "--scales", "0.5", "1.0", "--additional-surrogate-results-dir", str(tmp_path / "one"),
                   "--additional-surrogate-results-dir", str(tmp_path / "two")])
    assert recorded["scales"] == [.5, 1.0]
    assert recorded["additional_surrogate_results_dirs"] == [tmp_path / "one", tmp_path / "two"]
    plotting.main(["--comparison"])
    assert recorded["scales"] == [.25, .5, 1, 2]


def test_quarter_joint_comparison_reads_four_frozen_cohorts_without_changing_baselines(tmp_path, monkeypatch):
    from script.NRD import optimize_risk as surrogate_inverse
    monkeypatch.setattr(surrogate_inverse, "search", lambda *a, **k: pytest.fail("Plotting cannot run a MAP search"))
    monkeypatch.setattr(surrogate_inverse, "verify", lambda *a, **k: pytest.fail("Plotting cannot run new PDE checks"))
    reference, quarter, fingerprint = make_saved_results(tmp_path / "quarter", monkeypatch, scale=.25, formal=True)
    roots = [quarter]
    for scale in (.5, 1, 2):
        _, root, _ = make_saved_results(tmp_path / f"baseline_x{scale_label(scale)}", monkeypatch,
                                        scale=scale, formal=True, reference=reference)
        roots.append(root)
    data = tmp_path / "data"
    evaluation_path = data / "ensemble_metrics_x0.25_x0.5_x1_x2.json"
    comparison_evaluation(evaluation_path, roots, fingerprint)
    baseline_hashes = {str(path): file_sha256(path) for root in roots[1:]
                       for path in root.rglob("*") if path.is_file()}
    result = plotting.comparison(data, tmp_path / "figures", ensemble_metrics_path=evaluation_path,
                                 surrogate_results_dir=quarter, additional_surrogate_results_dirs=roots[1:],
                                 results_dir=reference, scales=(.25, .5, 1., 2.), dpi=40)
    assert result["status"] == "complete" and result["mode"] == "formal" and result["pde_solves"] == 0
    assert result["scales"] == [.25, .5, 1, 2] and len(result["map_cohorts"]) == 4
    assert set(result["files"]) == {"training_validation_curves", "ensemble_test_errors", "map_comparison"}
    with Path(result["files"]["map_comparison"]["csv"]).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8 and {int(row["training_forward_labels"]) for row in rows} == {768, 1536, 3072, 6144}
    assert len({row["freeze_hash"] for row in rows}) == 4
    assert baseline_hashes == {path: file_sha256(path) for path in baseline_hashes}
    inversion = plotting.inversion(reference, tmp_path / "quarter_inversion", surrogate_results_dir=quarter, scale=.25, dpi=40)
    assert all(row["available"] for row in inversion["panels"])
    assert inversion["surrogate"]["scale"] == .25


def test_map_plot_uses_pde_reference_differences_preserves_negative_delta_and_zero(saved_results, tmp_path, monkeypatch):
    reference, surrogate, _ = saved_results
    validation = surrogate / "true_validation"
    report = json.loads((validation / "report.json").read_text())
    # Distinct truth/reference values catch accidentally plotting the old keys.
    report["groups"]["x1/diol"].update(true_objective=11.75, true_objective_minus_PDE_MAP=-.25,
                                       relative_parameter_l2_to_PDE_MAP=.08, relative_parameter_l2_to_truth=.7)
    report["groups"]["x1/output"].update(true_objective=12., true_objective_minus_PDE_MAP=0.,
                                         relative_parameter_l2_to_PDE_MAP=0., relative_parameter_l2_to_truth=.9)
    for group, row in report["groups"].items():
        atomic_write_json(validation / group / "metrics.json", row)
    atomic_write_json(validation / "report.json", report)
    unchanged = {str(path): file_sha256(path) for path in surrogate.rglob("*") if path.is_file()}
    captured = []
    save_figure = plotting._save_figure
    def save_and_inspect(figure, stem, dpi):
        if stem.name == "map_comparison":
            for ax in figure.axes:
                captured.append({"ylabel": ax.get_ylabel(), "yscale": ax.get_yscale(), "ylim": ax.get_ylim(),
                                 "lines": {line.get_label(): list(line.get_ydata()) for line in ax.lines}})
        return save_figure(figure, stem, dpi)
    monkeypatch.setattr(plotting, "_save_figure", save_and_inspect)
    result = plotting.comparison(tmp_path / "data", tmp_path / "new_figures", surrogate_results_dir=surrogate,
                                 results_dir=reference, scales=(1,), dpi=40)
    assert result["pde_reference"] == {"true_objective": 12., "true_objective_minus_PDE_MAP": 0.,
                                       "relative_parameter_l2_to_PDE_MAP": 0.}
    assert len(captured) == 2
    assert captured[0]["ylabel"] == "True PDE objective difference ΔJ to PDE-MAP"
    assert captured[1]["ylabel"] == "Parameter relative FE L2 error to PDE-MAP"
    assert all(ax["yscale"] == "linear" and ax["ylim"][0] <= 0 < ax["ylim"][1] for ax in captured)
    assert captured[0]["ylim"][0] < -.25
    assert captured[0]["lines"]["DIOL-FNO"] == [-.25] and captured[0]["lines"]["FNO"] == [0.]
    assert captured[1]["lines"]["DIOL-FNO"] == [.08] and captured[1]["lines"]["FNO"] == [0.]
    assert all(ax["lines"]["PDE-MAP reference (0)"] == [0., 0.] for ax in captured)
    with Path(result["files"]["map_comparison"]["csv"]).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert all(not key.endswith(("_to_truth", "_to_clean_truth")) for key in rows[0])
    assert {float(row["true_objective_minus_PDE_MAP"]) for row in rows} == {-.25, 0.}
    assert Path(result["files"]["map_comparison"]["png"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert unchanged == {path: file_sha256(path) for path in unchanged}


@pytest.mark.parametrize("key,value,omit", [
    ("true_objective", None, True),
    ("true_objective_minus_PDE_MAP", None, True),
    ("relative_parameter_l2_to_PDE_MAP", None, True),
    ("true_objective", float("inf"), False),
    ("true_objective_minus_PDE_MAP", float("nan"), False),
    ("relative_parameter_l2_to_PDE_MAP", float("inf"), False),
    ("relative_parameter_l2_to_PDE_MAP", True, False),
    ("relative_parameter_l2_to_PDE_MAP", -.1, False),
    ("true_objective_minus_PDE_MAP", 123., False),
])
def test_invalid_or_missing_pde_reference_metrics_are_not_filled_with_zero(saved_results, tmp_path, monkeypatch, key, value, omit):
    from script.NRD import optimize_risk as surrogate_inverse
    reference, surrogate, _ = saved_results
    verified = surrogate_inverse.read_true_validation(surrogate)
    row = verified["groups"]["x1/diol"]
    if omit:
        row.pop(key)
    else:
        row[key] = value
    monkeypatch.setattr(surrogate_inverse, "read_true_validation", lambda _: verified)
    output = tmp_path / "invalid_figures"
    with pytest.raises(ValueError, match=key):
        plotting.comparison(tmp_path / "data", output, surrogate_results_dir=surrogate,
                            results_dir=reference, scales=(1,), dpi=40)
    assert not output.exists()
