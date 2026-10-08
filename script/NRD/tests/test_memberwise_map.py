"""Independent tiny CPU checks for eight-start MAP per network, then averaging.

All artifacts are temporary; no production checkpoint, GPU, or PDE is used.
"""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.NRD import optimize_risk as opt
from script.NRD.data_utility import atomic_write_json, canonical_hash, file_sha256, load_config, load_npz


class DensePrior:
    dimension, shape = 4, (2, 2)

    def __init__(self):
        self.B = np.array([[1., .1, 0., 0.], [.2, .8, 0., 0.],
                           [0., .1, .6, 0.], [0., 0., .1, .9]])

    def decode(self, xi):
        return (self.B @ np.asarray(xi)).reshape(self.shape)

    def pullback(self, gradient):
        return self.B.T @ np.asarray(gradient).reshape(-1)


class Model(torch.nn.Module):
    def __init__(self, marker=1., nonlinear=False):
        super().__init__()
        self.marker, self.nonlinear = marker, nonlinear
        self.register_buffer("scale", torch.tensor(.1 * marker, dtype=torch.float64))

    def forward(self, field):
        return self.scale * (torch.sin(field) + .1 * field.square() if self.nonlinear else field)


def test_single_network_MAP_value_gradient_exact_HVP_and_GN_with_whitening():
    prior, model = DensePrior(), Model(1.3, nonlinear=True)
    H = np.array([[.2, .1, .3, .4], [.5, 0., .3, .2]])
    y, sigma = np.array([.2, -.4]), .3
    objective = opt.SurrogateMAPObjective([model], prior, H, y, sigma)
    xi, direction = np.array([.1, -.2, .05, .3]), np.array([.3, .2, -.1, .4])
    x = torch.tensor(xi, requires_grad=True)
    B, h, target = (torch.tensor(value) for value in (prior.B, H, y))

    def observation(value):
        return h @ model((B @ value).reshape(1, 2, 2)).reshape(-1)

    def scalar(value):
        return .5 * ((observation(value) - target) / sigma).square().sum() + .5 * value.square().sum()

    expected = scalar(x)
    gradient = torch.autograd.grad(expected, x)[0].detach().numpy()
    actual, actual_gradient = objective.value_and_grad(xi)
    assert actual == pytest.approx(expected.item(), rel=1e-13)
    np.testing.assert_allclose(actual_gradient, gradient, rtol=2e-13, atol=2e-13)
    exact = objective.linearize_hessian(xi)
    hessian = torch.autograd.functional.hessian(scalar, x).numpy()
    np.testing.assert_allclose(exact(direction), hessian @ direction, rtol=3e-13, atol=3e-13)
    jacobian = torch.autograd.functional.jacobian(observation, x).numpy()
    np.testing.assert_allclose(objective.linearize_hessian(xi, gauss_newton=True)(direction),
                               (np.eye(4) + jacobian.T @ jacobian / sigma**2) @ direction,
                               rtol=3e-13, atol=3e-13)
    step = 1e-5
    difference = (objective.value_and_grad(xi + step * direction)[1]
                  - objective.value_and_grad(xi - step * direction)[1]) / (2 * step)
    np.testing.assert_allclose(exact(direction), difference, rtol=2e-8, atol=2e-9)
    assert len(objective.models) == 1 and not hasattr(objective, "last_member_misfits")


@pytest.fixture
def member_fixture(tmp_path, monkeypatch):
    """Real frozen-file authentication around controlled four-dimensional endpoints."""
    data_dir, ensemble_dir, output = tmp_path / "data", tmp_path / "ensemble", tmp_path / "members"
    prior, H = DensePrior(), np.array([[.2, .1, .3, .4]])
    solver = SimpleNamespace(counters={"forward_solves": 0}, mass_matrix=sparse.eye(4))
    config = load_config()
    config["pde"]["cells_per_axis"] = 1
    config["inverse"]["parameter_dimension"] = 4
    data = {"observations": np.array([.2]), "noise_std": np.array(.5),
            "log_diffusivity": np.ones((2, 2)) * .1, "state": np.zeros((2, 2)),
            "clean_observations": np.array([.2])}
    initial = {"xi": np.repeat(np.arange(8, dtype=float)[:, None], 4, axis=1)}
    reference_xi = np.full(4, .2)
    reference_field = prior.decode(reference_xi)
    pde_map = {"xi": reference_xi, "log_diffusivity": reference_field, "state": reference_field**2}
    identity = {"data_dir": str(data_dir), "reference_dir": str(data_dir / "reference")}
    bundle = (config, data, solver, prior, initial, H, pde_map, identity)
    monkeypatch.setattr(opt, "_reference", lambda *_: bundle)
    fingerprint = {"manifest_sha256": "tiny_manifest", "protocol_sha256": "tiny_protocol", "protocol_hash": "tiny_data"}
    monkeypatch.setattr(opt, "authenticate_dataset", lambda _: ({}, config, fingerprint))
    markers, selected_points, loaded = {}, {}, []
    # Five nonzero, differently sized deviations cancel in the mean field.
    # Thus error(mean field) is zero while mean(member errors) is positive.
    deviations = np.array([[-2., 0., 0., 0.], [1., 0., 0., 0.], [0., -3., 0., 0.],
                           [0., 1., 0., 0.], [1., 2., 0., 0.]])
    for arm_index, arm in enumerate(opt.ARMS):
        for seed_index, seed in enumerate(opt.SEEDS):
            root = data_dir / "training/x1" / arm / f"seed{seed}"
            root.mkdir(parents=True)
            marker = 1 + seed_index + 5 * arm_index
            markers[(arm, seed)] = marker
            selected_points[(arm, seed)] = reference_xi + (arm_index + 1) * deviations[seed_index]
            checkpoint = root / "best.pt"
            checkpoint.write_bytes(f"tiny-{arm}-{seed}".encode())
            protocol = {"scale": 1, "arm": arm, "seed": seed, "epochs": 500,
                        "dataset_fingerprint": fingerprint, "training_config": {"base_diol_triples": 1024},
                        "training_samples": 1024 if arm == "diol" else 3072, "training_forward_labels": 3072}
            digest = canonical_hash(protocol)
            atomic_write_json(root / "protocol.json", {"protocol": protocol, "protocol_hash": digest})
            atomic_write_json(root / "metrics.json", {"status": "complete", "epochs": 500, "completed_epochs": 500,
                "best_checkpoint": "best.pt", "best_checkpoint_sha256": file_sha256(checkpoint), "protocol_hash": digest})

    def load_models(members, device):
        loaded.append(len(members))
        return [Model(markers[(item["protocol"]["arm"], item["seed"])]) for item in members]

    monkeypatch.setattr(opt, "_load_models", load_models)
    control = {"failed_markers": set(), "unconverged_markers": set(), "minimize_calls": 0, "pde_xi": []}

    points_by_marker = {markers[key]: point for key, point in selected_points.items()}

    def minimize(objective, starting, **kwargs):
        control["minimize_calls"] += 1
        index = int(starting[0])
        if len(objective.models) == 1:
            marker = objective.models[0].marker
            if marker in control["failed_markers"]:
                raise RuntimeError("Deliberately no finite endpoint for this member")
            # start 1 has the lowest value but no convergence certificate;
            # start 2 is the better of two certified starts (0 and 2).
            point = np.zeros(4) if index == 1 else points_by_marker[marker] * (1. if index == 2 else 3. + index)
            success = index in (0, 2) and marker not in control["unconverged_markers"]
        else:
            point, success = np.zeros(4), True
        return SimpleNamespace(x=point, success=success, nit=1, message="controlled CPU endpoint", nhev=0,
            cg_iterations=0, failed_trial_evaluations=0, negative_curvature_events=0, hessian_failures=0,
            descent_fallbacks=0, history=[], iteration_diagnostics=[])

    monkeypatch.setattr(opt, "minimize_newton_cg", minimize)

    class NonlinearPDEObjective:
        """A tiny nonlinear stand-in makes evaluation-before-averaging observable."""
        def __init__(self, solver, prior, H, y, sigma):
            self.solver, self.prior, self.H, self.y = solver, prior, H, y
            self.sigma, self.variance, self.forward_calls = sigma, sigma**2, 0

        def value_and_grad(self, xi):
            control["pde_xi"].append(np.asarray(xi).copy())
            self.forward_calls += 1
            self.solver.counters["forward_solves"] += 1
            self.last_field = self.prior.decode(xi)
            self.last_state = self.last_field**2
            self.last_quality = {"converged": True}
            residual = self.H @ self.last_state.ravel() - self.y
            value = .5 * float(residual @ residual) / self.variance + .5 * float(xi @ xi)
            gradient = self.prior.pullback(2 * self.last_field * (self.H.T @ (residual / self.variance)).reshape(2, 2)) + xi
            return value, gradient

    monkeypatch.setattr(opt, "MAPObjective", NonlinearPDEObjective)
    args = dict(data_dir=data_dir, scales=[1], maxiter=3, gtol=1e6, progress=False)
    assert opt.search(output_dir=ensemble_dir, **args)["status"] == "frozen"
    assert opt.verify(ensemble_dir, progress=False)["verified_groups"] == 2
    loaded.clear()
    control["minimize_calls"] = 0
    control["pde_xi"].clear()
    solver.counters["forward_solves"] = 0
    return SimpleNamespace(data_dir=data_dir, ensemble=ensemble_dir, output=output, prior=prior, H=H, data=data,
                           solver=solver, control=control, markers=markers, selected_points=selected_points,
                           loaded=loaded, pde_map=pde_map,
                           args={**args, "output_dir": output, "ensemble_dir": ensemble_dir})


def artifact_snapshot(root):
    return {str(path.relative_to(root)): (file_sha256(path), path.stat().st_mtime_ns)
            for path in root.rglob("*") if path.is_file() and path.suffix in (".json", ".npz", ".pt")}


def test_select_eight_per_network_before_averaging_all_five_and_verify_mean_field(member_fixture):
    fixture = member_fixture
    previous_ensemble = artifact_snapshot(fixture.ensemble)
    result = opt.search_members(**fixture.args)
    assert result["status"] == "frozen" and result["new_starts"] == 80
    assert fixture.control["minimize_calls"] == 80
    assert fixture.loaded == [1] * 10 and fixture.solver.counters["forward_solves"] == 0
    protocol, frozen, _ = opt.read_frozen_member_candidates(fixture.output)
    assert set(frozen["groups"]) == {"x1/output", "x1/diol"}
    expected_means = []
    for arm in opt.ARMS:
        group = f"x1/{arm}"
        mean = load_npz(fixture.output / group / "mean_map.npz")
        selected = np.stack([fixture.selected_points[(arm, seed)] for seed in opt.SEEDS])
        np.testing.assert_array_equal(mean["selected_starts"], np.full(5, 2))
        np.testing.assert_array_equal(mean["seeds"], opt.SEEDS)
        np.testing.assert_allclose(mean["selected_xi"], selected, rtol=0, atol=0)
        np.testing.assert_allclose(mean["xi"], selected.mean(0), rtol=0, atol=0)
        fields = np.stack([fixture.prior.decode(value) for value in selected])
        np.testing.assert_allclose(mean["selected_log_diffusivity"], fields, rtol=0, atol=0)
        np.testing.assert_allclose(mean["log_diffusivity"], fields.mean(0), rtol=0, atol=0)
        np.testing.assert_allclose(mean["log_diffusivity"], fixture.prior.decode(mean["xi"]), rtol=1e-14, atol=1e-14)
        expected_means.append(mean["xi"])
        for seed in opt.SEEDS:
            report = opt._json(fixture.output / group / f"seed{seed}" / "report.json")
            assert report["selected_start"] == 2
            assert report["starts"][1]["objective"] < report["selected_objective"]
            assert report["starts"][1]["strictly_converged"] is False
    report = opt.verify_members(fixture.output, progress=False)
    assert report["verified_groups"] == 2
    assert fixture.solver.counters["forward_solves"] == 2
    assert sorted(map(tuple, fixture.control["pde_xi"])) == sorted(map(tuple, expected_means))
    for arm, point in zip(opt.ARMS, expected_means):
        field = fixture.prior.decode(point)
        residual = fixture.H @ field.ravel()**2 - fixture.data["observations"]
        expected = .5 * float(residual @ residual) / float(fixture.data["noise_std"])**2 + .5 * float(point @ point)
        group_result = report["groups"][f"x1/{arm}"]
        assert group_result["true_objective"] == pytest.approx(expected)
        reference_field = fixture.pde_map["log_diffusivity"]
        member_errors = [np.linalg.norm(fixture.prior.decode(fixture.selected_points[(arm, seed)]) - reference_field)
                         / np.linalg.norm(reference_field) for seed in opt.SEEDS]
        np.testing.assert_allclose(group_result["member_relative_l2_errors"], member_errors, rtol=1e-13, atol=1e-13)
        assert group_result["member_relative_l2_error_mean"] == pytest.approx(np.mean(member_errors))
        assert group_result["member_relative_l2_error_variance"] == pytest.approx(np.var(member_errors, ddof=1))
        assert group_result["member_relative_l2_error_std"] == pytest.approx(np.std(member_errors, ddof=1))
        assert group_result["member_relative_l2_error_variance"] != pytest.approx(np.var(member_errors, ddof=0))
        assert group_result["member_relative_l2_error_mean"] > 1.
        assert group_result["relative_parameter_l2_to_PDE_MAP"] == pytest.approx(0., abs=1e-14)
        stats = group_result["member_error_statistics"]
        assert stats["count"] == stats["available_members"] == 5
        assert stats["ddof"] == 1 and stats["complete"] is True and stats["units"] == "relative_fraction"
        assert [member["seed"] for member in group_result["members"]] == list(opt.SEEDS)
        np.testing.assert_allclose([member["relative_parameter_l2_to_PDE_MAP"] for member in group_result["members"]],
                                   member_errors, rtol=1e-13, atol=1e-13)
        from script.NRD.plot_results import _memberwise_error_statistics
        single_rows, summary = _memberwise_error_statistics(group_result, frozen["groups"][f"x1/{arm}"]["members"],
                                                            scale=1, arm=arm)
        assert len(single_rows) == 5
        assert summary["mean_percent"] == pytest.approx(100 * np.mean(member_errors))
        assert summary["sample_variance_percentage_points_squared"] == pytest.approx(10000 * np.var(member_errors, ddof=1))
        assert summary["sample_std_percentage_points"] == pytest.approx(100 * np.std(member_errors, ddof=1))
        member_objectives = []
        for seed in opt.SEEDS:
            single = fixture.selected_points[(arm, seed)]
            r = fixture.H @ fixture.prior.decode(single).ravel()**2 - fixture.data["observations"]
            member_objectives.append(.5 * float(r @ r) / float(fixture.data["noise_std"])**2 + .5 * float(single @ single))
        assert expected != pytest.approx(np.mean(member_objectives), rel=1e-4)
    assert artifact_snapshot(fixture.ensemble) == previous_ensemble


def test_global_freeze_waits_for_all_eighty_starts_and_resume_preserves_commits(member_fixture, monkeypatch):
    fixture = member_fixture
    first = opt.search_members(**fixture.args, max_new_starts=79)
    assert first["status"] == "partial" and first["new_starts"] == 79
    assert not (fixture.output / "all_member_candidates_frozen.json").exists()
    assert not (fixture.output / "all_member_means_frozen.json").exists()
    with monkeypatch.context() as guarded:
        guarded.setattr(opt, "MAPObjective", lambda *_: pytest.fail("Partial member search cannot evaluate a PDE candidate"))
        with pytest.raises((FileNotFoundError, ValueError)):
            opt.verify_members(fixture.output, progress=False)
    before = artifact_snapshot(fixture.output / "x1/output")
    committed_starts = {path: value for path, value in before.items() if "/starts/" in path}
    second = opt.search_members(**fixture.args)
    assert second["status"] == "frozen" and second["new_starts"] == 1
    after = artifact_snapshot(fixture.output / "x1/output")
    assert all(after[path] == saved for path, saved in committed_starts.items())
    assert fixture.solver.counters["forward_solves"] == 0
    assert fixture.control["minimize_calls"] == 80


def test_finite_unconverged_member_is_included_and_total_failure_cannot_drop_a_member(member_fixture):
    fixture = member_fixture
    marker = fixture.markers[("output", opt.SEEDS[-1])]
    fixture.control["unconverged_markers"].add(marker)
    assert opt.search_members(**fixture.args)["status"] == "frozen"
    mean = load_npz(fixture.output / "x1/output/mean_map.npz")
    assert mean["selected_starts"].shape == (5,)
    assert mean["selected_starts"][-1] == 1
    np.testing.assert_array_equal(mean["selected_xi"][-1], np.zeros(4))
    _, frozen, _ = opt.read_frozen_member_candidates(fixture.output)
    assert frozen["groups"]["x1/output"]["all_members_converged"] is False
    incomplete_convergence = opt.verify_members(fixture.output, progress=False)["groups"]["x1/output"]
    assert len(incomplete_convergence["member_relative_l2_errors"]) == 5
    assert incomplete_convergence["member_relative_l2_errors"][-1] == pytest.approx(1.)
    assert incomplete_convergence["member_error_statistics"]["complete"] is True

    failed_output = fixture.output.parent / "failed_member"
    fixture.control["failed_markers"].add(marker)
    fixture.solver.counters["forward_solves"] = 0
    assert opt.search_members(**{**fixture.args, "output_dir": failed_output})["status"] == "frozen"
    _, failed, _ = opt.read_frozen_member_candidates(failed_output)
    assert len(failed["groups"]["x1/output"]["members"]) == 5
    assert not (failed_output / "x1/output/mean_map.npz").exists()
    fixture.control["pde_xi"].clear()
    report = opt.verify_members(failed_output, progress=False)
    assert report["verified_groups"] == 1 and len(fixture.control["pde_xi"]) == 1
    assert report["groups"]["x1/output"]["status"] != "verified"
    missing = report["groups"]["x1/output"]
    assert len(missing["member_relative_l2_errors"]) == 5
    assert missing["member_relative_l2_errors"][-1] is None
    assert missing["member_relative_l2_error_mean"] is None
    assert missing["member_relative_l2_error_variance"] is None
    assert missing["member_relative_l2_error_std"] is None
    assert missing["member_error_statistics"]["count"] == 5
    assert missing["member_error_statistics"]["available_members"] == 4
    assert missing["member_error_statistics"]["complete"] is False


def test_completed_member_results_are_read_only_and_detect_mean_tampering(member_fixture, monkeypatch):
    fixture = member_fixture
    opt.search_members(**fixture.args)
    opt.verify_members(fixture.output, progress=False)
    before = artifact_snapshot(fixture.output)
    monkeypatch.setattr(opt, "_source_hashes", lambda: {"updated_reader": "different_producer"})
    monkeypatch.setattr(opt, "_load_models", lambda *_: pytest.fail("Completed result cannot load networks"))
    monkeypatch.setattr(opt, "minimize_newton_cg", lambda *_a, **_k: pytest.fail("Completed result cannot optimize again"))
    monkeypatch.setattr(opt, "MAPObjective", lambda *_a, **_k: pytest.fail("Completed validation cannot solve again"))
    assert opt.search_members(**fixture.args)["new_starts"] == 0
    assert opt.verify_members(fixture.output, progress=False)["verified_groups"] == 2
    assert opt.read_member_true_validation(fixture.output)["verified_groups"] == 2
    assert artifact_snapshot(fixture.output) == before
    with (fixture.output / "x1/output/mean_map.npz").open("ab") as handle:
        handle.write(b"tampered mean")
    with pytest.raises(ValueError, match="SHA256|hash"):
        opt.read_frozen_member_candidates(fixture.output)


@pytest.mark.parametrize("target", ["checkpoint", "comparator"])
def test_changed_training_weight_or_comparator_is_rejected_before_new_work(member_fixture, monkeypatch, target):
    fixture = member_fixture
    opt.search_members(**fixture.args, max_new_starts=0)
    path = (fixture.data_dir / "training/x1/output" / f"seed{opt.SEEDS[0]}" / "best.pt"
            if target == "checkpoint" else fixture.ensemble / "x1/output/map.npz")
    with path.open("ab") as handle:
        handle.write(b"changed frozen input")
    monkeypatch.setattr(opt, "_load_models", lambda *_: pytest.fail("Changed weight must fail authentication"))
    with pytest.raises(ValueError, match="SHA256|hash"):
        opt.search_members(**fixture.args)
    assert fixture.control["minimize_calls"] == 0


def test_resume_repairs_report_after_eighth_start_commits_without_reoptimizing(member_fixture, monkeypatch):
    fixture = member_fixture
    original = opt._group_report
    interrupted = {"once": False}

    def interrupt_after_last_commit(root, records, *args, **kwargs):
        if len(records) == 8 and not interrupted["once"]:
            interrupted["once"] = True
            raise RuntimeError("Simulated interruption after eighth terminal start, before report")
        return original(root, records, *args, **kwargs)

    monkeypatch.setattr(opt, "_group_report", interrupt_after_last_commit)
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        opt.search_members(**fixture.args)
    member = fixture.output / "x1/output" / f"seed{opt.SEEDS[0]}"
    assert len(list((member / "starts").glob("*.json"))) == 8
    assert opt._json(member / "report.json")["completed_starts"] == 7
    starts_before = artifact_snapshot(member / "starts")
    assert fixture.control["minimize_calls"] == 8
    monkeypatch.setattr(opt, "_group_report", original)
    resumed = opt.search_members(**fixture.args, max_new_starts=0)
    assert resumed["status"] == "partial" and resumed["new_starts"] == 0
    assert opt._json(member / "report.json")["completed_starts"] == 8
    assert opt._json(member / "report.json")["selected_start"] == 2
    assert fixture.control["minimize_calls"] == 8
    assert artifact_snapshot(member / "starts") == starts_before
    complete = opt.search_members(**fixture.args)
    assert complete["status"] == "frozen" and complete["new_starts"] == 72
    assert fixture.control["minimize_calls"] == 80


@pytest.mark.parametrize("boundary", ["before_means", "after_first_mean_archive"])
def test_resume_after_global_candidate_freeze_finishes_means_without_new_optimization(member_fixture, monkeypatch, boundary):
    fixture = member_fixture
    with monkeypatch.context() as interrupted:
        if boundary == "before_means":
            interrupted.setattr(opt, "_member_finish_means", lambda *_: (_ for _ in ()).throw(
                RuntimeError("Simulated mean aggregation interruption")))
        else:
            original = opt.atomic_write_json
            def fail_mean_commit(path, value):
                if Path(path).name == "mean_map.json":
                    raise RuntimeError("Simulated mean aggregation interruption")
                return original(path, value)
            interrupted.setattr(opt, "atomic_write_json", fail_mean_commit)
        with pytest.raises(RuntimeError, match="mean aggregation interruption"):
            opt.search_members(**fixture.args)
    assert (fixture.output / "all_member_candidates_frozen.json").exists()
    assert not (fixture.output / "all_member_means_frozen.json").exists()
    assert fixture.control["minimize_calls"] == 80
    before = artifact_snapshot(fixture.output)
    with pytest.raises((FileNotFoundError, ValueError)):
        opt.verify_members(fixture.output, progress=False)
    assert fixture.solver.counters["forward_solves"] == 0
    monkeypatch.setattr(opt, "_load_models", lambda *_: pytest.fail("All 80 committed starts must be reused"))
    result = opt.search_members(**fixture.args)
    assert result["status"] == "frozen" and result["new_starts"] == 0
    assert fixture.control["minimize_calls"] == 80
    after = artifact_snapshot(fixture.output)
    for path, value in before.items():
        if path != "status.json":
            assert after[path] == value
    opt.read_frozen_member_candidates(fixture.output)


@pytest.mark.parametrize("metric", ["member_relative_l2_error_mean", "true_objective"])
def test_report_and_metrics_cannot_jointly_replace_recomputed_statistics_or_PDE_objective(member_fixture, metric):
    fixture = member_fixture
    opt.search_members(**fixture.args)
    report = opt.verify_members(fixture.output, progress=False)
    group = "x1/output"
    report["groups"][group][metric] += 1.
    atomic_write_json(fixture.output / "true_validation" / group / "metrics.json", report["groups"][group])
    atomic_write_json(fixture.output / "true_validation/report.json", report)
    with pytest.raises(ValueError):
        opt.read_member_true_validation(fixture.output)


def test_member_error_statistics_remain_complete_if_auxiliary_mean_PDE_fails(member_fixture, monkeypatch):
    fixture = member_fixture
    opt.search_members(**fixture.args)

    class FailedPDE:
        def __init__(self, *_):
            self.forward_calls = 0

        def value_and_grad(self, _):
            self.forward_calls += 1
            fixture.solver.counters["forward_solves"] += 1
            raise RuntimeError("Deliberate mean-field PDE failure")

    monkeypatch.setattr(opt, "MAPObjective", FailedPDE)
    report = opt.verify_members(fixture.output, progress=False)
    assert report["verified_groups"] == 0
    for record in report["groups"].values():
        assert record["status"] == "PDE_verification_failed"
        assert record["member_error_statistics"]["complete"] is True
        assert record["member_error_statistics"]["available_members"] == 5
        assert record["member_relative_l2_error_mean"] > 1.
        assert record["member_relative_l2_error_variance"] > 0.
        assert record["relative_parameter_l2_to_PDE_MAP"] == pytest.approx(0., abs=1e-14)
    assert opt.read_member_true_validation(fixture.output)["verified_groups"] == 0


@pytest.mark.parametrize("command,planned_PDE", [("search-members", 0), ("run-members", 2)])
def test_member_CLI_default_is_x1_ten_single_networks_and_eighty_starts_without_work(monkeypatch, command, planned_PDE):
    monkeypatch.setattr(opt, "_reference", lambda *_: pytest.fail("A dry run cannot load scientific inputs"))
    monkeypatch.setattr(opt, "_load_models", lambda *_: pytest.fail("A dry run cannot load checkpoints"))
    result = opt.main([command, "--dry-run"])
    assert result["selected_cohort"] == {"scales": [1], "arms": ["output", "diol"]}
    assert result["models_per_group"] == 5 and result["networks_per_objective"] == 1
    assert result["starts_per_member"] == 8 and result["total_starts"] == 80
    assert result["risk"] == 0 and result["planned_mean_field_PDE_calls"] == planned_PDE
    assert result["pde_forward_solves"] == 0 and result["models_loaded"] is False
    assert result["verification_requires_global_freeze"] is True
