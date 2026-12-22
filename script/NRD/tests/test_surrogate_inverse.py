"""Small independent derivative and frozen-search checks; no production runs."""
from pathlib import Path
from copy import deepcopy
from script.NRD.tests.test_evaluate_ensembles import REFERENCE_LOSS
import sys

import numpy as np
import pytest
import torch
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.NRD import optimize_risk as si
from script.NRD.data_utility import (
    GaussianFEMPrior, atomic_write_json, canonical_hash, file_sha256, load_config,
    make_solver, observation_matrix,
)


class DensePrior:
    dimension, shape = 4, (2, 2)

    def __init__(self):
        self.B = np.array([[1., .1, 0., 0.], [.2, .8, 0., 0.], [0., .1, .6, 0.], [0., 0., .1, .9]])

    def decode(self, xi):
        return (self.B @ xi).reshape(self.shape)

    def pullback(self, field_gradient):
        return self.B.T @ np.asarray(field_gradient).reshape(-1)


class ToyModel(torch.nn.Module):
    def __init__(self, scale, nonlinear=True):
        super().__init__()
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float64))
        self.nonlinear = nonlinear

    def forward(self, a):
        return self.scale * (torch.sin(a) + .1 * a.square() if self.nonlinear else a)


def test_mean_objective_whitening_gradient_exact_hessian_and_GN():
    prior = DensePrior()
    models = [ToyModel(value) for value in (.2, .7, 1.1, 1.5, 2.0)]
    H = np.array([[.2, .1, .3, .4], [.5, 0., .3, .2]])
    y, sigma = np.array([.2, -.4]), .3
    objective = si.SurrogateMAPObjective(models, prior, H, y, sigma)
    xi = np.array([.1, -.2, .05, .3])
    direction = np.array([.3, .2, -.1, .4])
    x = torch.tensor(xi, requires_grad=True, dtype=torch.float64)
    B, h, target = map(lambda a: torch.tensor(a, dtype=torch.float64), (prior.B, H, y))

    def observation(v):
        a = (B @ v).reshape(1, 2, 2)
        return h @ torch.stack([model(a) for model in models]).mean(0).reshape(-1)

    def cost(v):
        return .5 * ((observation(v) - target) / sigma).square().sum() + .5 * v.square().sum()

    expected_value = cost(x)
    expected_gradient = torch.autograd.grad(expected_value, x)[0].detach().numpy()
    value, gradient = objective.value_and_grad(xi)
    assert value == pytest.approx(float(expected_value.detach()), rel=1e-13)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=2e-13, atol=2e-13)
    hessian = torch.autograd.functional.hessian(cost, x).detach().numpy()
    exact = objective.linearize_hessian(xi)
    np.testing.assert_allclose(exact(direction), hessian @ direction, rtol=3e-13, atol=3e-13)
    jacobian = torch.autograd.functional.jacobian(observation, x).detach().numpy()
    gn = objective.linearize_hessian(xi, gauss_newton=True)
    expected_gn = np.eye(4) + jacobian.T @ jacobian / sigma**2
    np.testing.assert_allclose(gn(direction), expected_gn @ direction, rtol=3e-13, atol=3e-13)
    assert direction @ gn(direction) >= direction @ direction
    eps = 1e-5
    finite_difference = (objective.value_and_grad(xi + eps * direction)[1] -
                         objective.value_and_grad(xi - eps * direction)[1]) / (2 * eps)
    np.testing.assert_allclose(exact(direction), finite_difference, rtol=1e-8, atol=1e-9)
    # A closure must retain its original center after line-search evaluations.
    objective.value_and_grad(xi + .4)
    np.testing.assert_allclose(exact(direction), hessian @ direction, rtol=3e-13, atol=3e-13)


def test_cross_member_terms_cancel_for_opposite_linear_models():
    prior = DensePrior()
    objective = si.SurrogateMAPObjective([ToyModel(1., False), ToyModel(-1., False)], prior,
                                         sparse.eye(4), np.ones(4), .1)
    xi, direction = np.arange(4) * .1, np.ones(4)
    value, gradient = objective.value_and_grad(xi)
    assert value == pytest.approx(200 + .5 * xi @ xi)
    np.testing.assert_array_equal(gradient, xi)
    np.testing.assert_array_equal(objective.linearize_hessian(xi, gauss_newton=True)(direction), direction)
    np.testing.assert_array_equal(objective.linearize_hessian(xi)(direction), direction)


def test_precision_and_noise_fail_early():
    with pytest.raises(ValueError, match="float64"):
        si.SurrogateMAPObjective([ToyModel(1.).float()], DensePrior(), np.eye(4), np.zeros(4), .1)
    for sigma in (0., -1., np.inf, np.nan, 1e200, 1e-200):
        with pytest.raises(ValueError, match="variance"):
            si.SurrogateMAPObjective([ToyModel(1.)], DensePrior(), np.eye(4), np.zeros(4), sigma)


def test_physical_FNO_fft_HVP_and_normalization_chain_rule():
    from src.fno2d import FNO2d
    from script.NRD.train_utility import PhysicalFNO2d
    config = load_config()
    config["pde"]["cells_per_axis"] = 3
    config["inverse"]["parameter_dimension"] = 16
    solver = make_solver(config)
    prior = GaussianFEMPrior(solver, config)
    torch.manual_seed(13)
    models = [PhysicalFNO2d(FNO2d(width=2, modes_x=2, modes_y=2, layers=1, padding=1, projection_width=3).double(),
              {"input_mean": .3, "input_scale": 1.7, "output_mean": .02, "output_scale": .8}) for _ in range(2)]
    H = observation_matrix(solver.nodes, np.array([[.4, .3], [.7, .6]]))
    objective = si.SurrogateMAPObjective(models, prior, H, np.array([.05, .07]), .02)
    rng = np.random.default_rng(14)
    xi, direction, other = rng.normal(size=(3, 16)) * .1
    _, gradient = objective.value_and_grad(xi)
    h = 2e-5
    difference = (objective.value_and_grad(xi + h * direction)[0] - objective.value_and_grad(xi - h * direction)[0]) / (2 * h)
    assert gradient @ direction == pytest.approx(difference, rel=2e-7, abs=2e-9)
    exact = objective.linearize_hessian(xi)
    product = exact(direction)
    difference = (objective.value_and_grad(xi + h * direction)[1] - objective.value_and_grad(xi - h * direction)[1]) / (2 * h)
    np.testing.assert_allclose(product, difference, rtol=2e-6, atol=2e-8)
    assert other @ product == pytest.approx(direction @ exact(other), rel=2e-9, abs=1e-10)
    gn = objective.linearize_hessian(xi, gauss_newton=True)
    assert direction @ gn(direction) >= direction @ direction - 1e-12
    assert solver.counters["forward_solves"] == 0


def test_completed_member_checkpoint_loader_preserves_physical_float64(tmp_path):
    from src.fno2d import FNO2d
    from script.NRD.train_utility import PhysicalFNO2d
    core = FNO2d(width=2, modes_x=2, modes_y=2, layers=1, padding=1, projection_width=3)
    model = PhysicalFNO2d(core, {"input_mean": .2, "input_scale": 1.3, "output_mean": .02, "output_scale": .7})
    protocol = {"scale": 1, "arm": "output", "seed": si.SEEDS[0], "epochs": 2}
    digest = canonical_hash(protocol)
    checkpoint = {"schema_version": 1, "kind": "NRD_FNO2d", "model_config": core.config(),
                  "normalization": model.normalization, "model_state": model.state_dict(),
                  "protocol": protocol, "protocol_hash": digest, "epoch": 1, "validation": {}}
    path = tmp_path / "best.pt"
    torch.save(checkpoint, path)
    members = [{"file": str(path), "sha256": file_sha256(path), "protocol": protocol, "protocol_hash": digest}]
    loaded = si._load_models(members, "cpu")
    assert len(loaded) == 1
    assert all(parameter.dtype == torch.float64 for parameter in loaded[0].parameters())
    inputs = torch.linspace(-.3, .4, 16, dtype=torch.float64).reshape(1, 4, 4)
    expected = model.double()(inputs)
    torch.testing.assert_close(loaded[0](inputs), expected, rtol=0, atol=0)


@pytest.fixture
def search_fixture(tmp_path, monkeypatch):
    data_dir = tmp_path / "data/NRD/data" / si.DEFAULT_DATA.name
    training = data_dir.parent / "fno/training"
    output = tmp_path / "smoke_search"
    config = load_config()
    config["pde"]["cells_per_axis"] = 2
    config["inverse"]["parameter_dimension"] = 9
    solver = make_solver(config)
    prior = GaussianFEMPrior(solver, config)
    initial = si.build_initial_points(prior, config["seed"])
    H = observation_matrix(solver.nodes, np.array([[.5, .5]]))
    data = {"observations": np.array([.1]), "noise_std": np.asarray(.2),
            "log_diffusivity": np.ones((3, 3)) * .1, "state": np.zeros((3, 3)),
            "clean_observations": np.array([.1])}
    pde_map = {"xi": np.zeros(9), "log_diffusivity": np.zeros((3, 3)), "state": np.zeros((3, 3))}
    identity = {"data_dir": str(data_dir), "reference_dir": str(data_dir / "reference")}
    bundle = (config, data, solver, prior, initial, H, pde_map, identity)
    monkeypatch.setattr(si, "_reference", lambda *_: bundle)
    atomic_write_json(data_dir / "triples_manifest.json", {"test": "tiny_fixture"})
    atomic_write_json(data_dir / "triples_protocol.json", {"protocol_hash": "tiny_fixture"})
    fingerprint = {"manifest_sha256": file_sha256(data_dir / "triples_manifest.json"),
                   "protocol_sha256": file_sha256(data_dir / "triples_protocol.json"), "protocol_hash": "tiny_fixture"}
    monkeypatch.setattr(si, "authenticate_dataset", lambda _: ({}, config, fingerprint))
    for seed in si.SEEDS:
        root = training / "x1/output" / f"seed{seed}"
        root.mkdir(parents=True)
        (root / "best.pt").write_bytes(f"toy checkpoint {seed}".encode())
        protocol = {"scale": 1, "arm": "output", "seed": seed, "epochs": 2,
                    "dataset_fingerprint": fingerprint, "training_config": {}}
        digest = canonical_hash(protocol)
        atomic_write_json(root / "protocol.json", {"protocol": protocol, "protocol_hash": digest})
        atomic_write_json(root / "metrics.json", {"status": "complete", "epochs": 2, "completed_epochs": 2,
            "best_checkpoint": "best.pt", "best_checkpoint_sha256": file_sha256(root / "best.pt"), "protocol_hash": digest})
    monkeypatch.setattr(si, "_load_models", lambda *_: [ToyModel(.1, False) for _ in si.SEEDS])
    return data_dir, output, solver


def test_search_freezes_all_starts_before_verify_and_resumes_without_PDE(search_fixture, monkeypatch):
    data_dir, output, solver = search_fixture
    arguments = dict(data_dir=data_dir, output_dir=output, scales=[1], arms=["output"],
                     allow_incomplete_training=True, maxiter=10, gtol=1e-8, progress=False)
    original = solver.solve
    with monkeypatch.context() as context:
        context.setattr(solver, "solve", lambda *_: (_ for _ in ()).throw(AssertionError("Search cannot solve PDE")))
        result = si.search(**arguments, max_new_starts=3)
        assert result["status"] == "partial"
        assert not (output / "all_candidates_frozen.json").exists()
        with pytest.raises(FileNotFoundError):
            si.verify(output, progress=False)
        result = si.search(**arguments)
        assert result["status"] == "frozen" and result["new_starts"] == 5
        protocol, frozen, _ = si.read_frozen_candidates(output)
        assert protocol["formal_experiment"] is False
        assert frozen["pde_evaluations_during_search"] == 0
        assert si.search(**arguments)["new_starts"] == 0
    assert solver.solve == original
    frozen_bytes = (output / "all_candidates_frozen.json").read_bytes()
    report = si.verify(output, progress=False)
    assert report["verified_groups"] == 1 and report["total_forward_solves"] == 1
    assert report["selection_changed"] is False
    assert si.read_true_validation(output)["verified_groups"] == 1
    assert (output / "all_candidates_frozen.json").read_bytes() == frozen_bytes
    calls = solver.counters["forward_solves"]
    si.verify(output, progress=False)
    assert solver.counters["forward_solves"] == calls
    with (output / "x1/output/map.npz").open("ab") as handle:
        handle.write(b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        si.read_frozen_candidates(output)


def test_formal_search_rejects_short_training_before_loading_models(search_fixture, monkeypatch):
    data_dir, _, solver = search_fixture
    monkeypatch.setattr(si, "_load_models", lambda *_: pytest.fail("No models should load"))
    with pytest.raises(ValueError, match="500"):
        si.search(data_dir, data_dir.parent / "formal", scales=[1], arms=["output", "diol"], progress=False)
    assert solver.counters["forward_solves"] == 0


def test_moved_map_reuses_both_training_roots_and_checks_old_hashes(search_fixture, monkeypatch):
    data_dir, _, _ = search_fixture
    _formal_training_fixture(data_dir)
    legacy = data_dir / "gaussian_reference_v2"
    legacy.mkdir()
    training = data_dir / "training"
    baseline = data_dir.parent / "fno/training"
    previous = legacy / "training_gaussian_reference_v2"
    training.rename(previous)
    baseline.rename(training)
    old_results = legacy / "optimization_map_x1_8starts"
    args = dict(data_dir=data_dir, scales=[1], maxiter=10, gtol=1e-8, progress=False)
    si.search(**args, output_dir=old_results, training_dir=previous, baseline_training_dir=training)
    original = (old_results / "protocol.json").read_bytes()
    training.rename(baseline)
    previous.rename(training)
    results = data_dir / old_results.name
    old_results.rename(results)
    monkeypatch.setattr(si, "_load_models", lambda *_: pytest.fail("Completed MAP must not rerun"))
    assert si.search(**args)["new_starts"] == 0
    stored, _, _ = si.read_frozen_candidates(results)
    assert stored["model_selection"]["training_root"] == str(previous)
    assert si.local_search_protocol(stored)["model_selection"] == si.selection_metadata(training, baseline)
    assert (results / "protocol.json").read_bytes() == original
    (baseline / f"x1/output/seed{si.SEEDS[0]}/best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        si.read_frozen_candidates(results)


def _formal_training_fixture(data_dir, scales=(1,)):
    """CPU toy checkpoints with realistic complete-training authentication."""
    training = data_dir.parent / "fno/training"
    templates = {seed: (si._json(training / "x1/output" / f"seed{seed}" / "protocol.json")["protocol"],
                        (training / "x1/output" / f"seed{seed}" / "best.pt").read_bytes()) for seed in si.SEEDS}
    for scale in scales:
        for arm in si.ARMS:
            for seed in si.SEEDS:
                protocol, contents = templates[seed]
                protocol = deepcopy(protocol)
                protocol.update(scale=scale, arm=arm, epochs=500)
                triples = si.scaled_triple_count(1024, scale)
                protocol.update(training_samples=triples * (3 if arm == "output" else 1),
                                training_forward_labels=3 * triples)
                protocol["training_config"].update(base_diol_triples=1024, loss=REFERENCE_LOSS.copy())
                digest = canonical_hash(protocol)
                arm_root = training if arm == "output" else data_dir / "training"
                root = arm_root / f"x{si.scale_label(scale)}" / arm / f"seed{seed}"
                root.mkdir(parents=True, exist_ok=True)
                (root / "best.pt").write_bytes(contents)
                atomic_write_json(root / "protocol.json", {"protocol": protocol, "protocol_hash": digest})
                atomic_write_json(root / "metrics.json", {"status": "complete", "epochs": 500, "completed_epochs": 500,
                    "best_checkpoint": "best.pt", "best_checkpoint_sha256": file_sha256(root / "best.pt"), "protocol_hash": digest})


@pytest.mark.parametrize("scale", [0.25, 0.5, 1])
def test_formal_selected_cohort_waits_for_both_eight_start_groups_then_verifies(search_fixture, monkeypatch, scale):
    data_dir, _, solver = search_fixture
    _formal_training_fixture(data_dir, scales=(scale,))
    label = si.scale_label(scale)
    output = data_dir.parent / f"optimization_map_x{label}_8starts"
    args = dict(data_dir=data_dir, output_dir=output, scales=[scale], arms=["diol", "output"],
                maxiter=10, gtol=1e-8, progress=False)
    with monkeypatch.context() as context:
        context.setattr(solver, "solve", lambda *_: pytest.fail("Formal search must not call the PDE"))
        first = si.search(**args, max_new_starts=8)
        assert first["status"] == "partial" and first["formal_experiment"] is True
        assert not (output / "all_candidates_frozen.json").exists()
        with pytest.raises(FileNotFoundError):
            si.verify(output, progress=False)
        second = si.search(**args)
        assert second["new_starts"] == 8 and second["status"] == "frozen"
        protocol, frozen, _ = si.read_frozen_candidates(output)
        assert protocol["selected_cohort"] == {"scales": [scale], "arms": ["output", "diol"]}
        assert protocol["expected_groups"] == [f"x{label}/output", f"x{label}/diol"]
        assert frozen["formal_experiment"] is True
        for group in protocol["expected_groups"]:
            assert [member["seed"] for member in protocol["members"][group]] == list(si.SEEDS)
            for member in protocol["members"][group]:
                assert member["protocol"]["training_forward_labels"] == int(3072 * scale)
                assert member["protocol"]["training_samples"] == int((1024 if group.endswith("diol") else 3072) * scale)
            report = si._json(output / group / "report.json")
            assert [start["id"] for start in report["starts"]] == list(range(8))
        assert not (output / "x2").exists()
    protocol_bytes = (output / "protocol.json").read_bytes()
    freeze_bytes = (output / "all_candidates_frozen.json").read_bytes()
    verification = si.verify(output, progress=False)
    assert verification["formal_experiment"] is True
    assert verification["verified_groups"] == verification["total_forward_solves"] == 2
    assert verification["selection_changed"] is False
    assert (output / "protocol.json").read_bytes() == protocol_bytes
    assert (output / "all_candidates_frozen.json").read_bytes() == freeze_bytes
    # Completed runs remain read-only when producer implementation changes;
    # their historical source hashes are not rewritten.
    monkeypatch.setattr(si, "_source_hashes", lambda: {"new_reader": "different_source"})
    assert si.search(**args)["new_starts"] == 0
    before = solver.counters["forward_solves"]
    assert si.verify(output, progress=False)["verified_groups"] == 2
    assert solver.counters["forward_solves"] == before
    assert (output / "protocol.json").read_bytes() == protocol_bytes
    assert (output / "all_candidates_frozen.json").read_bytes() == freeze_bytes


def test_formal_single_arm_rejected_before_loading_reference(search_fixture, monkeypatch):
    data_dir, _, _ = search_fixture
    monkeypatch.setattr(si, "_reference", lambda *_: pytest.fail("Single-arm formal run must fail immediately"))
    with pytest.raises(ValueError, match="both output and diol"):
        si.search(data_dir, data_dir.parent / "formal", scales=[1], arms=["diol"], progress=False)


def test_formal_x1_requires_all_five_completed_members_of_both_arms(search_fixture):
    data_dir, _, _ = search_fixture
    _formal_training_fixture(data_dir)
    metrics_path = data_dir / "training/x1/diol" / f"seed{si.SEEDS[-1]}" / "metrics.json"
    metrics = si._json(metrics_path)
    metrics["completed_epochs"] = 499
    atomic_write_json(metrics_path, metrics)
    output = data_dir.parent / "formal_incomplete"
    with pytest.raises(ValueError, match="incomplete"):
        si.search(data_dir, output, scales=[1], arms=si.ARMS, progress=False)
    assert not output.exists()
    metrics_path.unlink()
    with pytest.raises(FileNotFoundError):
        si.search(data_dir, output, scales=[1], arms=si.ARMS, progress=False)
    assert not output.exists()


def test_current_formal_and_smoke_freezes_require_explicit_cohorts():
    cohort, groups = si._cohort(si.SCALES, si.ARMS, formal=True)
    assert cohort["scales"] == [.25, .5, 1, 2] and len(groups) == 8
    members = {}
    for group in groups:
        scale, arm = si._group_identity(group)
        members[group] = [{"seed": seed, "protocol": {"scale": scale, "arm": arm,
            "seed": seed, "epochs": 500, "training_config": {"base_diol_triples": 1024, "loss": REFERENCE_LOSS.copy()},
            "training_samples": int((1024 if arm == "diol" else 3072) * scale),
            "training_forward_labels": int(3072 * scale)}} for seed in si.SEEDS]
    protocol = {"formal_experiment": True, "expected_groups": groups, "members": members,
                "selected_cohort": cohort}
    frozen = {"formal_experiment": True, "groups": dict.fromkeys(groups), "selected_cohort": cohort}
    si._check_frozen_cohort(protocol, frozen)
    missing = deepcopy(protocol)
    missing.pop("selected_cohort")
    with pytest.raises(ValueError, match="explicit selected cohort"):
        si._check_frozen_cohort(missing, frozen)
    incomplete = deepcopy(frozen)
    incomplete["groups"].pop(groups[-1])
    with pytest.raises(ValueError, match="Not all planned"):
        si._check_frozen_cohort(protocol, incomplete)
    smoke_cohort, smoke_groups = si._cohort([.25], ["output"], formal=False)
    smoke = {"formal_experiment": False, "expected_groups": smoke_groups,
             "members": {smoke_groups[0]: members[smoke_groups[0]]}, "selected_cohort": smoke_cohort}
    si._check_frozen_cohort(smoke, {"formal_experiment": False, "groups": {smoke_groups[0]: None},
                                  "selected_cohort": smoke_cohort})


@pytest.mark.parametrize("scale", [True, False, float("nan"), float("inf"), -float("inf"), 0, .125, 1.5, 16, "0.5"])
def test_invalid_scale_is_rejected_before_reference(scale, search_fixture, monkeypatch):
    data_dir, _, _ = search_fixture
    monkeypatch.setattr(si, "_reference", lambda *_: pytest.fail("Invalid scale must fail before reference loading"))
    with pytest.raises(ValueError, match="Scale"):
        si.search(data_dir, data_dir.parent / "invalid_scale", scales=[scale], progress=False)


def test_scales_use_canonical_paths_and_cli_accepts_quarter(monkeypatch):
    selected, groups = si._cohort([1.0, .5, .25], si.ARMS, formal=True)
    assert selected == {"scales": [.25, .5, 1], "arms": ["output", "diol"]}
    assert groups == ["x0.25/output", "x0.25/diol", "x0.5/output", "x0.5/diol", "x1/output", "x1/diol"]
    assert type(selected["scales"][2]) is int
    with pytest.raises(ValueError, match="unique"):
        si._cohort([1, 1.0], si.ARMS, formal=True)
    with pytest.raises(ValueError, match="Noncanonical"):
        si._group_identity("x1.0/output")
    monkeypatch.setattr(si, "search", lambda **kwargs: kwargs["scales"])
    assert si.main(["search", "--scales", ".5", "1.0"]) == [.5, 1]
    assert si.main(["search", "--scales", ".25", ".5", "1.0", "2"]) == [.25, .5, 1, 2]
    assert si.main(["search"]) == [.25, .5, 1, 2]


def test_default_map_paths_always_name_the_selected_cohort(tmp_path):
    assert si._default_output(tmp_path, si.SCALES) == tmp_path / "optimization_map_8starts"
    assert si._default_output(tmp_path, [1.0]) == tmp_path / "optimization_map_x1_8starts"
    assert si._default_output(tmp_path, [.25, .5]) == tmp_path / "optimization_map_x0.25_x0.5_8starts"
    assert si._default_output(tmp_path, [8, 1., 4, 2]) == tmp_path / "optimization_map_x1_x2_x4_x8_8starts"
    assert si.DEFAULT_OUTPUT == si._default_output(si.DEFAULT_DATA, si.SCALES)
    assert si.DEFAULT_MEMBER_PREDICTIONS == si.DEFAULT_DATA / "member_predictions_at_ensemble_map"


def test_search_without_output_uses_selected_cohort_under_explicit_data_root(search_fixture, monkeypatch):
    data_dir, _, _ = search_fixture
    _formal_training_fixture(data_dir, scales=(1,))
    monkeypatch.setattr(si, "_load_models", lambda *a: pytest.fail("Zero-start plan cannot load models"))
    result = si.search(data_dir, scales=[1.0], max_new_starts=0, progress=False)
    expected = data_dir / "optimization_map_x1_8starts"
    assert result["output_dir"] == str(expected)
    assert (expected / "protocol.json").is_file()
    assert not (data_dir / "optimization_map_8starts").exists()
    assert not (data_dir / "optimization_map_x0.25_x0.5_x1_x2_8starts").exists()


@pytest.mark.parametrize("arm,key,value", [
    ("diol", "training_samples", 1024),
    ("output", "training_samples", 512),
    ("diol", "training_forward_labels", 3072),
    ("output", "training_forward_labels", None),
    ("output", "training_samples", 1536.0),
])
def test_formal_half_rejects_wrong_or_missing_budget_before_search(search_fixture, monkeypatch, arm, key, value):
    data_dir, _, _ = search_fixture
    _formal_training_fixture(data_dir, scales=(.5,))
    arm_root = data_dir.parent / "fno/training" if arm == "output" else data_dir / "training"
    root = arm_root / "x0.5" / arm / f"seed{si.SEEDS[-1]}"
    envelope = si._json(root / "protocol.json")
    if value is None:
        del envelope["protocol"][key]
    else:
        envelope["protocol"][key] = value
    envelope["protocol_hash"] = canonical_hash(envelope["protocol"])
    metrics = si._json(root / "metrics.json")
    metrics["protocol_hash"] = envelope["protocol_hash"]
    atomic_write_json(root / "protocol.json", envelope)
    atomic_write_json(root / "metrics.json", metrics)
    monkeypatch.setattr(si, "_load_models", lambda *_: pytest.fail("Invalid training budget cannot start MAP"))
    output = data_dir.parent / "invalid_half_budget"
    with pytest.raises(ValueError, match=key):
        si.search(data_dir, output, scales=[.5], progress=False)
    assert not output.exists()


def test_formal_quarter_rejects_half_budget_before_search(search_fixture, monkeypatch):
    data_dir, _, _ = search_fixture
    _formal_training_fixture(data_dir, scales=(.25,))
    root = data_dir / "training/x0.25/diol" / f"seed{si.SEEDS[-1]}"
    envelope = si._json(root / "protocol.json")
    envelope["protocol"].update(training_samples=512, training_forward_labels=1536)
    envelope["protocol_hash"] = canonical_hash(envelope["protocol"])
    metrics = si._json(root / "metrics.json")
    metrics["protocol_hash"] = envelope["protocol_hash"]
    atomic_write_json(root / "protocol.json", envelope)
    atomic_write_json(root / "metrics.json", metrics)
    monkeypatch.setattr(si, "_load_models", lambda *_: pytest.fail("Wrong quarter budget cannot start MAP"))
    output = data_dir.parent / "invalid_quarter_budget"
    with pytest.raises(ValueError, match="training_samples=256"):
        si.search(data_dir, output, scales=[.25], progress=False)
    assert not output.exists()


def test_formal_cohort_cannot_expand_a_partial_result_in_place(search_fixture):
    data_dir, _, _ = search_fixture
    _formal_training_fixture(data_dir, scales=(1, 2))
    output = data_dir.parent / "formal_plan"
    si.search(data_dir, output, scales=[1], arms=si.ARMS, max_new_starts=0, progress=False)
    before = (output / "protocol.json").read_bytes()
    with pytest.raises(ValueError, match="protocol changed"):
        si.search(data_dir, output, scales=[1, 2], arms=si.ARMS, max_new_starts=0, progress=False)
    assert (output / "protocol.json").read_bytes() == before


def test_failed_starts_are_frozen_without_replacement_or_true_selection(search_fixture, monkeypatch):
    class NonfiniteModel(torch.nn.Module):
        def forward(self, value):
            return value * float("nan")
    data_dir, output, solver = search_fixture
    monkeypatch.setattr(si, "_load_models", lambda *_: [NonfiniteModel() for _ in si.SEEDS])
    result = si.search(data_dir, output, scales=[1], arms=["output"], allow_incomplete_training=True,
                       maxiter=2, progress=False)
    assert result["new_starts"] == 8 and result["status"] == "frozen"
    _, frozen, _ = si.read_frozen_candidates(output)
    assert frozen["groups"]["x1/output"]["selected_start"] is None
    report = si.verify(output, progress=False)
    assert report["groups"]["x1/output"]["status"] == "no_finite_surrogate_candidate"
    assert report["total_forward_solves"] == solver.counters["forward_solves"] == 0
