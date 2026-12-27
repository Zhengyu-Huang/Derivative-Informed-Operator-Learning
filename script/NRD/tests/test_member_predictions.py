"""CPU-only posthoc prediction tests with real file/array authentication."""
from pathlib import Path
import shutil
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.NRD import map_predictions, optimize_risk as opt
from script.NRD.data_utility import (
    atomic_write_json, atomic_write_npz, canonical_hash, file_sha256,
    load_config, load_npz, make_solver, observation_matrix,
)


@pytest.fixture
def prediction_fixture(tmp_path, monkeypatch):
    config = load_config()
    config["pde"]["cells_per_axis"] = 3
    config["inverse"]["parameter_dimension"] = 16
    solver = make_solver(config)
    coordinates = np.array([[.5, 1 / 3], [1 / 3, .5]])
    H = observation_matrix(solver.nodes, coordinates)
    base = np.zeros((4, 4)); base[1:3, 1:3] = [[2., 3.], [4., 5.]]
    sign = np.zeros((4, 4)); sign[1:3, 1:3] = [[1., -1.], [-1., 1.]]
    states = base[None] + np.arange(-2., 3.)[:, None, None] * sign
    field = np.linspace(-.2, .3, 16).reshape(4, 4)
    data = {"observations": np.array([2.5, 2.1]), "noise_std": np.array(.2),
            "observation_coordinates": coordinates}
    root, output = tmp_path / "ensemble", tmp_path / "predictions"
    identity = {"data_dir": str(tmp_path / "data"), "reference_dir": str(tmp_path / "reference")}
    prior = SimpleNamespace(decode=lambda xi: np.asarray(xi).reshape(4, 4))
    context = (config, data, solver, prior, {}, H, {}, identity)
    monkeypatch.setattr(map_predictions, "_reference", lambda *_: context)
    group = "x1/output"
    members = []
    for seed in opt.SEEDS:
        directory = tmp_path / "training" / f"seed{seed}"
        directory.mkdir(parents=True)
        checkpoint = directory / "best.pt"; checkpoint.write_bytes(f"checkpoint-{seed}".encode())
        training = {"scale": 1, "arm": "output", "seed": seed, "epochs": 2}
        metrics = directory / "metrics.json"; atomic_write_json(metrics, {"status": "complete"})
        members.append({"seed": seed, "file": str(checkpoint), "sha256": file_sha256(checkpoint),
                        "protocol": training, "protocol_hash": canonical_hash(training),
                        "metrics_file": str(metrics), "metrics_sha256": file_sha256(metrics)})
    cohort = {"scales": [1], "arms": ["output"]}
    protocol = {"expected_groups": [group], "formal_experiment": False, "reference": identity,
                "selected_cohort": cohort,
                "dataset_fingerprint": {"manifest_sha256": "fixture"}, "members": {group: members}}
    digest = canonical_hash(protocol)
    atomic_write_json(root / "protocol.json", {"protocol": protocol, "protocol_hash": digest})
    candidate = {"xi": field.ravel(), "log_diffusivity": field, "surrogate_state": base,
                 "predicted_observations": H @ base.ravel(), "selected_start": np.array(2, dtype=np.int64)}
    atomic_write_npz(root / group / "map.npz", **candidate)
    frozen = {"protocol_hash": digest, "formal_experiment": False, "selected_cohort": cohort,
              "groups": {group: {"selected_start": 2, "map_file": f"{group}/map.npz",
                                  "files": {f"{group}/map.npz": file_sha256(root / group / "map.npz")}}}}
    freeze_hash = canonical_hash(frozen)
    atomic_write_json(root / "all_candidates_frozen.json", {"freeze": frozen, "freeze_hash": freeze_hash})
    pde = {"xi": field.ravel(), "log_diffusivity": field, "state": 1.25 * base,
           "predicted_observations": H @ (1.25 * base).ravel()}
    atomic_write_npz(root / "true_validation" / group / "pde_check.npz", **pde)
    validation = {"freeze_hash": freeze_hash, "reference": identity}
    validation_hash = canonical_hash(validation)
    record = {"protocol_hash": validation_hash, "selected_start": 2, "selection_changed": False,
              "status": "verified", "file": "pde_check.npz",
              "sha256": file_sha256(root / "true_validation" / group / "pde_check.npz")}
    atomic_write_json(root / "true_validation" / group / "metrics.json", record)
    atomic_write_json(root / "true_validation/protocol.json", {"protocol": validation, "protocol_hash": validation_hash})
    atomic_write_json(root / "true_validation/report.json", {"protocol_hash": validation_hash,
        "freeze_hash": freeze_hash, "status": "complete", "selection_changed": False, "groups": {group: record}})
    calls = []

    class Model(torch.nn.Module):
        def __init__(self, index):
            super().__init__(); self.index = index
            self.register_buffer("state", torch.tensor(states[index], dtype=torch.float64))

        def forward(self, value):
            assert not torch.is_grad_enabled() and value.dtype == torch.float64
            np.testing.assert_array_equal(value[0].numpy(), field)
            calls.append(self.index)
            return self.state[None].clone()

    monkeypatch.setattr(map_predictions, "_load_models", lambda selected, device: [Model(opt.SEEDS.index(item["seed"])) for item in selected])
    monkeypatch.setattr(opt, "minimize_newton_cg", lambda *_args, **_kwargs: pytest.fail("No optimization allowed"))
    monkeypatch.setattr(opt, "MAPObjective", lambda *_args, **_kwargs: pytest.fail("No PDE objective allowed"))
    return SimpleNamespace(root=root, output=output, group=group, solver=solver, H=H, states=states,
                           base=base, sign=sign, data=data, pde=pde, calls=calls, members=members)


def test_five_physical_predictions_pointwise_ddof1_and_observe_before_std(prediction_fixture):
    f = prediction_fixture
    report = opt.export_member_predictions([f.root], f.output, progress=False)
    assert f.calls == list(range(5))
    assert report["member_forward_calls"] == 5
    assert report["gradient_calls"] == report["optimization_calls"] == report["pde_forward_solves"] == 0
    record = report["groups"][f.group]
    arrays = load_npz(f.output / record["arrays_file"])
    np.testing.assert_array_equal(arrays["member_states"], f.states)
    np.testing.assert_array_equal(arrays["mean_state"], f.base)
    np.testing.assert_allclose(arrays["state_sample_variance"], 2.5 * f.sign**2)
    np.testing.assert_allclose(arrays["state_sample_std"], np.sqrt(2.5) * np.abs(f.sign))
    # Opposite signs at the interpolated nodes cancel in H u_m. H std(u)
    # remains positive, so these distinguish the two observation definitions.
    np.testing.assert_allclose(arrays["observation_sample_std"], 0, atol=1e-14)
    assert np.linalg.norm(f.H @ arrays["state_sample_std"].ravel()) > 1
    expected = np.sqrt(opt.l2_norm_squared(arrays["state_sample_std"], f.solver)
                       / opt.l2_norm_squared(f.pde["state"], f.solver))
    assert record["state_prediction_std_relative_l2"] == pytest.approx(expected)
    assert record["mean_state_relative_l2_to_PDE_at_input"] == pytest.approx(.2)
    for member, state in zip(record["members"], f.states):
        residual = (f.H @ state.ravel() - f.data["observations"]) / float(f.data["noise_std"])
        assert member["data_misfit"] == pytest.approx(.5 * residual @ residual)
    assert opt.read_member_predictions(f.output)[1] == report
    assert f.solver.counters["forward_solves"] == 0


def test_completed_export_and_reader_reuse_zero_compute_and_preserve_bytes(prediction_fixture, monkeypatch):
    f = prediction_fixture
    report = opt.export_member_predictions([f.root], f.output, progress=False)
    before = {str(p): (file_sha256(p), p.stat().st_mtime_ns) for p in f.output.rglob("*") if p.is_file()}
    monkeypatch.setattr(map_predictions, "_load_models", lambda *_: pytest.fail("No model reload on completed reuse"))
    assert opt.export_member_predictions([f.root], f.output, progress=False) == report
    assert opt.read_member_predictions(f.output)[1] == report
    assert before == {str(p): (file_sha256(p), p.stat().st_mtime_ns) for p in f.output.rglob("*") if p.is_file()}


def test_moved_predictions_authenticate_original_protocol_then_locate_flat_map(prediction_fixture, monkeypatch):
    f = prediction_fixture
    data = f.root.parent / "data/NRD/data" / opt.DEFAULT_DATA.name
    legacy = data / "gaussian_reference_v2/optimization_map_8starts"
    current = data / "optimization_map_8starts"
    shutil.copytree(f.root, legacy)
    report = opt.export_member_predictions([legacy], f.output, progress=False)
    legacy.rename(current)
    before = (f.output / "protocol.json").read_bytes()
    monkeypatch.setattr(map_predictions, "_load_models", lambda *_: pytest.fail("Reusing old predictions must not run inference"))
    protocol, saved = opt.read_member_predictions(f.output)
    assert saved == report
    assert protocol["specification"]["source_roots"] == [str(legacy)]
    assert saved["protocol_hash"] == canonical_hash(protocol)
    assert opt.export_member_predictions([current], f.output, progress=False) == report
    assert (f.output / "protocol.json").read_bytes() == before
    (current / f.group / "map.npz").write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA256"):
        opt.read_member_predictions(f.output)


def test_partial_committed_group_resumes_without_forward(prediction_fixture, monkeypatch):
    f = prediction_fixture
    report = opt.export_member_predictions([f.root], f.output, progress=False)
    (f.output / "report.json").unlink()
    monkeypatch.setattr(map_predictions, "_load_models", lambda *_: pytest.fail("Committed group must not repeat"))
    assert opt.export_member_predictions([f.root], f.output, progress=False) == report


def test_uncommitted_archive_and_source_directories_are_never_overwritten(prediction_fixture):
    f = prediction_fixture
    for output in (f.root, f.root / "new", Path(f.members[0]["file"]).parent / "new"):
        with pytest.raises(ValueError, match="Prediction output"):
            opt.export_member_predictions([f.root], output, progress=False)
    opt.export_member_predictions([f.root], f.output, progress=False)
    (f.output / "report.json").unlink()
    (f.output / f.group / "metrics.json").unlink()
    path = f.output / f.group / "predictions.npz"
    before = file_sha256(path)
    with pytest.raises(ValueError, match="Uncommitted prediction archive"):
        opt.export_member_predictions([f.root], f.output, progress=False)
    assert file_sha256(path) == before and len(f.calls) == 5


def test_wrong_replayed_mean_rejected_before_arrays_commit(prediction_fixture, monkeypatch):
    f = prediction_fixture
    f.states[:, 1, 1] += .01
    with pytest.raises(ValueError, match="frozen ensemble prediction"):
        opt.export_member_predictions([f.root], f.output, progress=False)
    assert not (f.output / f.group / "predictions.npz").exists()


@pytest.mark.parametrize("target", ["arrays", "statistics", "source_weight"])
def test_corrupted_outputs_or_old_inputs_rejected(prediction_fixture, target):
    f = prediction_fixture
    report = opt.export_member_predictions([f.root], f.output, progress=False)
    record = report["groups"][f.group]
    if target == "arrays":
        with (f.output / record["arrays_file"]).open("ab") as handle:
            handle.write(b"corrupt")
    elif target == "source_weight":
        Path(f.members[0]["file"]).write_bytes(b"changed-checkpoint")
    else:
        record = opt._json(f.output / f.group / "metrics.json")
        record["state_prediction_std_relative_l2"] *= 2
        atomic_write_json(f.output / f.group / "metrics.json", record)
    with pytest.raises(ValueError, match="SHA256|metrics differ"):
        opt.read_member_predictions(f.output)


def test_rehashed_wrong_moments_are_rejected(prediction_fixture):
    f = prediction_fixture
    opt.export_member_predictions([f.root], f.output, progress=False)
    path = f.output / f.group / "predictions.npz"
    arrays = load_npz(path); arrays["state_sample_std"] /= np.sqrt(5)
    atomic_write_npz(path, **arrays)
    record = opt._json(f.output / f.group / "metrics.json")
    record["arrays_sha256"] = file_sha256(path)
    atomic_write_json(f.output / f.group / "metrics.json", record)
    with pytest.raises(ValueError, match="moments"):
        opt.read_member_predictions(f.output)


def test_identical_nonbinary_members_have_exact_zero_spread():
    mean, variance, std = map_predictions._prediction_moments(np.full((5, 4, 4), 123.456))
    np.testing.assert_array_equal(mean, np.full((4, 4), 123.456))
    assert not variance.any() and not std.any()


def test_cli_dry_run_is_read_only_then_dispatches(prediction_fixture, monkeypatch, capsys):
    f = prediction_fixture
    result = opt.main(["predict-members", "--results-dirs", str(f.root), "--output-root", str(f.output), "--dry-run"])
    assert result["planned_member_forward_calls"] == 5 and not f.output.exists() and not f.calls
    def exported(result_dirs, output_dir, *, device="cpu", progress=True):
        assert result_dirs == [f.root] and output_dir == f.output and progress is False
        return {"called": True, "device": device}
    monkeypatch.setattr(opt, "export_member_predictions", exported)
    assert opt.main(["predict-members", "--results-dirs", str(f.root), "--output-root", str(f.output),
                     "--device", "cpu", "--quiet"]) == {"called": True, "device": "cpu"}
    capsys.readouterr()
