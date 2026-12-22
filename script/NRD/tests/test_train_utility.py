"""Scientific loss, derivative and checkpoint tests; no production training."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch import nn
from torch.func import jvp

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fno2d import FNO2d
from script.NRD.data_utility import canonical_hash
from script.NRD.fem_solver import NRDFEMSolver
from script.NRD.train_utility import (
    FEML2, PhysicalFNO2d, batch_losses, evaluate_model, load_checkpoint,
)


def test_single_model_numerics_are_owned_by_utility_and_entry_only_dispatches():
    from script.NRD import train_fno, train_utility
    for name in ("atomic_torch_save", "validate_training_config", "run_job", "_epoch", "_read_completed_job"):
        assert getattr(train_utility, name).__module__ == "script.NRD.train_utility"
    assert train_fno.run_job is train_utility.run_job
    assert train_fno.validate_training_config is train_utility.validate_training_config
    assert not hasattr(train_fno, "_epoch") and not hasattr(train_fno, "atomic_torch_save")


@pytest.fixture(autouse=True)
def small_cpu_thread_count():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class ScalarModel(nn.Module):
    def __init__(self, value=2., power=1):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(value, dtype=torch.float64))
        self.power = power

    def forward(self, value):
        return self.gain * value**self.power


def test_fe_mass_norm_matches_scipy_and_exact_linear_integrals():
    solver = NRDFEMSolver(cells_per_axis=4)
    metric = FEML2(nodes_per_axis=5)
    values = torch.tensor(np.random.default_rng(4).normal(size=(3, 5, 5)), requires_grad=True)
    flat = values.detach().numpy().reshape(3, -1)
    expected = np.einsum("bi,bi->b", flat, (solver.mass_matrix @ flat.T).T)
    np.testing.assert_allclose(metric.norm_squared(values).detach(), expected, rtol=4e-15)
    np.testing.assert_allclose(metric.norm(values).detach(), np.sqrt(expected), rtol=4e-15)
    metric.norm_squared(values).sum().backward()
    np.testing.assert_allclose(values.grad.reshape(3, -1), 2*(solver.mass_matrix @ flat.T).T, rtol=1e-13, atol=1e-16)
    x = torch.linspace(0., 1., 5, dtype=torch.float64)[:, None].expand(5, 5)
    assert metric.norm_squared(torch.ones_like(x)).item() == pytest.approx(1.)
    assert metric.norm_squared(x).item() == pytest.approx(1./3.)
    assert metric.norm_squared(x+0.3).item() == pytest.approx(1./3.+0.3+0.09)


@pytest.mark.parametrize("zero_target", [False, True])
def test_exact_zero_error_has_zero_loss_and_finite_zero_gradient(zero_target):
    metric = FEML2(5)
    target = torch.zeros(2, 5, 5, dtype=torch.float64) if zero_target else torch.randn(2, 5, 5, dtype=torch.float64)
    prediction = target.clone().requires_grad_()
    loss = metric.relative_l2(prediction, target)
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
    assert torch.count_nonzero(prediction.grad) == 0


def test_relative_loss_is_mean_of_norm_ratios_not_squared_or_pooled():
    target = torch.ones(2, 4, 4, dtype=torch.float64)
    target[1] *= 100
    prediction = target.clone()
    prediction[0] *= 2
    metric = FEML2(4)
    np.testing.assert_allclose(metric.relative_values(prediction, target), [1., 0.], atol=1e-15)
    assert metric.relative_l2(prediction, target).item() == pytest.approx(.5)
    pooled = torch.sqrt(metric.norm_squared(prediction-target).sum()/metric.norm_squared(target).sum())
    assert pooled.item() < .011


def test_physical_wrapper_denormalizes_and_masks_mean_at_boundary_with_correct_jvp():
    core = ScalarModel(3.)
    model = PhysicalFNO2d(core, dict(input_mean=1., input_scale=2., output_mean=5., output_scale=4.))
    fields = torch.full((2, 5, 5), 2., dtype=torch.float64)
    state, tangent = jvp(model, (fields,), (torch.ones_like(fields),))
    np.testing.assert_allclose(state[:, 1:-1, 1:-1].detach(), 11.)
    np.testing.assert_allclose(tangent[:, 1:-1, 1:-1].detach(), 6.)
    assert torch.count_nonzero(state[:, [0, -1]]) == 0
    assert torch.count_nonzero(state[:, :, [0, -1]]) == 0
    assert torch.count_nonzero(tangent[:, [0, -1]]) == 0
    assert torch.count_nonzero(tangent[:, :, [0, -1]]) == 0
    tangent.sum().backward()
    assert core.gain.grad.item() == pytest.approx(36.)
    assert model.normalization == dict(input_mean=1., input_scale=2., output_mean=5., output_scale=4.)


def test_three_reference_edges_have_exact_polynomial_loss_and_parameter_gradient():
    # An algebraic constant-field toy isolates the three corrected points;
    # the true response a^3 intentionally differs from the learned theta*a^2.
    amplitudes = torch.tensor([1., 2., 4.], dtype=torch.float64)
    fields = amplitudes.reshape(1, 3, 1, 1).expand(1, 3, 4, 4).clone()
    states = fields**3
    model = ScalarModel(.5, power=2)
    losses = batch_losses(model, fields, states, FEML2(4), "diol", ou_time=.0025)
    ratios = np.array([(2**2-1)/(2**3-1), (4**2-1)/(4**3-1), (4**2-2**2)/(4**3-2**3)])
    ratios /= np.sqrt((1 + np.exp(-.005)) / 2)
    expected_output = np.mean(1 - .5/np.array([1., 2., 4.]))
    expected_derivative = np.mean(1 - .5*ratios)
    assert losses["output"].item() == pytest.approx(expected_output)
    assert losses["derivative"].item() == pytest.approx(expected_derivative)
    assert losses["total"].item() == pytest.approx(expected_output+expected_derivative)
    losses["total"].backward()
    assert model.gain.grad.item() == pytest.approx(-np.mean(1/np.array([1., 2., 4.]))-ratios.mean())


def test_linear_toy_exact_diol_fit_has_no_nan_parameter_gradient():
    generator = torch.Generator().manual_seed(12)
    fields = torch.randn(2, 3, 5, 5, generator=generator, dtype=torch.float64)
    model = ScalarModel(1.)
    losses = batch_losses(model, fields, fields.clone(), FEML2(5), "diol", ou_time=.0025)
    assert losses["total"].item() == 0
    losses["total"].backward()
    assert torch.isfinite(model.gain.grad)
    assert model.gain.grad.item() == 0


def test_output_arm_accepts_points_and_shared_validation_triples():
    fields = torch.randn(2, 3, 4, 4, dtype=torch.float64)
    states = 4*fields
    model, metric = ScalarModel(2.), FEML2(4)
    triples = batch_losses(model, fields, states, metric, "output")
    points = batch_losses(model, fields.reshape(-1, 4, 4), states.reshape(-1, 4, 4), metric, "output")
    assert triples["derivative"].item() == points["derivative"].item() == 0
    assert triples["total"].item() == pytest.approx(.5)
    assert torch.equal(triples["total"], points["total"])


def test_small_fno_three_edge_jvp_loss_backpropagates_to_spectral_imaginary_weights():
    torch.manual_seed(9)
    core = FNO2d(width=3, modes_x=2, modes_y=2, layers=2, padding=1, projection_width=5).double()
    model = PhysicalFNO2d(core, dict(input_mean=.2, input_scale=1.1, output_mean=.3, output_scale=.8))
    fields = torch.randn(2, 3, 5, 5, dtype=torch.float64)
    states = torch.sin(fields)
    losses = batch_losses(model, fields, states, FEML2(5), "diol", ou_time=.0025)
    losses["derivative"].backward()
    gradients = [parameter.grad for name, parameter in model.named_parameters()
                 if "weight_positive" in name or "weight_negative" in name]
    assert gradients and all(value is not None and torch.isfinite(value).all() for value in gradients)
    assert any(torch.count_nonzero(value[..., 1]) > 0 for value in gradients)


def test_evaluation_counts_centers_and_restores_training_mode():
    generator = torch.Generator().manual_seed(2)
    center = torch.randn(64, 4, 4, dtype=torch.float64, generator=generator)
    direction = torch.randn(64, 4, 4, dtype=torch.float64, generator=generator)
    beta = .09975052005293981
    fields = torch.stack((center, center-beta*direction/2, center+beta*direction/2), dim=1)
    model = ScalarModel(2.)
    model.train()
    metrics = evaluate_model(model, fields, 4*fields, FEML2(4), batch_size=7)
    assert model.training
    assert metrics["endpoint_count"] == 64 and metrics["jvp_count"] == 64
    for key, value in metrics.items():
        if "relative_l2" in key:
            assert value == pytest.approx(.5, rel=1e-13)


def checkpoint_payload(model):
    protocol = {"schema_version": 1, "training": "test_only", "seed": 7}
    return dict(schema_version=1, kind="NRD_FNO2d", model_config=model.core.config(),
                normalization=model.normalization, model_state=model.state_dict(), protocol=protocol,
                protocol_hash=canonical_hash(protocol), epoch=2, validation={"total": .2})


@pytest.mark.parametrize("saved_dtype", [torch.float32, torch.float64])
def test_checkpoint_float64_load_preserves_imaginary_components_and_saved_precision(tmp_path, saved_dtype):
    torch.manual_seed(7)
    core = FNO2d(width=3, modes_x=2, modes_y=2, layers=2, padding=1, projection_width=5).to(dtype=saved_dtype)
    model = PhysicalFNO2d(core, dict(input_mean=.2, input_scale=1.1, output_mean=.3, output_scale=.8))
    with torch.no_grad():
        for layer in core.spectral_layers:
            layer.weight_positive[..., 1].add_(.12345678912345)
            layer.weight_negative[..., 1].sub_(.23456789123456)
    path = tmp_path / "best.pt"
    payload = checkpoint_payload(model)
    torch.save(payload, path)
    loaded, read = load_checkpoint(path, dtype=torch.float64)
    assert not loaded.training
    assert read["protocol_hash"] == payload["protocol_hash"]
    for key, expected in model.state_dict().items():
        actual = loaded.state_dict()[key]
        assert actual.dtype == torch.float64
        torch.testing.assert_close(actual, expected.double(), rtol=0, atol=0)
    assert torch.count_nonzero(loaded.core.spectral_layers[0].weight_positive[..., 1]) > 0
    model.double().eval()
    fields = torch.randn(2, 5, 5, dtype=torch.float64)
    direction = torch.randn_like(fields)
    torch.testing.assert_close(loaded(fields), model(fields), rtol=0, atol=0)
    torch.testing.assert_close(jvp(loaded, (fields,), (direction,))[1],
                               jvp(model, (fields,), (direction,))[1], rtol=0, atol=0)


@pytest.mark.parametrize("damage", ["protocol", "normalization", "kind"])
def test_checkpoint_rejects_inconsistent_metadata(tmp_path, damage):
    model = PhysicalFNO2d(FNO2d(width=2, modes_x=1, modes_y=1, layers=1, padding=0, projection_width=3),
                          dict(input_mean=0., input_scale=1., output_mean=0., output_scale=1.))
    payload = checkpoint_payload(model)
    if damage == "protocol":
        payload["protocol"]["seed"] = 123
    elif damage == "normalization":
        payload["normalization"]["input_scale"] = 2.
    else:
        payload["kind"] = "another_problem"
    path = tmp_path / "invalid.pt"
    torch.save(payload, path)
    with pytest.raises(ValueError):
        load_checkpoint(path)
