"""Derivative checks needed by DIOL training and reduced MAP optimization."""
import pytest
import torch

from src.fno2d import FNO2d, FNO2dConfig, SpectralConv2d


def tiny_model(**overrides):
    torch.manual_seed(782)
    options = dict(modes_x=2, modes_y=3, width=3, layers=2,
                   padding=2, projection_width=5, include_grid=True)
    options.update(overrides)
    return FNO2d(**options).double()


def assert_zero_boundary(value):
    assert torch.count_nonzero(value[..., 0, :]) == 0
    assert torch.count_nonzero(value[..., -1, :]) == 0
    assert torch.count_nonzero(value[..., :, 0]) == 0
    assert torch.count_nonzero(value[..., :, -1]) == 0


def test_defaults_preserve_naca_architecture_sizes():
    assert FNO2dConfig() == FNO2dConfig(modes_x=32, modes_y=32, width=64,
                                      layers=4, padding=16, projection_width=128)


@pytest.mark.parametrize("conversion", ["double", "to_float64"])
def test_dtype_conversion_keeps_both_complex_weight_components(conversion):
    model = tiny_model().float()
    original = model.spectral_layers[0].weight_positive.detach().clone()
    assert original[..., 1].abs().sum() > 0
    model = model.double() if conversion == "double" else model.to(dtype=torch.float64)
    weight = model.spectral_layers[0].weight_positive
    assert weight.dtype == torch.float64 and not weight.is_complex()
    complex_weight = torch.view_as_complex(weight)
    assert complex_weight.dtype == torch.complex128
    torch.testing.assert_close(complex_weight.real, original[..., 0].double(), rtol=0, atol=0)
    torch.testing.assert_close(complex_weight.imag, original[..., 1].double(), rtol=0, atol=0)
    field = torch.randn(1, 5, 6, dtype=torch.float64)
    value, tangent = torch.func.jvp(model, (field,), (torch.ones_like(field),))
    assert value.dtype == tangent.dtype == torch.float64
    assert torch.isfinite(value).all() and torch.isfinite(tangent).all()


@pytest.mark.parametrize("include_grid", [True, False])
def test_shapes_config_and_exact_boundary_for_state_and_jvp(include_grid):
    model = tiny_model(include_grid=include_grid)
    field = torch.randn(2, 7, 8, dtype=torch.float64)
    value, tangent = torch.func.jvp(model, (field,), (torch.ones_like(field),))
    assert value.shape == tangent.shape == field.shape
    assert value.dtype == tangent.dtype == torch.float64
    assert torch.isfinite(value).all() and torch.isfinite(tangent).all()
    assert_zero_boundary(value)
    assert_zero_boundary(tangent)
    assert torch.count_nonzero(value[:, 1:-1, 1:-1]) > 0
    assert model.config()["include_grid"] is include_grid
    restored = FNO2d(FNO2dConfig(**model.config())).double()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(field), value, rtol=0, atol=0)


def test_jvp_matches_centered_finite_difference_and_keeps_input_boundary_free():
    model = tiny_model()
    field = torch.randn(1, 6, 7, dtype=torch.float64)
    direction = torch.randn_like(field)
    _, tangent = torch.func.jvp(model, (field,), (direction,))
    h = 1e-4
    finite_difference = (model(field + h * direction) - model(field - h * direction)) / (2 * h)
    relative = torch.linalg.vector_norm(tangent - finite_difference) / torch.linalg.vector_norm(tangent)
    assert relative < 2e-7
    boundary_direction = torch.zeros_like(field)
    boundary_direction[:, 0, :] = 1.0
    _, boundary_tangent = torch.func.jvp(model, (field,), (boundary_direction,))
    assert torch.linalg.vector_norm(boundary_tangent[:, 1:-1, 1:-1]) > 1e-9


def test_jvp_loss_parameter_gradient_matches_finite_difference():
    model = tiny_model()
    field = torch.randn(1, 6, 7, dtype=torch.float64)
    direction = torch.randn_like(field)
    target = torch.randn_like(field) * 0.1
    def loss():
        _, tangent = torch.func.jvp(model, (field,), (direction,))
        return (tangent - target).square().mean()
    value = loss()
    value.backward()
    weight = model.spectral_layers[0].weight_positive
    assert weight.grad is not None and torch.isfinite(weight.grad).all()
    assert torch.linalg.vector_norm(weight.grad) > 0
    # Select a meaningful complex-weight component instead of a structurally
    # inactive rFFT mode or an additive bias invisible to input derivatives.
    flat_index = int(torch.argmax(weight.grad.abs()))
    index = tuple(int(i) for i in torch.unravel_index(torch.tensor(flat_index), weight.shape))
    analytic = weight.grad[index].item()
    old = weight[index].item()
    h = 1e-5
    with torch.no_grad():
        weight[index] = old + h
    plus = loss().item()
    with torch.no_grad():
        weight[index] = old - h
    minus = loss().item()
    with torch.no_grad():
        weight[index] = old
    assert analytic == pytest.approx((plus - minus) / (2 * h), rel=2e-5, abs=1e-10)


def test_second_directional_derivative_and_gauss_newton_adjoint_identity():
    model = tiny_model()
    field = torch.randn(1, 6, 7, dtype=torch.float64)
    direction = torch.randn_like(field)
    def first_jvp(at):
        return torch.func.jvp(model, (at,), (direction,))[1]
    _, second = torch.func.jvp(first_jvp, (field,), (direction,))
    h = 1e-4
    finite_difference = (first_jvp(field + h * direction) - first_jvp(field - h * direction)) / (2 * h)
    assert torch.linalg.vector_norm(second) > 0
    torch.testing.assert_close(second, finite_difference, rtol=3e-6, atol=2e-10)
    assert_zero_boundary(second)
    _, jv = torch.func.jvp(model, (field,), (direction,))
    _, pullback = torch.func.vjp(model, field)
    jt_jv = pullback(jv)[0]
    torch.testing.assert_close((direction * jt_jv).sum(), jv.square().sum(), rtol=2e-12, atol=1e-14)


@pytest.mark.parametrize("shape", [(3, 4), (4, 3), (5, 5)])
def test_spectral_mode_clamping_never_overlaps_on_small_odd_or_even_grids(shape):
    torch.manual_seed(952)
    layer = SpectralConv2d(1, 1, 8, 8).double()
    # Identity channel mixing across every retained Fourier mode must exactly
    # reconstruct odd/even grids, including their rFFT endpoint frequencies.
    with torch.no_grad():
        layer.weight_positive[..., 0] = 1
        layer.weight_positive[..., 1] = 0
        layer.weight_negative[..., 0] = 1
        layer.weight_negative[..., 1] = 0
    value = torch.randn(2, 1, *shape, dtype=torch.float64)
    torch.testing.assert_close(layer(value), value, rtol=2e-14, atol=2e-14)


@pytest.mark.parametrize("kwargs", [{"modes_x": 0}, {"modes_y": 1.2}, {"width": True},
                                    {"padding": -1}, {"include_grid": 1}])
def test_invalid_architecture_is_rejected(kwargs):
    with pytest.raises(ValueError):
        FNO2dConfig(**kwargs)


def test_invalid_input_layout_or_dtype_is_rejected():
    model = tiny_model()
    for inputs in (torch.zeros(1, 1, 5, 5), torch.zeros(1, 2, 5), torch.zeros(0, 5, 5),
                   torch.zeros(1, 5, 5, dtype=torch.int64)):
        with pytest.raises(ValueError):
            model(inputs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_float32_cuda_jvp_loss_backward_at_nrd_resolution():
    torch.manual_seed(273)
    model = FNO2d(width=4, modes_x=3, modes_y=3, layers=2,
                  padding=2, projection_width=8).cuda()
    field = torch.randn(1, 65, 65, device="cuda")
    direction = torch.randn_like(field)
    value, tangent = torch.func.jvp(model, (field,), (direction,))
    (value.square().mean() + tangent.square().mean()).backward()
    assert value.shape == tangent.shape == field.shape
    assert value.dtype == torch.float32
    assert_zero_boundary(value)
    assert_zero_boundary(tangent)
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert model.spectral_layers[-1].weight_negative.grad.abs().sum() > 0
