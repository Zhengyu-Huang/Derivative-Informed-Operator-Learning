"""Differentiable 2D Fourier operator for scalar nodal fields.

The public layout is ``(batch, x_nodes, y_nodes)``; features inside the network
are channels first. Inputs are used as supplied: dataset normalization belongs
to the training/inference wrapper, not this model. No derivative path is detached.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class FNO2dConfig:
    """NACA architecture sizes adapted to two spatial axes.

    Architecture only; no mesh-specific or dataset-derived statistics. Defaults
    preserve the NACA width, retained modes, layer count and padding.
    """

    modes_x: int = 32
    modes_y: int = 32
    width: int = 64
    layers: int = 4
    padding: int = 16
    projection_width: int = 128
    include_grid: bool = True

    def __post_init__(self) -> None:
        for name in ("modes_x", "modes_y", "width", "layers", "projection_width"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.padding, bool) or not isinstance(self.padding, int) or self.padding < 0:
            raise ValueError("padding must be a nonnegative integer")
        if not isinstance(self.include_grid, bool):
            raise ValueError("include_grid must be boolean")


class SpectralConv2d(nn.Module):
    """Low-frequency channel mixing of positive/negative x FFT modes.

    ``rfft2`` stores both signs of x frequency and only nonnegative y frequency.
    Two real-valued parameter tensors store real/imaginary weight components;
    this follows FNO1d and supports float32/float64 module dtype conversions.
    ``module.double()`` and ``module.to(dtype=torch.float64)`` convert both
    stored components, so the complex view becomes complex128 without losing
    its imaginary part. There are no complex-valued Parameter objects to cast.
    On small meshes the retained x bands are clamped so they never overlap.
    """

    def __init__(self, in_channels: int, out_channels: int, modes_x: int, modes_y: int) -> None:
        super().__init__()
        for name, value in (("in_channels", in_channels), ("out_channels", out_channels),
                            ("modes_x", modes_x), ("modes_y", modes_y)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.in_channels, self.out_channels = in_channels, out_channels
        self.modes_x, self.modes_y = modes_x, modes_y
        shape = (in_channels, out_channels, modes_x, modes_y, 2)
        scale = 1.0 / (in_channels * out_channels) ** 0.5
        self.weight_positive = nn.Parameter(scale * torch.randn(shape))
        self.weight_negative = nn.Parameter(scale * torch.randn(shape))

    def forward(self, values: Tensor) -> Tensor:
        if values.ndim != 4 or values.shape[1] != self.in_channels:
            raise ValueError("expected (batch, in_channels, x_nodes, y_nodes)")
        nx, ny = values.shape[-2:]
        frequencies = torch.fft.rfft2(values, norm="ortho")
        positive = min(self.modes_x, (nx + 1) // 2)
        negative = min(self.modes_x, nx // 2)
        retained_y = min(self.modes_y, frequencies.shape[-1])
        output = frequencies.new_zeros(values.shape[0], self.out_channels, nx, frequencies.shape[-1])
        weights = torch.view_as_complex(self.weight_positive[:, :, :positive, :retained_y].contiguous())
        output[:, :, :positive, :retained_y] = torch.einsum(
            "bixy,ioxy->boxy", frequencies[:, :, :positive, :retained_y], weights)
        if negative:
            weights = torch.view_as_complex(self.weight_negative[:, :, :negative, :retained_y].contiguous())
            output[:, :, -negative:, :retained_y] = torch.einsum(
                "bixy,ioxy->boxy", frequencies[:, :, -negative:, :retained_y], weights)
        return torch.fft.irfft2(output, s=(nx, ny), norm="ortho")


class FNO2d(nn.Module):
    """Scalar 2D FNO with an exact homogeneous Dirichlet output boundary.

    ``forward(a)`` maps ``(B,Nx,Ny)`` to ``(B,Nx,Ny)``. NRD uses Nx=Ny=65.
    Optional [0,1] coordinate channels are ordered x then y. Each block combines
    spectral mixing with a pointwise linear path; GELU follows all but the last
    block, and a pointwise two-layer MLP projects to one output channel. Padding
    is appended at the upper x/y edges and cropped before the projection.

    The final binary boundary mask leaves interior values unchanged. A wrapper
    applying an output affine transform must also enforce zero *physical* output
    boundary after adding any nonzero mean. Input boundary coefficients remain
    free, as required by the full-parameter NRD inverse problem.

    Defaults match NACA's four layers, width 64, 32 modes per axis, padding 16,
    and projection width 128. Parameters are real tensors, while FFT arithmetic
    is complex. Both input
    ``torch.func.jvp`` and its reverse-mode parameter derivatives are supported.
    """

    def __init__(self, config: FNO2dConfig | None = None, **overrides) -> None:
        super().__init__()
        if config is not None and not isinstance(config, FNO2dConfig):
            raise TypeError("config must be FNO2dConfig or None")
        if config is not None and overrides:
            raise ValueError("Pass either a config or architecture keyword arguments")
        self.architecture = config if config is not None else FNO2dConfig(**overrides)
        cfg = self.architecture
        self.lift = nn.Conv2d(3 if cfg.include_grid else 1, cfg.width, kernel_size=1)
        self.spectral_layers = nn.ModuleList(
            SpectralConv2d(cfg.width, cfg.width, cfg.modes_x, cfg.modes_y) for _ in range(cfg.layers))
        self.local_layers = nn.ModuleList(
            nn.Conv2d(cfg.width, cfg.width, kernel_size=1) for _ in range(cfg.layers))
        self.project_hidden = nn.Conv2d(cfg.width, cfg.projection_width, kernel_size=1)
        self.project_out = nn.Conv2d(cfg.projection_width, 1, kernel_size=1)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 3 or inputs.shape[0] < 1 or min(inputs.shape[-2:]) < 3:
            raise ValueError("expected (batch, x_nodes, y_nodes) with a nonempty batch and each axis >= 3")
        if inputs.dtype not in (torch.float32, torch.float64):
            raise ValueError("FNO2d requires float32 or float64 inputs")
        batch, nx, ny = inputs.shape
        cfg = self.architecture
        values = inputs[:, None]
        if cfg.include_grid:
            x = torch.linspace(0.0, 1.0, nx, device=inputs.device, dtype=inputs.dtype)
            y = torch.linspace(0.0, 1.0, ny, device=inputs.device, dtype=inputs.dtype)
            grid_x = x.reshape(1, 1, nx, 1).expand(batch, 1, nx, ny)
            grid_y = y.reshape(1, 1, 1, ny).expand(batch, 1, nx, ny)
            values = torch.cat((values, grid_x, grid_y), dim=1)
        values = self.lift(values)
        if cfg.padding:
            values = F.pad(values, (0, cfg.padding, 0, cfg.padding))
        for index, (spectral, local) in enumerate(zip(self.spectral_layers, self.local_layers)):
            values = spectral(values) + local(values)
            if index + 1 < cfg.layers:
                values = F.gelu(values)
        values = values[..., :nx, :ny]
        output = self.project_out(F.gelu(self.project_hidden(values)))[:, 0]
        x_index = torch.arange(nx, device=inputs.device)
        y_index = torch.arange(ny, device=inputs.device)
        interior = ((x_index > 0) & (x_index < nx - 1))[:, None] & ((y_index > 0) & (y_index < ny - 1))[None, :]
        return output * interior.to(dtype=output.dtype)

    def config(self) -> dict[str, int | bool]:
        """Serializable constructor configuration, matching FNO1d's API."""
        return asdict(self.architecture)


__all__ = ["FNO2d", "FNO2dConfig", "SpectralConv2d"]
