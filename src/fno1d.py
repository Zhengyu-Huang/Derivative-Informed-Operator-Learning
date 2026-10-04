"""Reusable channels-first one-dimensional Fourier neural operator.

The number of input/output channels is configurable. NACA scripts instantiate
the default three-input/two-output model, but this module contains no SU2,
airfoil sampling, loss, or experiment-control code. State-dict layer names
remain compatible with the paper's archived checkpoints.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    """Mix channels at the lowest real-FFT frequencies.

    ``weight[..., 0:2]`` stores real and imaginary parts separately so the
    parameters can be initialized and serialized as ordinary real tensors.
    """

    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        if min(in_channels, out_channels, modes) <= 0:
            raise ValueError("channel counts and modes must be positive")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes = int(modes)
        scale = 1.0 / (in_channels * out_channels) ** 0.5
        self.weight = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes, 2)
        )

    def forward(self, values: Tensor) -> Tensor:
        if values.ndim != 3 or values.shape[1] != self.in_channels:
            raise ValueError("expected (batch, in_channels, points)")
        # rfft stores only the nonnegative half of the spectrum for real input.
        frequencies = torch.fft.rfft(values, norm="ortho")
        retained = min(self.modes, frequencies.shape[-1])
        output = frequencies.new_zeros(
            values.shape[0], self.out_channels, frequencies.shape[-1]
        )
        weights = torch.view_as_complex(self.weight[:, :, :retained].contiguous())
        # The same learned matrix applies at every sample, separately for each
        # retained frequency; discarded high frequencies have zero response.
        output[:, :, :retained] = torch.einsum(
            "bim,iom->bom", frequencies[:, :, :retained], weights
        )
        return torch.fft.irfft(output, n=values.shape[-1], norm="ortho")


class FNO1d(nn.Module):
    """Channels-first 1D FNO mapping ``(B,C_in,N)`` to ``(B,C_out,N)``.

    A pointwise lift embeds the input into ``width`` features. Each block adds
    global spectral mixing and a local pointwise path.  Right padding reduces
    the artificial periodic wraparound of the FFT; it is cropped before the
    final output projection.
    """

    def __init__(
        self,
        *,
        modes: int = 32,
        width: int = 64,
        in_channels: int = 3,
        out_channels: int = 2,
        layers: int = 4,
        padding: int = 16,
        projection_width: int = 128,
    ) -> None:
        super().__init__()
        if min(width, in_channels, out_channels, layers, projection_width) <= 0:
            raise ValueError("model sizes must be positive")
        if padding < 0:
            raise ValueError("padding must be nonnegative")
        self.modes = int(modes)
        self.width = int(width)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.layers = int(layers)
        self.padding = int(padding)
        self.projection_width = int(projection_width)
        self.lift = nn.Conv1d(in_channels, width, kernel_size=1)
        self.spectral_layers = nn.ModuleList(
            SpectralConv1d(width, width, modes) for _ in range(layers)
        )
        self.local_layers = nn.ModuleList(
            nn.Conv1d(width, width, kernel_size=1) for _ in range(layers)
        )
        self.project_hidden = nn.Conv1d(width, projection_width, kernel_size=1)
        self.project_out = nn.Conv1d(projection_width, out_channels, kernel_size=1)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 3 or inputs.shape[1] != self.in_channels:
            raise ValueError(
                f"expected (batch, {self.in_channels}, points), got {tuple(inputs.shape)}"
            )
        points = inputs.shape[-1]
        values = self.lift(inputs)
        if self.padding:
            values = F.pad(values, (0, self.padding))
        # GELU follows every operator block except the last, matching the
        # checkpoint-compatible architecture used by the experiment scripts.
        for index, (spectral, local) in enumerate(
            zip(self.spectral_layers, self.local_layers)
        ):
            values = spectral(values) + local(values)
            if index + 1 < self.layers:
                values = F.gelu(values)
        values = values[..., :points]
        return self.project_out(F.gelu(self.project_hidden(values)))

    def config(self) -> dict[str, int]:
        return {
            "modes": self.modes,
            "width": self.width,
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "layers": self.layers,
            "padding": self.padding,
            "projection_width": self.projection_width,
        }


class PhysicalFNO1d(nn.Module):
    """Physical-unit wrapper with channelwise affine normalization.

    Dataset statistics are stored as model buffers, so inference and JVPs use
    exactly the same normalization as training and can load a single checkpoint.
    """

    def __init__(
        self,
        core: FNO1d,
        *,
        input_mean: Tensor,
        input_scale: Tensor,
        output_mean: Tensor,
        output_scale: Tensor,
    ) -> None:
        super().__init__()
        self.core = core
        for name, value in (
            ("input_mean", input_mean),
            ("input_scale", input_scale),
            ("output_mean", output_mean),
            ("output_scale", output_scale),
        ):
            tensor = torch.as_tensor(value, dtype=next(core.parameters()).dtype)
            if "scale" in name and bool(torch.any(tensor <= 0)):
                raise ValueError(f"{name} must be positive")
            self.register_buffer(name, tensor.reshape(1, -1, 1).clone())

    def forward(self, inputs: Tensor) -> Tensor:
        normalized = (inputs - self.input_mean) / self.input_scale
        output = self.core(normalized)
        return self.output_mean + self.output_scale * output


def channel_statistics(fields: Iterable[Tensor], *, eps: float = 1.0e-6) -> tuple[Tensor, Tensor]:
    """Population mean/std for channels-first fields over samples and points.

    Each channel is normalized independently. Clamping tiny scales
    avoids division by zero for nearly constant input channels.
    """
    values = torch.cat([field.detach().to(torch.float64) for field in fields], dim=0)
    mean = values.mean(dim=(0, 2))
    scale = values.std(dim=(0, 2), correction=0).clamp_min(eps)
    return mean.to(torch.float32), scale.to(torch.float32)


__all__ = ["FNO1d", "PhysicalFNO1d", "SpectralConv1d", "channel_statistics"]
