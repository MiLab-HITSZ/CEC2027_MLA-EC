"""TResNet anti-alias downsampling without a hard-coded CUDA device.

Both implementations use the original 3x3 binomial low-pass kernel.
A non-persistent buffer follows module.to(device, dtype) without changing
legacy TResNet checkpoint state_dict keys.
"""
import torch
from torch import nn
from torch.nn import functional as F


class AntiAliasDownsampleLayer(nn.Module):
    def __init__(self, remove_model_jit=False, filt_size=3, stride=2, channels=0):
        super().__init__()
        # "JIT" historically used a scripted object pinned to cuda:0.
        cls = Downsample if remove_model_jit else DownsampleJIT
        self.op = cls(filt_size=filt_size, stride=stride, channels=channels)

    def forward(self, x):
        return self.op(x)


class DownsampleJIT(nn.Module):
    """Drop-in downsampler retaining the historical callable interface."""

    def __init__(self, filt_size=3, stride=2, channels=0):
        super().__init__()
        if filt_size != 3 or stride != 2 or channels < 1:
            raise ValueError("TResNet anti-aliasing expects filt_size=3, stride=2, channels>0")
        self.filt_size = filt_size
        self.stride = stride
        self.channels = channels
        a = torch.tensor([1.0, 2.0, 1.0])
        filt = (a[:, None] * a[None, :]) / 16.0
        self.register_buffer(
            "filt", filt[None, None, :, :].repeat((channels, 1, 1, 1)),
            persistent=False,
        )

    def forward(self, x):
        if x.shape[1] != self.channels:
            raise ValueError("Input channels do not match anti-aliasing kernel")
        kernel = self.filt.to(device=x.device, dtype=x.dtype)
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(padded, kernel, stride=self.stride, groups=self.channels)


class Downsample(DownsampleJIT):
    """CPU/GPU-safe non-JIT implementation for legacy call sites."""
