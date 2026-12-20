"""MLX implementation of the current 24 kHz Vocos ConvNeXt + ISTFT path.

Matches gemelo-ai/vocos (MIT) model equations and checkpoint names. No Torch
import; FFT and overlap-add execute through MLX. Legacy spectral arithmetic is
FP32; the optimized FP16 preset keeps only the required complex64 FFT stage wide.
"""

import mlx.core as mx
import mlx.nn as nn
from .layers import Linear
from .zipformer import ModuleList


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim=512, intermediate_dim=1536):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = Linear(dim, intermediate_dim)
        self.pwconv2 = Linear(intermediate_dim, dim)
        self.gamma = mx.ones((dim,)) / 8

    def __call__(self, x):
        residual = x
        x = self.norm(self.dwconv(x))
        x = self.pwconv1(x)
        x = nn.gelu(x)  # exact erf form, matching Torch GELU's default
        x = self.pwconv2(x)
        return residual + x * self.gamma


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Conv1d(100, 512, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(512, eps=1e-6)
        self.convnext = ModuleList([ConvNeXtBlock() for _ in range(8)])
        self.final_layer_norm = nn.LayerNorm(512, eps=1e-6)

    def __call__(self, mel):
        x = self.norm(self.embed(mel))
        for layer in self.convnext:
            x = layer(x)
        return self.final_layer_norm(x)


class ISTFT(nn.Module):
    def __init__(self):
        super().__init__()
        self.window = 0.5 - 0.5 * mx.cos(2 * mx.pi * mx.arange(1024) / 1024)

    def __call__(self, spec):
        # B,T,513 complex64 -> B,T,1024. Four overlap groups for hop=256.
        frames = mx.fft.irfft(spec, n=1024, axis=-1) * self.window.astype(mx.float32)
        batch, time, _ = frames.shape
        wave, envelope = None, None
        squared = mx.square(self.window.astype(mx.float32))
        for part in range(4):
            start, end = part * 256, (part + 1) * 256
            segment = frames[:, :, start:end].reshape(batch, time * 256)
            segment = mx.pad(segment, ((0, 0), (start, 1024 - end)))
            win = mx.broadcast_to(squared[start:end], (time, 256)).reshape(-1)
            win = mx.pad(win, ((start, 1024 - end),))
            wave = segment if wave is None else wave + segment
            envelope = win if envelope is None else envelope + win
        # center=True, no explicit length: Torch returns (T-1)*hop samples.
        return wave[:, 512:-512] / envelope[512:-512]


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = Linear(512, 1026)
        self.istft = ISTFT()

    def __call__(self, x):
        x = self.out(x).astype(mx.float32)
        magnitude, phase = mx.split(x, 2, axis=-1)
        magnitude = mx.minimum(mx.exp(magnitude), 100)
        spec = magnitude * (mx.cos(phase).astype(mx.complex64) + 1j * mx.sin(phase))
        return self.istft(spec)


class Vocos(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.head = Head()

    def decode(self, features):
        # Features use B,T,100 throughout this implementation.
        return self.head(self.backbone(features))
