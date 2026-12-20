"""Strict native MLX checkpoint conversion and packed linear modules."""

import json
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from .model import ZipVoiceDistillMLX
from .vocos import Vocos
from .layers import Linear, ActivationDropoutAndLinear, swoosh_l, swoosh_r


class PackedLinear(nn.Module):
    def __init__(self, weight, bias, bits):
        super().__init__()
        self.in_features = weight.shape[1]
        self.bits = bits
        self.padded_k = (self.in_features + 31) // 32 * 32
        padded = mx.pad(
            weight.astype(mx.float16), ((0, 0), (0, self.padded_k - self.in_features))
        )
        self.weight, self.scales, self.zeros = mx.quantize(
            padded, group_size=32, bits=bits
        )
        if bias is not None:
            self.bias = bias.astype(mx.float16)

    def __call__(self, x):
        x = x.astype(self.scales.dtype)
        if self.padded_k != self.in_features:
            x = mx.pad(
                x, [(0, 0)] * (x.ndim - 1) + [(0, self.padded_k - self.in_features)]
            )
        y = mx.quantized_matmul(
            x, self.weight, self.scales, self.zeros, group_size=32, bits=self.bits
        )
        if "bias" in self:
            y = y + self.bias
        return y


class PackedActivation(nn.Module):
    def __init__(self, original, bits):
        super().__init__()
        self.activation = original.activation
        self.linear = PackedLinear(original.weight, original.get("bias"), bits)

    def __call__(self, x):
        x = swoosh_l(x) if self.activation == "SwooshL" else swoosh_r(x)
        return self.linear(x)


def quantize_model(model, bits):
    replacements = []
    stats = dict(linear=0, fused=0, weight_elements=0)
    for name, layer in model.named_modules():
        if isinstance(layer, ActivationDropoutAndLinear):
            replacements.append((name, PackedActivation(layer, bits)))
            stats["fused"] += 1
            stats["weight_elements"] += layer.weight.size
        elif isinstance(layer, Linear):
            replacements.append(
                (name, PackedLinear(layer.weight, layer.get("bias"), bits))
            )
            stats["linear"] += 1
            stats["weight_elements"] += layer.weight.size
    for path, new in replacements:
        parent = model
        parts = path.split(".")
        for p in parts[:-1]:
            parent = parent[p] if p.isdigit() else getattr(parent, p)
        parent[parts[-1]] = new
    return stats


def build(model_root):
    root = Path(model_root)
    config = json.loads((root / "zipvoice-distill/model.json").read_text())
    tokens = [
        line.rstrip().split("\t")
        for line in (root / "zipvoice-distill/tokens.txt").read_text().splitlines()
    ]
    pad_id = next(int(i) for t, i in tokens if t == "_")
    return ZipVoiceDistillMLX(
        **config["model"], vocab_size=len(tokens), pad_id=pad_id
    ), Vocos()


def cast_model(model, dtype):
    model.set_dtype(dtype)
    # Legacy spectral arithmetic/window is float32; FP16 presets override it
    # after loading without changing the checkpoint format.
    if isinstance(model, Vocos):
        model.head.istft.window = model.head.istft.window.astype(mx.float32)


def convert(model_root, mode):
    root = Path(model_root)
    model, vocoder = build(root)
    for name, obj in [("zipvoice", model), ("vocos", vocoder)]:
        obj.load_weights(
            str(root / "mlx-zipvoice/raw" / (name + ".safetensors")), strict=True
        )
    stats = []
    if mode != "fp32":
        for obj in [model, vocoder]:
            cast_model(obj, mx.float16)
    if mode in ("int8", "int4"):
        for obj in [model, vocoder]:
            stats.append(quantize_model(obj, int(mode[3:])))
    output = root / "mlx-zipvoice" / mode
    output.mkdir(parents=True, exist_ok=True)
    storage = {}
    for name, obj in [("zipvoice", model), ("vocos", vocoder)]:
        obj.eval()
        params = dict(tree_flatten(obj.parameters()))
        mx.eval(params)
        storage[name] = sum(v.nbytes for v in params.values())
        mx.save_safetensors(str(output / (name + ".safetensors")), params)
    metadata = dict(
        mode=mode, mlx=mx.__version__, storage_bytes=storage, quantization=stats
    )
    (output / "conversion.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def load(model_root, mode):
    root = Path(model_root)
    model, vocoder = build(root)
    if mode != "fp32":
        for obj in [model, vocoder]:
            cast_model(obj, mx.float16)
    if mode in ("int8", "int4"):
        for obj in [model, vocoder]:
            quantize_model(obj, int(mode[3:]))
    for name, obj in [("zipvoice", model), ("vocos", vocoder)]:
        obj.load_weights(
            str(root / "mlx-zipvoice" / mode / (name + ".safetensors")), strict=True
        )
        obj.eval()
    mx.eval(model.parameters(), vocoder.parameters())
    return model, vocoder
