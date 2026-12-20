"""Optional MLX inference experiments, installed in one dedicated process.

Keep legacy inference available for comparisons. Approximate caching, changed
sampling steps and text chunking must be evaluated separately from equivalent
math optimizations. No checkpoint format changes are needed.
"""

import math
from collections import OrderedDict
import mlx.core as mx
from . import layers, zipformer, weights, vocos, solver

PRESETS = {
    "legacy": {},
    "fp16": {"precision": "half"},
    "fast": {"precision": "half", "fused": True, "relative_view": True},
    "low-memory": {
        "precision": "half",
        "fused": True,
        "relative_view": True,
        "eval_attention": True,
    },
}

_installed = False


def half_swoosh_l(x):
    x = x.astype(mx.float16)
    return mx.logaddexp(mx.zeros_like(x), x - 4.0) - 0.08 * x - 0.035


def half_swoosh_r(x):
    x = x.astype(mx.float16)
    return mx.logaddexp(mx.zeros_like(x), x - 1.0) - 0.08 * x - 0.313261687


def half_biasnorm(x, bias, log_scale):
    # Rescale before squaring to avoid FP16 overflow, keeping storage and
    # explicit arithmetic FP16. Native reductions may use wider accumulators.
    x = x.astype(mx.float16)
    diff = x - bias.astype(mx.float16)
    largest = mx.maximum(mx.max(mx.abs(diff), axis=-1, keepdims=True), 1e-6)
    normalized = diff / largest
    denom = largest * mx.sqrt(mx.mean(normalized * normalized, axis=-1, keepdims=True))
    return x * (mx.exp(log_scale.astype(mx.float16)) / denom)


def scaled_rms(x):
    largest = mx.maximum(mx.max(mx.abs(x)), 1e-6)
    normalized = x / largest
    return largest * mx.sqrt(mx.mean(normalized * normalized))


def half_timestep(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = mx.exp(-math.log(max_period) * mx.arange(half, dtype=mx.float16) / half)
    if timesteps.ndim == 2:
        timesteps = timesteps.T
    args = timesteps.astype(mx.float16)[..., None] * freqs[None]
    emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
    if dim % 2:
        emb = mx.concatenate([emb, mx.zeros_like(emb[..., :1])], axis=-1)
    return emb


def half_position(self, x, left_context_len=0):
    length = x.shape[0] + left_context_len
    positions = mx.arange(-(length - 1), length, dtype=mx.float16)[:, None]
    freqs = 1 + mx.arange(self.embed_dim // 2, dtype=mx.float16)
    compression = math.sqrt(self.embed_dim)
    compressed = (
        compression
        * mx.sign(positions)
        * (mx.log(mx.abs(positions) + compression) - math.log(compression))
    )
    angle = mx.arctan(
        compressed / (self.length_factor * self.embed_dim / (2 * math.pi))
    )
    pe = mx.stack([mx.cos(angle * freqs), mx.sin(angle * freqs)], axis=-1).reshape(
        2 * length - 1, -1
    )
    pe = mx.concatenate([pe[:, :-1], mx.ones((len(pe), 1), dtype=mx.float16)], axis=-1)
    center = len(pe) // 2
    return pe[center - (x.shape[0] + left_context_len) + 1 : center + x.shape[0]][None]


class BlockAttention:
    """Store projections, recomputing small query blocks for each consumer."""

    def __init__(self, q, k, p, pos, key_mask, mask, block_size):
        self.q, self.k, self.p, self.pos = q, k, p, pos
        self.key_mask, self.mask = key_mask, mask
        self.block_size = block_size
        self.shape = (q.shape[0], q.shape[1], q.shape[2], k.shape[-1])
        mx.eval(q, k, p, pos)

    def __getitem__(self, head_slice):
        return BlockAttention(
            self.q[head_slice],
            self.k[head_slice],
            self.p[head_slice],
            self.pos[head_slice],
            self.key_mask,
            self.mask,
            self.block_size,
        )

    def apply(self, value):
        time = self.shape[-1]
        mx.eval(value)
        outputs = []
        for start in range(0, time, self.block_size):
            end = min(time, start + self.block_size)
            scores = self.q[:, :, start:end] @ self.k
            relative = self.p[:, :, start:end] @ self.pos
            indices = (time - 1 - mx.arange(start, end))[:, None] + mx.arange(time)[
                None
            ]
            relative = mx.take_along_axis(relative, indices[None, None], axis=-1)
            scores = scores + relative
            if self.mask is not None:
                mask = (
                    self.mask[start:end]
                    if self.mask.ndim == 2
                    else self.mask[:, start:end]
                )
                mask = mask[None, None] if self.mask.ndim == 2 else mask[None]
                scores = mx.where(mask, -1000.0, scores)
            if self.key_mask is not None:
                scores = mx.where(self.key_mask[None, :, None, :], -1000.0, scores)
            probabilities = mx.softmax(scores, axis=-1, precise=False)
            out = probabilities @ value
            mx.eval(out)
            outputs.append(out)
            del scores, relative, probabilities
        return mx.concatenate(outputs, axis=2)


def block_attention(self, x, pos_emb, key_padding_mask=None, attn_mask=None):
    x = self.in_proj(x)
    time, batch, _ = x.shape
    heads = self.num_heads
    query_dim = self.query_head_dim * heads
    q = (
        x[..., :query_dim]
        .reshape(time, batch, heads, self.query_head_dim)
        .transpose(2, 1, 0, 3)
    )
    k = (
        x[..., query_dim : 2 * query_dim]
        .reshape(time, batch, heads, self.query_head_dim)
        .transpose(2, 1, 3, 0)
    )
    p = (
        x[..., 2 * query_dim :]
        .reshape(time, batch, heads, self.pos_head_dim)
        .transpose(2, 1, 0, 3)
    )
    pos = (
        self.linear_pos(pos_emb)
        .reshape(-1, 2 * time - 1, heads, self.pos_head_dim)
        .transpose(2, 0, 3, 1)
    )
    return BlockAttention(q, k, p, pos, key_padding_mask, attn_mask, self._block_size)


def self_attention(self, x, attn_weights):
    time, batch, _ = x.shape
    heads = attn_weights.shape[0]
    x = self.in_proj(x).reshape(time, batch, heads, -1).transpose(2, 1, 0, 3)
    x = (
        attn_weights.apply(x)
        if isinstance(attn_weights, BlockAttention)
        else attn_weights @ x
    )
    x = x.transpose(2, 1, 0, 3).reshape(time, batch, -1)
    return self.whiten(self.out_proj(x))


def nonlin_attention(self, x, attn_weights):
    x = self.in_proj(x)
    time, batch, _ = x.shape
    gate, value, other = mx.split(x, 3, axis=-1)
    value = self.whiten1(value) * self.tanh(gate)
    value = value.reshape(time, batch, attn_weights.shape[0], -1).transpose(2, 1, 0, 3)
    value = (
        attn_weights.apply(value)
        if isinstance(attn_weights, BlockAttention)
        else attn_weights @ value
    )
    value = value.transpose(2, 1, 0, 3).reshape(time, batch, -1)
    return self.whiten2(self.out_proj(value * other))


def bounded_layer(
    self, src, pos_emb, time_emb=None, attn_mask=None, src_key_padding_mask=None
):
    original = src
    attention = self.self_attn_weights(
        src, pos_emb=pos_emb, attn_mask=attn_mask, key_padding_mask=src_key_padding_mask
    )
    if isinstance(attention, mx.array):
        mx.eval(attention)
    if time_emb is not None:
        src = src + time_emb
    src = src + self.feed_forward1(src)
    mx.eval(src)
    src = src + self.nonlin_attention(src, attention[:1])
    mx.eval(src)
    src = src + self.self_attn1(src, attention)
    mx.eval(src)
    if self.use_conv:
        if time_emb is not None:
            src = src + time_emb
        src = src + self.conv_module1(src, src_key_padding_mask=src_key_padding_mask)
        mx.eval(src)
    src = src + self.feed_forward2(src)
    src = self.bypass_mid(original, src)
    mx.eval(src)
    src = src + self.self_attn2(src, attention)
    mx.eval(src)
    del attention
    if self.use_conv:
        if time_emb is not None:
            src = src + time_emb
        src = src + self.conv_module2(src, src_key_padding_mask=src_key_padding_mask)
        mx.eval(src)
    src = src + self.feed_forward3(src)
    return self.bypass(original, self.norm(src))


def half_head(self, x):
    x = self.out(x).astype(mx.float16)
    magnitude, phase = mx.split(x, 2, axis=-1)
    magnitude = mx.minimum(mx.exp(magnitude), 100.0)
    # MLX exposes complex64 only: FFT is the unavoidable wider storage stage.
    spec = magnitude * (mx.cos(phase).astype(mx.complex64) + 1j * mx.sin(phase))
    return self.istft(spec)


def half_istft(self, spec):
    window = self.window.astype(mx.float16)
    frames = mx.fft.irfft(spec, n=1024, axis=-1).astype(mx.float16) * window
    batch, time, _ = frames.shape
    wave, envelope = None, None
    square = window * window
    for part in range(4):
        start, end = part * 256, (part + 1) * 256
        segment = mx.pad(
            frames[:, :, start:end].reshape(batch, time * 256),
            ((0, 0), (start, 1024 - end)),
        )
        win = mx.pad(
            mx.broadcast_to(square[start:end], (time, 256)).reshape(-1),
            ((start, 1024 - end),),
        )
        wave = segment if wave is None else wave + segment
        envelope = win if envelope is None else envelope + win
    return wave[:, 512:-512] / envelope[512:-512]


def install(worker, options):
    """Install options after loading, before any synthesis in this process."""
    global _installed
    if _installed:
        raise RuntimeError("Optimization variants require separate processes")
    options = dict(options)
    if options.get("precision") == "half" and worker.mode == "fp32":
        raise ValueError("FP16 compute requires fp16, int8 or int4 weights")
    if options.get("block_size") and options.get("eval_attention"):
        raise ValueError("Block attention cannot use the dense evaluation boundary")
    _installed = True
    worker.optimization_options = options
    worker.optimization_stats = dict(
        approx_computed=0, approx_reused=0, approx_deltas=[]
    )
    half = options.get("precision") == "half"
    if half:
        left, right = half_swoosh_l, half_swoosh_r
        norm = half_biasnorm
        if options.get("fused"):
            left, right, norm = mx.compile(left), mx.compile(right), mx.compile(norm)
        layers.swoosh_l = weights.swoosh_l = left
        layers.swoosh_r = weights.swoosh_r = right

        def biasnorm(self, x):
            if self.channel_dim != -1:
                raise ValueError("FP16 optimization expects last-axis BiasNorm")
            return norm(x, self.bias, self.log_scale)

        layers.BiasNorm.__call__ = biasnorm
        zipformer.timestep_embedding = half_timestep
        zipformer.CompactRelPositionalEncoding.__call__ = half_position

        def steps(t_start=0.0, t_end=1.0, num_step=10, t_shift=1.0):
            t = mx.linspace(t_start, t_end, num_step + 1, dtype=mx.float16)
            return t_shift * t / (1 + (t_shift - 1) * t)

        solver.get_time_steps = steps
        vocos.Head.__call__ = half_head
        vocos.ISTFT.__call__ = half_istft
        worker.vocoder.head.istft.window = worker.vocoder.head.istft.window.astype(
            mx.float16
        )

    if options.get("fixed_cache"):
        original_position = zipformer.CompactRelPositionalEncoding.__call__

        def cached_position(self, x, left_context_len=0):
            key = (x.shape[0], left_context_len)
            cache = getattr(self, "_position_cache", None)
            if cache is None:
                cache = OrderedDict()
                self._position_cache = cache
            if key not in cache:
                value = original_position(self, x, left_context_len)
                mx.eval(value)
                if len(cache) >= 4:
                    cache.popitem(last=False)
                cache[key] = value
            return cache[key]

        zipformer.CompactRelPositionalEncoding.__call__ = cached_position
        originals = {
            layers.Linear: layers.Linear.__call__,
            weights.PackedLinear: weights.PackedLinear.__call__,
        }
        for cls, original in originals.items():

            def cached_linear(self, x, _original=original):
                if not getattr(self, "_constant_position", False):
                    return _original(self, x)
                key = (tuple(x.shape), str(x.dtype))
                cache = getattr(self, "_projection_cache", None)
                if cache is None:
                    cache = OrderedDict()
                    self._projection_cache = cache
                if key not in cache:
                    result = _original(self, x)
                    mx.eval(result)
                    if len(cache) >= 4:
                        cache.popitem(last=False)
                    cache[key] = result
                return cache[key]

            cls.__call__ = cached_linear
        for name, module in worker.model.named_modules():
            if name.endswith(".linear_pos"):
                module._constant_position = True

    if options.get("relative_view"):

        def relative_view(scores, length):
            heads, batch, time, width = scores.shape
            if time != length or width != 2 * length - 1:
                raise ValueError("Unexpected relative attention shape")
            return mx.as_strided(
                scores,
                shape=(heads, batch, time, time),
                strides=(batch * time * width, time * width, width - 1, 1),
                offset=length - 1,
            )

        zipformer._relative_to_absolute = relative_view

    if options.get("eval_attention"):
        original_attention = zipformer.RelPositionMultiheadAttentionWeights.__call__

        def evaluated_attention(self, *args, **kwargs):
            result = original_attention(self, *args, **kwargs)
            mx.eval(result)
            return result

        zipformer.RelPositionMultiheadAttentionWeights.__call__ = evaluated_attention

    if options.get("block_size"):
        zipformer.RelPositionMultiheadAttentionWeights.__call__ = block_attention
        zipformer.SelfAttention.__call__ = self_attention
        zipformer.NonlinAttention.__call__ = nonlin_attention
        for _, module in worker.model.named_modules():
            if isinstance(module, zipformer.RelPositionMultiheadAttentionWeights):
                module._block_size = int(options["block_size"])
    if options.get("intralayer"):
        zipformer.Zipformer2EncoderLayer.__call__ = bounded_layer

    if options.get("fixed_cache") or options.get("approx_threshold"):

        def decoder(self, x, t=None, padding_mask=None, guidance_scale=None):
            x = self.in_proj(x.transpose(1, 0, 2))
            if t is not None:
                key = (
                    float(t.reshape(-1)[0].item()),
                    float(guidance_scale.reshape(-1)[0].item())
                    if guidance_scale is not None
                    else None,
                    t.shape,
                )
                cache = getattr(self, "_time_cache", None)
                if cache is None:
                    cache = {}
                    self._time_cache = cache
                if options.get("fixed_cache") and key in cache:
                    time = cache[key]
                else:
                    time = zipformer.timestep_embedding(t, self.time_embed_dim)
                    if (
                        guidance_scale is not None
                        and self.guidance_scale_embed is not None
                    ):
                        time = time + self.guidance_scale_embed(
                            zipformer.timestep_embedding(
                                guidance_scale, self.guidance_scale_embed_dim
                            )
                        )
                    time = self.time_embed(time)
                    if options.get("fixed_cache"):
                        mx.eval(time)
                        if len(cache) >= 16:
                            cache.clear()
                        cache[key] = time
            else:
                time = None
            first = None
            for index, module in enumerate(self.encoders):
                x = module(
                    x, time_emb=time, src_key_padding_mask=padding_mask, attn_mask=None
                )
                if index == 0 and t is not None and options.get("approx_threshold"):
                    mx.eval(x)
                    first = x
                    previous = getattr(self, "_last_first", None)
                    residual = getattr(self, "_last_residual", None)
                    if previous is not None and previous.shape == first.shape:
                        delta = float(
                            (
                                scaled_rms(first - previous)
                                / mx.maximum(scaled_rms(previous), 1e-6)
                            ).item()
                        )
                        if not math.isfinite(delta):
                            raise RuntimeError(
                                "Non-finite approximate-cache error metric"
                            )
                        worker.optimization_stats["approx_deltas"].append(delta)
                        if delta < options["approx_threshold"]:
                            x = first + residual
                            worker.optimization_stats["approx_reused"] += 1
                            break
            else:
                if first is not None:
                    self._last_first = first
                    self._last_residual = x - first
                    mx.eval(self._last_residual)
                    worker.optimization_stats["approx_computed"] += 1
            return self.out_proj(x).transpose(1, 0, 2)

        zipformer.TTSZipformer.__call__ = decoder

    if options.get("approx_threshold"):
        original_sample = worker.model.sample

        def sample(*args, **kwargs):
            worker.model.fm_decoder._last_first = None
            worker.model.fm_decoder._last_residual = None
            try:
                return original_sample(*args, **kwargs)
            finally:
                worker.model.fm_decoder._last_first = None
                worker.model.fm_decoder._last_residual = None

        worker.model.sample = sample

    if options.get("vocos_chunk"):
        original_decode = worker.vocoder.decode

        def decode(features):
            total = features.shape[1]
            blocks = []
            size = int(options["vocos_chunk"])
            halo = 29
            for start in range(0, total - 1, size):
                end = min(total - 1, start + size)
                left = max(0, start - halo)
                right = min(total, end + halo)
                value = original_decode(features[:, left:right])
                value = value[:, (start - left) * 256 : (end - left) * 256]
                mx.eval(value)
                blocks.append(value)
            return mx.concatenate(blocks, axis=-1)

        worker.vocoder.decode = decode


def bounded_text(
    worker, text, prompt_tokens, prompt_frames, speed, min_chars, max_seconds
):
    from .worker import split_text

    original = split_text(text, min_chars)
    maximum = int(max_seconds * 24000 / 256)
    out = []
    for chunk in original:
        while chunk:

            def length(part):
                return math.ceil(
                    prompt_frames
                    / len(prompt_tokens[0])
                    * len(worker.tokenizer.texts_to_token_ids([part])[0])
                    / speed
                )

            if length(chunk) <= maximum:
                out.append(chunk)
                break
            lo, hi = 1, len(chunk)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if length(chunk[:mid]) <= maximum:
                    lo = mid
                else:
                    hi = mid - 1
            cut = lo
            for i in range(lo - 1, max(0, lo // 2) - 1, -1):
                if chunk[i] in "，,、：:；; ":
                    cut = i + 1
                    break
            out.append(chunk[:cut])
            chunk = chunk[cut:]
    return out
