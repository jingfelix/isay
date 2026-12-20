"""Experimental Torch-free MLX speech worker for benchmark use."""

import re
import sys
import time
from pathlib import Path
import mlx.core as mx
import numpy as np
import soundfile as sf
from .weights import load
from .tokenizer import EmiliaTokenizer
from .frontend import resample, extract_features


def split_text(text, min_chars):
    # Preserve the CLI's punctuation/minimum-length behavior.
    chunks = []
    pending = ""
    for piece in re.findall(
        r"[^。！？!?；;.\n]+[。！？!?；;.\n]*|[。！？!?；;.\n]+", text
    ):
        pending += piece
        if len(pending.strip()) >= min_chars:
            chunks.append(pending.strip())
            pending = ""
    if pending.strip():
        if chunks:
            chunks[-1] += pending.strip()
        else:
            chunks.append(pending.strip())
    return chunks


class Worker:
    def __init__(self, model_dir, mode, eval_boundary="layer", optimizations=None):
        # FP16 compute is the default for the experimental half/quantized worker.
        # Pass "legacy" explicitly when reproducing the original benchmarks.
        from .optimizations import PRESETS, _installed

        if _installed:
            raise RuntimeError("MLX workers require separate processes per variant")
        if optimizations is None:
            optimizations = "legacy" if mode == "fp32" else "fast"
        if isinstance(optimizations, str):
            optimizations = dict(PRESETS[optimizations])
        if optimizations.get("precision") == "half" and mode == "fp32":
            raise ValueError("FP16 compute requires fp16, int8 or int4 weights")
        self.mode = mode
        self.dtype = mx.float32 if mode == "fp32" else mx.float16
        root = Path(model_dir)
        self.tokenizer = EmiliaTokenizer(str(root / "zipvoice-distill/tokens.txt"))
        self.model, self.vocoder = load(root, mode)
        for _, module in self.model.named_modules():
            if module.__class__.__name__ == "Zipformer2Encoder":
                module.materialize_layers = eval_boundary == "layer"
        mx.random.seed(42)
        self.optimization_options = {}
        self.optimization_stats = {}
        if optimizations:
            from .optimizations import install

            install(self, optimizations)

    def generate(self, req):
        started = time.perf_counter()
        data, sr = sf.read(req["reference"], dtype="float32", always_2d=True)
        if data.shape[1] != 1 or not len(data):
            raise ValueError("reference must be non-empty mono WAV")
        prompt = resample(data[:, 0], sr)
        original_frames = (len(prompt) + 128) // 256
        rms = float(np.sqrt(np.mean(prompt**2)))
        if not np.isfinite(rms) or rms <= 0:
            raise ValueError("invalid reference RMS")
        if self.optimization_options.get("trim_reference"):
            width = 480
            framed = np.pad(prompt, (0, (-len(prompt)) % width)).reshape(-1, width)
            energy = np.sqrt(np.mean(framed * framed, axis=-1))
            voiced = np.flatnonzero(energy > max(1e-4, float(energy.max()) * 0.02))
            if len(voiced):
                start = max(0, int(voiced[0]) * width - 3600)
                end = min(len(prompt), (int(voiced[-1]) + 1) * width + 3600)
                prompt = prompt[start:end]
                self.optimization_stats["reference_trim"] = dict(
                    start_sample=start,
                    end_sample=end,
                    original_frames=original_frames,
                    trimmed_frames=(len(prompt) + 128) // 256,
                )
        if rms < 0.1:
            prompt = prompt * (0.1 / rms)
        features = mx.array(extract_features(prompt)[None] * 0.1).astype(self.dtype)
        lens = mx.array([features.shape[1]], dtype=mx.int32)
        prompt_tokens = self.tokenizer.texts_to_token_ids([req["reference_text"]])
        if not prompt_tokens[0]:
            raise ValueError("empty reference tokens")
        samples = 0
        speed = req.get("speed", 1.0)
        if self.optimization_options.get("preserve_duration"):
            speed *= features.shape[1] / original_frames
        max_seconds = self.optimization_options.get("max_chunk_seconds")
        if max_seconds:
            from .optimizations import bounded_text

            chunks = bounded_text(
                self,
                req["text"],
                prompt_tokens,
                features.shape[1],
                speed,
                req.get("min_chars", 10),
                max_seconds,
            )
        else:
            chunks = split_text(req["text"], req.get("min_chars", 10))
        with sf.SoundFile(
            req["output"],
            mode="w",
            samplerate=24000,
            channels=1,
            format="WAV",
            subtype="PCM_16",
        ) as output:
            for chunk in chunks:
                tokens = self.tokenizer.texts_to_token_ids([chunk])
                if not tokens[0]:
                    raise ValueError("empty generated text tokens")
                prediction, *_ = self.model.sample(
                    tokens=tokens,
                    prompt_tokens=prompt_tokens,
                    prompt_features=features,
                    prompt_features_lens=lens,
                    speed=speed,
                    num_step=req.get("steps", 4),
                    t_shift=0.5,
                    guidance_scale=3.0,
                )
                mel = prediction / 0.1
                wav = mx.clip(self.vocoder.decode(mel).reshape(-1), -1, 1)
                if rms < 0.1:
                    wav = wav * (rms / 0.1)
                mx.eval(wav)
                cpu = np.array(wav, dtype=np.float32)
                if not np.isfinite(cpu).all():
                    raise ValueError("non-finite generated audio")
                output.write(cpu)
                samples += len(cpu)
                del prediction, mel, wav, cpu, _
        mx.synchronize()
        if "torch" in sys.modules or "torchaudio" in sys.modules:
            raise RuntimeError("Torch imported into MLX worker")
        duration = samples / 24000
        if not samples:
            raise ValueError("no audio generated")
        elapsed = time.perf_counter() - started
        return dict(
            provider="mlx",
            mode=self.mode,
            sample_rate=24000,
            num_samples=samples,
            duration_seconds=duration,
            elapsed_millis=round(elapsed * 1000),
            rtf=elapsed / duration,
        )
