"""Torch-free reference audio frontend matching ZipVoice's VocosFbank."""

import math
import numpy as np
from scipy import fft, signal


def resample(wave, source_rate, target_rate=24000):
    if source_rate == target_rate:
        return wave
    divisor = math.gcd(source_rate, target_rate)
    orig, new = source_rate // divisor, target_rate // divisor
    base = min(orig, new) * 0.99
    width = math.ceil(6 * orig / base)
    positions = np.arange(-width, width + orig, dtype=np.float32) / orig
    padded = np.pad(wave, (width, width + orig))
    phases = []
    for phase in range(new):
        t = np.clip((positions - np.float32(phase / new)) * base, -6, 6)
        window = np.cos(t * np.float32(math.pi / 12)) ** 2
        kernel = np.sinc(t) * window * np.float32(base / orig)
        values = signal.correlate(padded, kernel, mode="valid", method="direct")[::orig]
        phases.append(values)
    result = np.stack(phases, axis=-1).reshape(-1)
    return result[: math.ceil(len(wave) * new / orig)].astype(np.float32)


def mel_filter():
    freq = np.linspace(0, 12000, 513, dtype=np.float32)
    points = np.linspace(0, 2595 * math.log10(1 + 12000 / 700), 102, dtype=np.float32)
    hz = 700 * (10 ** (points / 2595) - 1)
    diffs = np.diff(hz)
    slopes = hz[None, :] - freq[:, None]
    return np.maximum(
        0, np.minimum(-slopes[:, :-2] / diffs[:-1], slopes[:, 2:] / diffs[1:])
    ).astype(np.float32)


MEL_FILTER = mel_filter()
WINDOW = (0.5 - 0.5 * np.cos(2 * math.pi * np.arange(1024) / 1024)).astype(np.float32)


def extract_features(wave):
    padded = np.pad(wave, (512, 512), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 1024)[::256]
    magnitude = np.abs(fft.rfft(frames * WINDOW, axis=-1))
    mel = np.log(np.maximum(magnitude @ MEL_FILTER, 1e-7)).astype(np.float32)
    # lhotse.compute_num_frames rounds sample count to the nearest hop.
    frames_count = (len(wave) + 128) // 256
    if len(mel) < frames_count:
        mel = np.pad(mel, ((0, frames_count - len(mel)), (0, 0)), mode="edge")
    return mel[:frames_count]
