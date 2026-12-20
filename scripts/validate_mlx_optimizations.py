"""Validate fixed-noise inference and masked odd/even lengths across MLX presets."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def child(args):
    import mlx.core as mx
    import numpy as np
    from mlx_zipvoice.worker import Worker
    from mlx_zipvoice import zipformer
    from mlx.utils import tree_flatten

    mx.set_cache_limit(0)
    fixture = np.load(args.fixture / "torch-golden.npz")
    meta = json.loads((args.fixture / "inputs.json").read_text())
    if args.preset == "fast":
        worker = Worker(args.model_dir, args.mode)
        if worker.optimization_options != {
            "precision": "half",
            "fused": True,
            "relative_view": True,
        }:
            raise AssertionError("Default worker does not select FP16 fast preset")
    else:
        worker = Worker(args.model_dir, args.mode, "layer", args.preset)
    model, vocoder = worker.model, worker.vocoder
    for name, parameter in tree_flatten(model.parameters()) + tree_flatten(
        vocoder.parameters()
    ):
        if (
            mx.issubdtype(parameter.dtype, mx.floating)
            and parameter.dtype != mx.float16
        ):
            raise AssertionError(
                f"{name}: unexpected floating parameter {parameter.dtype}"
            )
    results, tensors = {}, {}
    expected_path = args.output / (args.mode + "-fp16.npz")
    expected = None if args.preset == "fp16" else np.load(expected_path)

    def check(name, actual):
        mx.eval(actual)
        a = np.array(actual)
        if actual.dtype != mx.float16:
            raise AssertionError(f"{name}: expected FP16, got {actual.dtype}")
        if not np.isfinite(a).all():
            raise AssertionError(f"{name}: non-finite result")
        tensors[name] = a
        result = dict(shape=list(a.shape), dtype=str(actual.dtype), finite=True)
        if expected is not None:
            b = expected[name]
            if a.shape != b.shape:
                raise AssertionError(f"{name}: shape changed")
            difference = a.astype(np.float64) - b.astype(np.float64)
            result.update(
                exact=bool(np.array_equal(a, b)),
                max_abs_error=float(np.max(np.abs(difference))),
                relative_rmse=float(
                    np.linalg.norm(difference)
                    / max(np.linalg.norm(b.astype(np.float64)), 1e-12)
                ),
            )
            if not result["exact"]:
                raise AssertionError(f"{name}: optimized result differs: {result}")
        results[name] = result

    def array(key):
        value = mx.array(fixture[key])
        return value.astype(mx.float16) if fixture[key].dtype.kind == "f" else value

    feat = array("prompt_features")
    text, mask = model.forward_text_inference_ratio_duration(
        meta["tokens"], meta["prompt_tokens"], mx.array([feat.shape[1]]), 1.0
    )
    check("text_condition", text)
    if not np.array_equal(np.array(mask), fixture["padding_mask"]):
        raise AssertionError("Full-sequence padding mask changed")
    noise, speech = array("initial_noise"), array("speech_condition")
    check(
        "velocity",
        model.solver.model(
            t=mx.array(0.0, dtype=mx.float16),
            x=noise,
            text_condition=text,
            speech_condition=speech,
            padding_mask=mask,
            guidance_scale=3.0,
        ),
    )
    sampled = model.solver.sample(
        x=noise,
        text_condition=text,
        speech_condition=speech,
        padding_mask=mask,
        num_step=4,
        guidance_scale=3.0,
        t_shift=0.5,
    )
    check("sampled_features", sampled)
    check("waveform", vocoder.decode(sampled[:, feat.shape[1] :] / 0.1))
    for size in (91, 96):
        prefix = f"case{size}_"
        check(
            prefix + "velocity",
            model.solver.model(
                t=mx.array(0.37, dtype=mx.float16),
                x=array(prefix + "x"),
                text_condition=array(prefix + "text"),
                speech_condition=array(prefix + "speech"),
                padding_mask=array(prefix + "mask"),
                guidance_scale=3.0,
            ),
        )
    # Independently index the relative logits to cover heads, batches, and
    # odd/even lengths; this checks the zero-copy view's memory layout.
    for length in (1, 3, 7, 91, 96):
        scores = mx.arange(4 * 2 * length * (2 * length - 1), dtype=mx.float32)
        scores = scores.reshape(4, 2, length, 2 * length - 1)
        indices = (length - 1 - mx.arange(length))[:, None] + mx.arange(length)[None]
        indexed = mx.take_along_axis(scores, indices[None, None], axis=-1)
        actual = zipformer._relative_to_absolute(scores, length)
        if not np.array_equal(np.array(actual), np.array(indexed)):
            raise AssertionError(f"Relative-position layout mismatch at {length}")
    if "torch" in sys.modules or "torchaudio" in sys.modules:
        raise AssertionError("Torch imported into MLX validation")
    if args.preset == "fp16":
        np.savez(expected_path, **tensors)
    report = dict(
        mode=args.mode,
        preset=args.preset,
        mlx=mx.__version__,
        torch_imported=False,
        default_worker_checked=args.preset == "fast",
        floating_parameters_fp16=True,
        relative_view_cases=5,
        results=results,
    )
    (args.output / f"{args.mode}-{args.preset}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--fixture", type=Path, default=Path("dist/mlx-parity"))
    parser.add_argument(
        "--output", type=Path, default=Path("dist/mlx-optimization-parity")
    )
    parser.add_argument("--modes", default="int4,fp16")
    parser.add_argument("--mode", help=argparse.SUPPRESS)
    parser.add_argument("--preset", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.preset:
        child(args)
        return
    reports = []
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    for mode in args.modes.split(","):
        for preset in ("fp16", "fast", "low-memory"):
            process = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--mode",
                    mode,
                    "--preset",
                    preset,
                    "--model-dir",
                    str(args.model_dir.resolve()),
                    "--fixture",
                    str(args.fixture.resolve()),
                    "--output",
                    str(args.output.resolve()),
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=300,
            )
            (args.output / f"{mode}-{preset}.log").write_text(process.stderr)
            if process.returncode:
                raise RuntimeError(
                    f"Validation failed: {mode}/{preset}: {process.stderr[-2000:]}"
                )
            reports.append(json.loads(process.stdout))
            print(mode, preset, "passed", flush=True)
    (args.output / "results.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
