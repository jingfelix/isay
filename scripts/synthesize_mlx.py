"""Synthesize a WAV with MLX ZipVoice, or compare floating/quantized voices."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
MODES = ("fp16", "fp32", "int8", "int4")


def single(args, output):
    import mlx.core as mx
    from mlx_zipvoice.worker import Worker

    mx.set_cache_limit(0)
    options = (
        {"relative_view": True, "eval_attention": True}
        if args.mode == "fp32"
        else ("low-memory" if args.low_memory else "fast")
    )
    print(f"Loading MLX ZipVoice ({args.mode})…", file=sys.stderr, flush=True)
    started = time.perf_counter()
    worker = Worker(args.model_dir, args.mode, "layer", options)
    load_seconds = time.perf_counter() - started
    mx.random.seed(args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep an existing output intact when loading or synthesis fails.
    with tempfile.TemporaryDirectory(prefix=".isay-mlx-", dir=output.parent) as tmp:
        temporary = Path(tmp) / "output.wav"
        req = dict(
            text=args.text,
            reference=str(args.reference.resolve()),
            reference_text=args.reference_text,
            output=str(temporary),
            steps=args.steps,
            speed=args.speed,
            min_chars=args.min_chars,
        )
        result = worker.generate(req)
        os.replace(temporary, output)
    result.update(output=str(output), seed=args.seed, load_seconds=load_seconds)
    print(
        f"{args.mode}: {output}\n"
        f"  Audio {result['duration_seconds']:.2f}s; synthesis "
        f"{result['elapsed_millis'] / 1000:.2f}s; RTF {result['rtf']:.3f}",
        file=sys.stderr,
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="Text to synthesize")
    parser.add_argument(
        "-r",
        "--reference",
        type=Path,
        required=True,
        help="Mono reference WAV specifying the voice",
    )
    parser.add_argument(
        "--reference-text", required=True, help="Exact transcript of the reference WAV"
    )
    parser.add_argument(
        "--mode",
        choices=MODES + ("all",),
        default="fp16",
        help="Weight precision; all creates four comparison WAVs",
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="WAV path, or directory for --mode all"
    )
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--min-chars", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--low-memory",
        action="store_true",
        help="Use the lower-memory FP16 compute preset",
    )
    parser.add_argument(
        "--play", action="store_true", help="Play generated WAVs using macOS afplay"
    )
    parser.add_argument(
        "--json", action="store_true", help="Print structured results to stdout"
    )
    args = parser.parse_args()
    if not args.text.strip() or not args.reference_text.strip():
        parser.error("text and reference transcript must be non-empty")
    if (
        args.steps < 1
        or args.min_chars < 1
        or not math.isfinite(args.speed)
        or args.speed <= 0
    ):
        parser.error("steps, min-chars and speed must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be between 0 and 2^32-1")
    if not args.reference.is_file():
        parser.error(f"Reference WAV does not exist: {args.reference}")
    if args.play and not shutil.which("afplay"):
        parser.error("--play requires macOS afplay")
    modes = MODES if args.mode == "all" else (args.mode,)
    for mode in modes:
        for name in ("zipvoice.safetensors", "vocos.safetensors", "conversion.json"):
            path = args.model_dir / "mlx-zipvoice" / mode / name
            if not path.is_file():
                parser.error(
                    f"Missing {path}; run scripts/convert_mlx_weights.py {mode} first"
                )
    output = (
        args.output
        or ROOT / "dist" / ("mlx-preview" if args.mode == "all" else "mlx-preview.wav")
    ).resolve()
    if args.mode != "all":
        if output == args.reference.resolve():
            parser.error("Output must differ from the reference WAV")
        if output.suffix.lower() != ".wav":
            parser.error("Single-mode output must have a .wav extension")
        if output.exists() and not output.is_file():
            parser.error("Single-mode output must be a WAV file path")
        results = [single(args, output)]
    else:
        if output.exists() and not output.is_dir():
            parser.error("--mode all requires an output directory")
        if args.reference.resolve() in [
            (output / (mode + ".wav")).resolve() for mode in modes
        ]:
            parser.error("Comparison outputs must differ from the reference WAV")
        output.mkdir(parents=True, exist_ok=True)
        results = []
        # Each worker installs its optimization variant process-wide. Keep the
        # comparison sequential and isolated, with the same inputs and seed.
        for mode in modes:
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--text=" + args.text,
                "--reference",
                str(args.reference.resolve()),
                "--reference-text=" + args.reference_text,
                "--model-dir",
                str(args.model_dir.resolve()),
                "--mode",
                mode,
                "--output",
                str(output / (mode + ".wav")),
                "--steps",
                str(args.steps),
                "--speed",
                str(args.speed),
                "--min-chars",
                str(args.min_chars),
                "--seed",
                str(args.seed),
                "--json",
            ]
            if args.low_memory:
                command.append("--low-memory")
            process = subprocess.run(
                command, stdout=subprocess.PIPE, text=True, check=True
            )
            results.append(json.loads(process.stdout)[0])
        manifest = dict(
            text=args.text,
            reference=str(args.reference.resolve()),
            reference_text=args.reference_text,
            steps=args.steps,
            speed=args.speed,
            seed=args.seed,
            low_memory=args.low_memory,
            results=results,
        )
        (output / "comparison.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        )
    if args.json:
        print(json.dumps(results, ensure_ascii=False), flush=True)
    if args.play:
        for result in results:
            print(f"Playing {result['mode']}…", file=sys.stderr, flush=True)
            subprocess.run(["afplay", result["output"]], check=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as ex:
        print(f"Synthesis failed: {ex}", file=sys.stderr)
        raise SystemExit(1)
