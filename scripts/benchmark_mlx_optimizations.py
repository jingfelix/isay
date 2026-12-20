"""Compare individual MLX optimizations in fresh, sequential GPU processes."""

import argparse
import ctypes
import gc
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time
from benchmark_memory import SHORT, LONG
from benchmark_mlx_memory import Usage

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "legacy": {},
    "fp16": {"precision": "half"},
    "fused": {"precision": "half", "fused": True},
    "intralayer": {"precision": "half", "intralayer": True},
    "relative_view": {"precision": "half", "relative_view": True},
    "fused_view": {"precision": "half", "fused": True, "relative_view": True},
    "balanced": {
        "precision": "half",
        "fused": True,
        "relative_view": True,
        "eval_attention": True,
    },
    "block128": {"precision": "half", "block_size": 128},
    "fixed_cache": {"precision": "half", "fixed_cache": True},
    "vocos128": {"precision": "half", "vocos_chunk": 128},
    "text6s": {"precision": "half", "max_chunk_seconds": 6.0},
    "trim_reference": {
        "precision": "half",
        "trim_reference": True,
        "preserve_duration": True,
    },
    "step3": {"precision": "half", "steps": 3},
    "step2": {"precision": "half", "steps": 2},
    "approx015": {"precision": "half", "approx_threshold": 0.15},
    "approx03": {"precision": "half", "approx_threshold": 0.3},
}


def child(args):
    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    from mlx_zipvoice.worker import Worker
    from mlx.utils import tree_flatten

    options = VARIANTS[args.variant] if not args.options else json.loads(args.options)
    mx.set_cache_limit(0)
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    lib.proc_pid_rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    lib.proc_pid_rusage.restype = ctypes.c_int

    def memory():
        u = Usage()
        if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(u)):
            raise OSError(ctypes.get_errno(), "proc_pid_rusage")
        return dict(
            footprint_bytes=u.phys_footprint,
            peak_footprint_bytes=u.lifetime_max_phys_footprint,
            rss_bytes=u.resident_size,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            mlx_active_bytes=mx.get_active_memory(),
            mlx_cache_bytes=mx.get_cache_memory(),
            mlx_peak_active_bytes=mx.get_peak_memory(),
        )

    report = dict(
        variant=args.variant,
        mode=args.mode,
        mlx=mx.__version__,
        options=options,
        stages=[dict(stage="imports", **memory())],
    )
    worker = Worker(args.model_dir, args.mode, "layer", options)
    mx.synchronize()
    gc.collect()
    mx.clear_cache()
    report["stages"].append(dict(stage="model_ready", **memory()))
    report["logical_model_bytes"] = sum(
        v.nbytes for _, v in tree_flatten(worker.model.parameters())
    ) + sum(v.nbytes for _, v in tree_flatten(worker.vocoder.parameters()))
    root = args.output / args.variant / args.mode
    root.mkdir(parents=True, exist_ok=True)
    for label, text in [
        ("short_1", SHORT),
        ("short_2", SHORT),
        ("long_1", LONG),
        ("long_2", LONG),
        ("long_3", LONG),
    ]:
        mx.reset_peak_memory()
        stop = threading.Event()
        peaks = {}
        errors = []

        def sample():
            while not stop.is_set():
                try:
                    for key, value in memory().items():
                        peaks[key] = max(peaks.get(key, 0), value)
                except Exception as ex:
                    errors.append(str(ex))
                stop.wait(0.01)

        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        path = root / (label + ".wav")
        try:
            result = worker.generate(
                dict(
                    text=text,
                    reference=str(args.reference),
                    reference_text=args.reference_text,
                    output=str(path),
                    steps=options.get("steps", 4),
                    speed=1.0,
                    min_chars=10,
                )
            )
        finally:
            stop.set()
            thread.join()
        wav, sr = sf.read(path, dtype="float32")
        audio = dict(
            finite=bool(np.isfinite(wav).all()),
            rms=float(np.sqrt(np.mean(wav**2))),
            max_abs=float(np.max(np.abs(wav))),
            sample_rate=sr,
        )
        if not audio["finite"] or audio["rms"] == 0:
            raise RuntimeError("Invalid generated audio")
        report["stages"].append(
            dict(
                stage=label,
                result=result,
                audio=audio,
                sample_peaks=peaks,
                sampling_errors=errors,
                **memory(),
            )
        )
        print(
            label,
            result,
            "peak MiB",
            report["stages"][-1]["peak_footprint_bytes"] / 1048576,
            file=sys.stderr,
            flush=True,
        )
    report["optimization_stats"] = worker.optimization_stats
    report["torch_imported"] = "torch" in sys.modules or "torchaudio" in sys.modules
    if report["torch_imported"]:
        raise RuntimeError("Torch loaded into MLX process")
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    time.sleep(1)
    report["idle"] = memory()
    (root / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument(
        "--mode", choices=("int4", "int8", "fp16", "fp32"), default="int4"
    )
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--variant", help=argparse.SUPPRESS)
    parser.add_argument(
        "--options", help="Custom options JSON for combined/repeated experiments"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "dist/mlx-optimization")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.variant:
        child(args)
        return
    report = dict(
        mode=args.mode,
        reference=str(args.reference.resolve()),
        reference_text=args.reference_text,
        short_text=SHORT,
        long_text=LONG,
        runs=[],
    )
    for variant in args.variants.split(","):
        if variant not in VARIANTS and not args.options:
            parser.error("Unknown variant " + variant)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--variant",
            variant,
            "--mode",
            args.mode,
            "--model-dir",
            str(args.model_dir.resolve()),
            "--output",
            str(args.output.resolve()),
            "--reference",
            str(args.reference.resolve()),
            "--reference-text",
            args.reference_text,
        ]
        if args.options:
            cmd.extend(["--options", args.options])
        folder = args.output / variant / args.mode
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "run.log").open("w") as log:
            process = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=log, text=True, timeout=600
            )
        if process.returncode:
            run = dict(
                variant=variant,
                error="worker failed; see run.log",
                exit_code=process.returncode,
            )
        else:
            run = json.loads(process.stdout)
        report["runs"].append(run)
        (args.output / ("results-" + args.mode + ".json")).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        if "error" in run:
            print(variant, "FAILED", flush=True)
        else:
            stage = run["stages"][-1]
            print(
                variant,
                "peak MiB",
                stage["peak_footprint_bytes"] / 1048576,
                "long ms",
                stage["result"]["elapsed_millis"],
                flush=True,
            )
    if any("error" in run for run in report["runs"]):
        raise SystemExit("One or more variants failed; inspect results and run.log")


if __name__ == "__main__":
    main()
