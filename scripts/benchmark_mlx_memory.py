"""Measure complete MLX speech inference in fresh, Torch-free processes."""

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

ROOT = Path(__file__).resolve().parents[1]
NAMES = "user_time system_time pkg_idle_wkups interrupt_wkups pageins wired_size resident_size phys_footprint proc_start_abstime proc_exit_abstime child_user_time child_system_time child_pkg_idle_wkups child_interrupt_wkups child_pageins child_elapsed_abstime diskio_bytesread diskio_byteswritten cpu_time_qos_default cpu_time_qos_maintenance cpu_time_qos_background cpu_time_qos_utility cpu_time_qos_legacy cpu_time_qos_user_initiated cpu_time_qos_user_interactive billed_system_time serviced_system_time logical_writes lifetime_max_phys_footprint instructions cycles billed_energy serviced_energy interval_max_phys_footprint runnable_time".split()


class Usage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in NAMES]


def child(args):
    import mlx.core as mx
    import soundfile as sf
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_zipvoice.worker import Worker

    if args.cache_limit_mib is not None:
        mx.set_cache_limit(int(args.cache_limit_mib * 1048576))
    proc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    proc.proc_pid_rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    proc.proc_pid_rusage.restype = ctypes.c_int

    def memory():
        usage = Usage()
        if proc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage)):
            raise OSError(ctypes.get_errno(), "proc_pid_rusage")
        return dict(
            rss_bytes=usage.resident_size,
            footprint_bytes=usage.phys_footprint,
            peak_footprint_bytes=usage.lifetime_max_phys_footprint,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            mlx_active_bytes=mx.get_active_memory(),
            mlx_cache_bytes=mx.get_cache_memory(),
            mlx_peak_active_bytes=mx.get_peak_memory(),
        )

    report = dict(
        mode=args.mode,
        mlx=mx.__version__,
        cache_limit_mib=args.cache_limit_mib,
        eval_boundary=args.eval_boundary,
        preset=args.preset,
        stages=[dict(stage="runtime_imported", **memory())],
    )
    started = time.perf_counter()
    worker = Worker(args.model_dir, args.mode, args.eval_boundary, args.preset)
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    report["stages"].append(
        dict(
            stage="model_ready", load_seconds=time.perf_counter() - started, **memory()
        )
    )
    report["logical_model_bytes"] = sum(
        v.nbytes for _, v in tree_flatten(worker.model.parameters())
    ) + sum(v.nbytes for _, v in tree_flatten(worker.vocoder.parameters()))
    for label, text in [
        ("short_1", SHORT),
        ("short_2", SHORT),
        ("long_1", LONG),
        ("long_2", LONG),
    ]:
        mx.reset_peak_memory()
        peaks = {}
        samples = 0
        errors = []
        stop = threading.Event()

        def sample():
            nonlocal samples
            while not stop.is_set():
                try:
                    for key, value in memory().items():
                        peaks[key] = max(peaks.get(key, 0), value)
                    samples += 1
                except Exception as ex:
                    errors.append(str(ex))
                stop.wait(0.01)

        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        path = args.output / (args.mode + "-" + label + ".wav")
        try:
            result = worker.generate(
                dict(
                    text=text,
                    reference=str(args.reference),
                    reference_text=args.reference_text,
                    output=str(path),
                    steps=4,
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
        stage = dict(
            stage=label,
            result=result,
            audio=audio,
            sampling=dict(
                requested_interval_ms=10, samples=samples, peaks=peaks, errors=errors
            ),
            **memory(),
        )
        report["stages"].append(stage)
        print(
            label,
            result,
            "peak MiB",
            stage["peak_footprint_bytes"] / 1048576,
            file=sys.stderr,
            flush=True,
        )
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    report["stages"].append(dict(stage="cache_released_immediate", **memory()))
    time.sleep(1)
    report["stages"].append(dict(stage="cache_released_after_one_second", **memory()))
    report["torch_imported"] = "torch" in sys.modules or "torchaudio" in sys.modules
    if report["torch_imported"]:
        raise RuntimeError("Torch imported in benchmark process")
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--modes", default="fp32,fp16,int8,int4")
    parser.add_argument("--cache-limit-mib", type=float)
    parser.add_argument("--eval-boundary", choices=("step", "layer"), default="step")
    parser.add_argument(
        "--preset", choices=("legacy", "fp16", "fast", "low-memory"), default="legacy"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "dist/mlx-memory")
    parser.add_argument("--mode", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cache_limit_mib is not None and (
        args.cache_limit_mib < 0
        or not __import__("math").isfinite(args.cache_limit_mib)
    ):
        parser.error("cache limit must be finite and non-negative")
    if args.preset != "legacy" and "fp32" in args.modes.split(",") and not args.mode:
        parser.error("FP16 compute presets require --modes fp16,int8,int4 or a subset")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode:
        child(args)
        return
    report = dict(
        reference=str(args.reference.resolve()),
        reference_text=args.reference_text,
        short_text=SHORT,
        long_text=LONG,
        steps=4,
        speed=1.0,
        min_chars=10,
        cache_limit_mib=args.cache_limit_mib,
        eval_boundary=args.eval_boundary,
        preset=args.preset,
        runs=[],
    )
    for mode in args.modes.split(","):
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--mode",
            mode,
            "--model-dir",
            str(args.model_dir.resolve()),
            "--reference",
            str(args.reference.resolve()),
            "--reference-text",
            args.reference_text,
            "--output",
            str(args.output.resolve()),
        ]
        if args.cache_limit_mib is not None:
            cmd += ["--cache-limit-mib", str(args.cache_limit_mib)]
        cmd += ["--eval-boundary", args.eval_boundary]
        cmd += ["--preset", args.preset]
        with (args.output / (mode + ".log")).open("w") as log:
            process = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=log, text=True, timeout=600
            )
        if process.returncode:
            raise RuntimeError("worker failed: " + mode + "; see its log")
        report["runs"].append(json.loads(process.stdout))
        (args.output / "results.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        print(mode, report["runs"][-1]["stages"][-1], flush=True)


if __name__ == "__main__":
    main()
