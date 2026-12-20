#!/usr/bin/env python3
"""Measure the actual PyTorch worker, including Metal allocations on macOS.

Run with models/.venv/bin/python. Each device gets a fresh process; short and
long prompts are then repeated within that process to measure resident reuse.
"""

import argparse
import contextlib
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REVISION = "2f7326fbfe999a3ad179e3f1af82a424d4a62819"
SHORT = "你好，这是由 isay 生成的一段语音。"
LONG = "这是一次本地语音合成的内存测试。我们使用同一段参考录音，生成一段更长的中文语音，观察模型加载与推理期间的内存占用，并记录输出音频的长度和合成耗时。"


def memory(torch, device):
    snapshot = {
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024)
    }
    if sys.platform == "darwin":
        # rusage_info_v4, from the macOS SDK's sys/resource.h.
        names = "user_time system_time pkg_idle_wkups interrupt_wkups pageins wired_size resident_size phys_footprint proc_start_abstime proc_exit_abstime child_user_time child_system_time child_pkg_idle_wkups child_interrupt_wkups child_pageins child_elapsed_abstime diskio_bytesread diskio_byteswritten cpu_time_qos_default cpu_time_qos_maintenance cpu_time_qos_background cpu_time_qos_utility cpu_time_qos_legacy cpu_time_qos_user_initiated cpu_time_qos_user_interactive billed_system_time serviced_system_time logical_writes lifetime_max_phys_footprint instructions cycles billed_energy serviced_energy interval_max_phys_footprint runnable_time".split()

        class Usage(ctypes.Structure):
            _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in names]

        libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        usage = Usage()
        if libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage)) != 0:
            raise OSError(ctypes.get_errno(), "proc_pid_rusage")
        snapshot.update(rss_bytes=usage.resident_size,
                        footprint_bytes=usage.phys_footprint,
                        peak_footprint_bytes=usage.lifetime_max_phys_footprint)
    else:
        snapshot["rss_bytes"] = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    if device == "mps":
        torch.mps.synchronize()
        snapshot.update(mps_tensor_bytes=torch.mps.current_allocated_memory(),
                        mps_driver_bytes=torch.mps.driver_allocated_memory())
    return snapshot


def child(args):
    sys.path.insert(0, str(args.model_dir / ("ZipVoice-" + SOURCE_REVISION)))
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        import torchaudio
        import soundfile
        import safetensors.torch
        from vocos import Vocos
        from zipvoice.models.zipvoice_distill import ZipVoiceDistill
        from zipvoice.tokenizer.tokenizer import EmiliaTokenizer
        from zipvoice.utils.feature import VocosFbank

        spec = importlib.util.spec_from_file_location("isay_worker", ROOT / "scripts/torch_worker.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        stages = [{"stage": "runtime_imported", **memory(torch, args.device)}]
        started = time.perf_counter()
        worker = module.Worker(argparse.Namespace(
            source_dir=str(args.model_dir / ("ZipVoice-" + SOURCE_REVISION)),
            model_dir=str(args.model_dir), device=args.device, threads=args.threads))
        worker.sync()
        stages.append({"stage": "model_ready", "load_seconds": time.perf_counter() - started,
                       **memory(torch, args.device)})
        for label, text in [("short_1", SHORT), ("short_2", SHORT), ("long_1", LONG), ("long_2", LONG)]:
            output = args.output / (args.device + "-" + label + ".wav")
            result = worker.generate(dict(text=text, reference=str(args.reference),
                                          reference_text=args.reference_text,
                                          output=str(output), steps=args.steps,
                                          speed=1, min_chars=args.min_chars))
            stages.append({"stage": label, "result": result, **memory(torch, args.device)})
        if args.release_cache and args.device == "mps":
            worker.sync()
            torch.mps.empty_cache()
            stages.append({"stage": "cache_released", **memory(torch, args.device)})
    print(json.dumps(dict(device=args.device, stages=stages), ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--devices", default="cpu,mps")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--min-chars", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release-cache", action="store_true", help="also measure MPS after releasing unused allocator cache")
    parser.add_argument("--device", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.device:
        child(args)
        return
    report = dict(platform=platform.platform(), python=sys.version,
                  reference=str(args.reference.resolve()), reference_text=args.reference_text,
                  threads=args.threads, steps=args.steps, min_chars=args.min_chars,
                  release_cache=args.release_cache,
                  short_text=SHORT, long_text=LONG, runs=[])
    for device in args.devices.split(","):
        command = [sys.executable, str(Path(__file__).resolve()),
                   "--device", device, "--model-dir", str(args.model_dir.resolve()),
                   "--reference", str(args.reference.resolve()), "--reference-text", args.reference_text,
                   "--threads", str(args.threads), "--steps", str(args.steps),
                   "--min-chars", str(args.min_chars), "--output", str(args.output.resolve())]
        if args.release_cache:
            command.append("--release-cache")
        with (args.output / (device + ".log")).open("w") as log:
            process = subprocess.run(command, capture_output=False, stdout=subprocess.PIPE, stderr=log, text=True, timeout=600)
        if process.returncode:
            report["runs"].append(dict(device=device, error="worker failed; see " + device + ".log"))
        else:
            report["runs"].append(json.loads(process.stdout))
        (args.output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report["runs"][-1], ensure_ascii=False), flush=True)
    if any("error" in run for run in report["runs"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
