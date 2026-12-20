"""Measure the preserved native sherpa-onnx daemon with the shared speech inputs."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import socket
import statistics
import subprocess
import threading
import time

from benchmark_memory import ROOT, SHORT, LONG
from benchmark_mlx_memory import Usage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary", type=Path, required=True, help="Original sherpa-onnx isay binary"
    )
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--providers", default="cpu,coreml")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "dist/sherpa-onnx-comparison"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import soundfile as sf

    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    lib.proc_pid_rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    lib.proc_pid_rusage.restype = ctypes.c_int

    def memory(pid):
        u = Usage()
        if lib.proc_pid_rusage(pid, 4, ctypes.byref(u)):
            raise OSError(ctypes.get_errno(), "proc_pid_rusage")
        return dict(
            rss_bytes=u.resident_size,
            footprint_bytes=u.phys_footprint,
            peak_footprint_bytes=u.lifetime_max_phys_footprint,
        )

    model_files = [
        args.model_dir / "sherpa-onnx-zipvoice-distill-int8-zh-en-emilia" / name
        for name in ("encoder.int8.onnx", "decoder.int8.onnx")
    ] + [args.model_dir / "vocos_24khz.onnx"]
    for p in model_files:
        if not p.is_file():
            raise FileNotFoundError(p)
    report = dict(
        platform=platform.platform(),
        reference=str(args.reference.resolve()),
        reference_text=args.reference_text,
        reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        short_text=SHORT,
        long_text=LONG,
        steps=4,
        threads=4,
        speed=1,
        min_chars=10,
        binary=str(args.binary.resolve()),
        binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        build_info=subprocess.check_output(
            ["go", "version", "-m", str(args.binary)], text=True
        ),
        model_files=[
            dict(
                name=str(p.relative_to(args.model_dir)),
                bytes=p.stat().st_size,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            )
            for p in model_files
        ],
        memory_scope="Native Go/sherpa/ORT daemon; Python measurement process excluded. RSS peaks are 10ms samples; footprint peak is native lifetime maximum.",
        runs=[],
    )
    for provider in args.providers.split(","):
        folder = args.output / provider
        folder.mkdir(parents=True, exist_ok=True)
        sock = Path(f"/tmp/isay-onnx-{os.getpid()}-{provider}.sock")
        if sock.exists():
            raise RuntimeError(f"Refusing to reuse existing socket {sock}")
        peaks, errors, stages = {}, [], []
        stop = threading.Event()
        with (folder / "run.log").open("w") as log:
            started = time.perf_counter()
            server = subprocess.Popen(
                [
                    str(args.binary.resolve()),
                    "serve",
                    "--socket",
                    str(sock),
                    "--model-dir",
                    str(args.model_dir.resolve()),
                    "--provider",
                    provider,
                    "--threads",
                    "4",
                    "--debug",
                ],
                stdout=log,
                stderr=log,
            )

            def sample():
                while not stop.is_set():
                    try:
                        for k, v in memory(server.pid).items():
                            peaks[k] = max(peaks.get(k, 0), v)
                    except OSError as ex:
                        errors.append(str(ex))
                    stop.wait(0.01)

            sampler = threading.Thread(target=sample, daemon=True)
            sampler.start()
            try:
                while not sock.exists():
                    if server.poll() is not None:
                        raise RuntimeError(
                            f"Daemon exited {server.returncode}; see {folder / 'run.log'}"
                        )
                    if time.perf_counter() - started > 180:
                        raise TimeoutError("Daemon initialization timed out")
                    time.sleep(0.05)
                stages.append(
                    dict(
                        stage="model_ready",
                        load_seconds=time.perf_counter() - started,
                        **memory(server.pid),
                    )
                )
                for label, text in (
                    ("short_1", SHORT),
                    ("short_2", SHORT),
                    ("long_1", LONG),
                    ("long_2", LONG),
                    ("long_3", LONG),
                ):
                    path = (folder / (label + ".wav")).resolve()
                    req = dict(
                        version=1,
                        generation=dict(
                            text=text,
                            reference=str(args.reference.resolve()),
                            reference_text=args.reference_text,
                            output=str(path),
                            steps=4,
                            speed=1,
                            min_chars=10,
                        ),
                    )
                    with socket.socket(
                        socket.AF_UNIX, socket.SOCK_STREAM
                    ) as connection:
                        connection.settimeout(300)
                        connection.connect(str(sock))
                        connection.sendall(
                            (json.dumps(req, ensure_ascii=False) + "\n").encode()
                        )
                        with connection.makefile("rb") as stream:
                            result = json.loads(stream.readline())
                    if result.get("error"):
                        raise RuntimeError(result["error"])
                    if (
                        result.get("version") != 1
                        or result["result"]["provider"] != provider
                    ):
                        raise RuntimeError("Unexpected daemon protocol/provider")
                    wav, sr = sf.read(path, dtype="float32")
                    audio = dict(
                        finite=bool(np.isfinite(wav).all()),
                        rms=float(np.sqrt(np.mean(wav * wav))),
                        max_abs=float(np.max(np.abs(wav))),
                        samples=len(wav),
                        sample_rate=sr,
                    )
                    if not audio["finite"] or audio["rms"] == 0 or sr != 24000:
                        raise RuntimeError("Invalid audio")
                    stages.append(
                        dict(
                            stage=label,
                            result=result["result"],
                            audio=audio,
                            **memory(server.pid),
                        )
                    )
                    print(provider, label, result["result"], flush=True)
                warm = [
                    s["result"] for s in stages if s["stage"] in ("long_2", "long_3")
                ]
                run = dict(
                    provider=provider,
                    stages=stages,
                    sampled_peaks=dict(peaks),
                    sampling_errors=list(errors),
                    warm_long_median_ms=statistics.median(
                        s["elapsed_millis"] for s in warm
                    ),
                    warm_long_median_rtf=statistics.median(s["rtf"] for s in warm),
                )
                (folder / "results.json").write_text(
                    json.dumps(run, ensure_ascii=False, indent=2) + "\n"
                )
                report["runs"].append(run)
                (args.output / "results.json").write_text(
                    json.dumps(report, ensure_ascii=False, indent=2) + "\n"
                )
            finally:
                stop.set()
                sampler.join()
                if server.poll() is None:
                    server.send_signal(signal.SIGINT)
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait(timeout=10)
                if sock.exists():
                    sock.unlink()


if __name__ == "__main__":
    main()
