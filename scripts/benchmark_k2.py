"""Compare real ZipVoice inference with k2 Swoosh kernels and PyTorch fallback.

Use a dedicated environment containing the pinned production dependencies and
a matching k2 wheel. Each backend/device/precision runs in a fresh process.
"""

import argparse
import contextlib
import importlib.abc
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import types

from benchmark_memory import ROOT, SOURCE_REVISION, SHORT, LONG, memory


class DisableK2(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "k2" or fullname.startswith("k2."):
            raise ModuleNotFoundError("k2 deliberately disabled for fallback control")


def probe(args):
    import torch
    import k2

    results = []
    for dtype in (torch.float32, torch.float16):
        try:
            x = torch.tensor([-8.0, 0.0, 4.0, 12.0], device=args.device, dtype=dtype)
            for name in ("swoosh_l_forward", "swoosh_r_forward"):
                y = getattr(k2, name)(x)
                results.append(
                    dict(
                        operator=name,
                        input_dtype=str(dtype),
                        output_dtype=str(y.dtype),
                        output_device=str(y.device),
                        output=y.cpu().tolist(),
                    )
                )
        except RuntimeError as ex:
            print(
                json.dumps(
                    dict(
                        device=args.device,
                        supported=False,
                        error=str(ex),
                        partial_results=results,
                    )
                ),
                flush=True,
            )
            return
    print(
        json.dumps(dict(device=args.device, supported=True, results=results)),
        flush=True,
    )


def child(args):
    if args.backend == "fallback":
        sys.meta_path.insert(0, DisableK2())
    import torch
    import numpy as np
    import soundfile as sf

    with contextlib.redirect_stdout(sys.stderr):
        source_path = ROOT / "scripts/torch_worker.py"
        source = source_path.read_text()
        if args.precision == "fp16":
            # Match the earlier half-weight experiment: transfer directly in
            # FP16, rather than caching a complete FP32 copy on the GPU first.
            for net in ("model", "vocoder"):
                old = f"self.{net}.eval().to(self.device)"
                if source.count(old) != 1:
                    raise RuntimeError("Worker loading expression changed")
                source = source.replace(
                    old,
                    f"self.{net}.eval().to(device=self.device, dtype=torch.float16)",
                )
        module = types.ModuleType("k2_benchmark_worker")
        exec(compile(source, str(source_path), "exec"), module.__dict__)
        report = dict(
            backend=args.backend,
            device=args.device,
            precision=args.precision,
            torch=torch.__version__,
            k2_distribution=importlib.metadata.version("k2"),
            stages=[dict(stage="torch_imported", **memory(torch, args.device))],
        )
        started = time.perf_counter()
        worker = module.Worker(
            argparse.Namespace(
                source_dir=str(args.model_dir / ("ZipVoice-" + SOURCE_REVISION)),
                model_dir=str(args.model_dir),
                device=args.device,
                threads=args.threads,
            )
        )
        if args.precision == "fp16":
            worker.vocoder.head.out.register_forward_hook(
                lambda mod, inputs, value: value.float()
            )
            worker.vocoder.head.istft.float()
        worker.sync()
        report["k2_loaded"] = "k2" in sys.modules
        if report["k2_loaded"] != (args.backend == "k2"):
            raise RuntimeError("Actual k2 dispatch differs from requested backend")
        if args.backend == "k2":
            import k2

            original_functions = {}
            report["k2_call_counts"] = {}
            # Count actual invocations without adding GPU synchronization.
            for name in ("swoosh_l_forward", "swoosh_r_forward"):
                original = getattr(k2, name)
                original_functions[name] = original

                def counted(x, _name=name, _original=original):
                    key = _name + ":" + str(x.device) + ":" + str(x.dtype)
                    counts = report["k2_call_counts"]
                    counts[key] = counts.get(key, 0) + 1
                    return _original(x)

                setattr(k2, name, counted)
        report["weight_bytes"] = sum(
            p.numel() * p.element_size()
            for net in (worker.model, worker.vocoder)
            for p in net.parameters()
        )
        report["parameter_dtypes"] = sorted(
            {
                str(p.dtype)
                for net in (worker.model, worker.vocoder)
                for p in net.parameters()
            }
        )
        report["stages"].append(
            dict(
                stage="model_ready",
                load_seconds=time.perf_counter() - started,
                **memory(torch, args.device),
            )
        )
        folder = (
            args.output / f"{args.device}-{args.precision}-{args.backend}-{args.repeat}"
        )
        folder.mkdir(parents=True, exist_ok=True)
        for label, text in (
            ("short_1", SHORT),
            ("short_2", SHORT),
            ("long_1", LONG),
            ("long_2", LONG),
            ("long_3", LONG),
        ):
            amp = (
                torch.autocast(args.device, dtype=torch.float16)
                if args.precision == "fp16"
                else contextlib.nullcontext()
            )
            with amp:
                result = worker.generate(
                    dict(
                        text=text,
                        reference=str(args.reference),
                        reference_text=args.reference_text,
                        output=str(folder / (label + ".wav")),
                        steps=4,
                        speed=1.0,
                        min_chars=10,
                    )
                )
            wav, sr = sf.read(folder / (label + ".wav"), dtype="float32")
            audio = dict(
                finite=bool(np.isfinite(wav).all()),
                rms=float(np.sqrt(np.mean(wav * wav))),
                max_abs=float(np.max(np.abs(wav))),
                sample_rate=sr,
            )
            if not audio["finite"] or audio["rms"] == 0 or sr != 24000:
                raise RuntimeError("Invalid generated audio")
            report["stages"].append(
                dict(
                    stage=label,
                    result=result,
                    audio=audio,
                    **memory(torch, args.device),
                )
            )
            print(label, result, file=sys.stderr, flush=True)
        if args.backend == "k2" and not report["k2_call_counts"]:
            raise RuntimeError("k2 imported but kernels were never invoked")
        if args.device == "mps":
            torch.mps.empty_cache()
            time.sleep(1)
            report["stages"].append(
                dict(stage="cache_released_after_1s", **memory(torch, args.device))
            )
        (folder / "results.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--output", type=Path, default=ROOT / "dist/k2-comparison")
    parser.add_argument("--devices", default="cpu,mps")
    parser.add_argument("--precisions", default="fp32,fp16")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--device", help=argparse.SUPPRESS)
    parser.add_argument("--precision", help=argparse.SUPPRESS)
    parser.add_argument("--backend", help=argparse.SUPPRESS)
    parser.add_argument("--repeat", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.probe:
        probe(args)
        return
    if args.backend:
        child(args)
        return
    report = dict(
        platform=platform.platform(),
        python=sys.version,
        reference=str(args.reference.resolve()),
        reference_text=args.reference_text,
        short_text=SHORT,
        long_text=LONG,
        threads=args.threads,
        steps=4,
        probes=[],
        runs=[],
    )
    base = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--reference",
        str(args.reference.resolve()),
        "--reference-text",
        args.reference_text,
        "--model-dir",
        str(args.model_dir.resolve()),
        "--output",
        str(args.output.resolve()),
        "--threads",
        str(args.threads),
    ]
    for device in args.devices.split(","):
        process = subprocess.run(
            base + ["--probe", "--device", device],
            capture_output=True,
            text=True,
            timeout=60,
        )
        (args.output / f"probe-{device}.log").write_text(
            process.stdout + process.stderr
        )
        if process.returncode:
            raise RuntimeError(f"k2 probe failed: {device}; see probe log")
        supported = json.loads(process.stdout.splitlines()[-1])
        report["probes"].append(supported)
        for precision in args.precisions.split(","):
            for backend in ("fallback", "k2"):
                if backend == "k2" and not supported["supported"]:
                    report["runs"].append(
                        dict(
                            device=device,
                            precision=precision,
                            backend=backend,
                            skipped="Native k2 Swoosh does not support this device; see probe",
                        )
                    )
                    continue
                for repeat in range(1, args.repeats + 1):
                    folder = args.output / f"{device}-{precision}-{backend}-{repeat}"
                    folder.mkdir(parents=True, exist_ok=True)
                    with (folder / "run.log").open("w") as log:
                        process = subprocess.run(
                            base
                            + [
                                "--backend",
                                backend,
                                "--device",
                                device,
                                "--precision",
                                precision,
                                "--repeat",
                                str(repeat),
                            ],
                            stdout=subprocess.PIPE,
                            stderr=log,
                            text=True,
                            timeout=600,
                        )
                    if process.returncode:
                        run = dict(
                            device=device,
                            precision=precision,
                            backend=backend,
                            repeat=repeat,
                            error="worker failed; see run.log",
                            exit_code=process.returncode,
                        )
                    else:
                        run = json.loads(process.stdout)
                        run["repeat"] = repeat
                    report["runs"].append(run)
                    (args.output / "results.json").write_text(
                        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
                    )
                    print(
                        device,
                        precision,
                        backend,
                        repeat,
                        "FAILED" if "error" in run else run["stages"][-1],
                        flush=True,
                    )
    (args.output / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    if any("error" in run for run in report["runs"]):
        raise SystemExit("Some runs failed; inspect results and logs")


if __name__ == "__main__":
    main()
