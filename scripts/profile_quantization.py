"""Profile the experimental MPS quantizers, keeping production inference untouched.

Reports synchronized stage timing, actual linear input shapes, sampled tensor /
driver memory, cache release, and matched-shape packed-kernel microbenchmarks.
"""
import argparse
import collections
import contextlib
import ctypes
import gc
import json
import math
import os
from pathlib import Path
import resource
import sys
import threading
import time
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_memory import LONG, SHORT, SOURCE_REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("int8", "int4"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--output", type=Path, default=ROOT / "dist/quantization-profile")
    parser.add_argument("--allocator-only", action="store_true")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("speed must be positive and finite")
    if args.allocator_only:
        os.environ["PYTORCH_DEBUG_MPS_ALLOCATOR"] = "19"
    import torch
    import numpy as np
    if not torch.backends.mps.is_available():
        parser.error("Apple MPS is required")
    bits = int(args.mode[3:])
    out = args.output / args.mode
    out.mkdir(parents=True, exist_ok=True)

    names = "user_time system_time pkg_idle_wkups interrupt_wkups pageins wired_size resident_size phys_footprint proc_start_abstime proc_exit_abstime child_user_time child_system_time child_pkg_idle_wkups child_interrupt_wkups child_pageins child_elapsed_abstime diskio_bytesread diskio_byteswritten cpu_time_qos_default cpu_time_qos_maintenance cpu_time_qos_background cpu_time_qos_utility cpu_time_qos_legacy cpu_time_qos_user_initiated cpu_time_qos_user_interactive billed_system_time serviced_system_time logical_writes lifetime_max_phys_footprint instructions cycles billed_energy serviced_energy interval_max_phys_footprint runnable_time".split()

    class Usage(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in names]

    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    libproc.proc_pid_rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    libproc.proc_pid_rusage.restype = ctypes.c_int

    def snapshot(sync=False):
        if sync:
            torch.mps.synchronize()
        usage = Usage()
        if libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage)):
            raise OSError(ctypes.get_errno(), "proc_pid_rusage")
        return dict(rss_bytes=usage.resident_size,
                    footprint_bytes=usage.phys_footprint,
                    peak_footprint_bytes=usage.lifetime_max_phys_footprint,
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    mps_tensor_bytes=torch.mps.current_allocated_memory(),
                    mps_driver_bytes=torch.mps.driver_allocated_memory())

    quant_stats = dict(linear_layers=0, fused_layers=0, quantized_weight_elements=0)
    source = (ROOT / "scripts/torch_worker.py").read_text()
    for expression, replacement in [
        ("self.model.eval().to(self.device)", "quantize_module(self.model,bits,self.device,quant_stats)"),
        ("self.vocoder.eval().to(self.device)", "quantize_module(self.vocoder,bits,self.device,quant_stats)"),
    ]:
        if source.count(expression) != 1:
            raise RuntimeError("Worker loader changed; update the profile adapter")
        source = source.replace(expression, replacement)
    module = types.ModuleType("quantization_profile_worker")
    exec(compile((ROOT / "scripts/quantized_linear.py").read_text(), str(ROOT / "scripts/quantized_linear.py"), "exec"), module.__dict__)
    module.__dict__.update(bits=bits, quant_stats=quant_stats)
    exec(compile(source, str(ROOT / "scripts/torch_worker.py"), "exec"), module.__dict__)
    with contextlib.redirect_stdout(sys.stderr):
        worker = module.Worker(argparse.Namespace(
            source_dir=str(args.model_dir / ("ZipVoice-" + SOURCE_REVISION)),
            model_dir=str(args.model_dir), device="mps", threads=4))
    worker.vocoder.head.out.register_forward_hook(lambda m, inputs, value: value.float())
    worker.vocoder.head.istft.float()
    torch.mps.synchronize()
    torch.mps.empty_cache()
    report = dict(mode=args.mode, torch=torch.__version__, steps=4, threads=4, speed=args.speed,
                  quantization=quant_stats, model_ready=snapshot(), stages=[])

    def request(text, label):
        print("PROFILE_REQUEST", label, file=sys.stderr, flush=True)
        with torch.autocast("mps", dtype=torch.float16), contextlib.redirect_stdout(sys.stderr):
            return worker.generate(dict(text=text, reference=str(args.reference),
                                        reference_text=args.reference_text,
                                        output=str(out / (label + ".wav")),
                                        steps=4, speed=args.speed, min_chars=10))

    if args.allocator_only:
        report["result"] = request(SHORT, "allocator_short")
        report["after_request"] = snapshot(True)
        (out / "allocator-results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        return

    request(SHORT, "warmup_short")
    request(LONG, "warmup_long")
    report["warm_ready"] = snapshot(True)
    phase = "other"
    record = False
    counts = collections.Counter()
    dtype_counts = collections.Counter()
    contiguous_counts = collections.Counter()
    large_outputs = {}
    handles = []

    def linear_hook(name):
        def hook(layer, inputs):
            if record:
                x = inputs[0]
                m = math.prod(x.shape[:-1])
                counts[(phase, m, layer.out_features, layer.in_features)] += 1
                dtype_counts[(phase, str(x.dtype))] += 1
                contiguous_counts[(phase, x.is_contiguous())] += 1
        return hook

    def large_hook(name):
        def hook(layer, inputs, output):
            if not record:
                return
            tensors = [output] if isinstance(output, torch.Tensor) else [x for x in output if isinstance(x, torch.Tensor)] if isinstance(output, (list, tuple)) else []
            for tensor in tensors:
                if tensor.device.type == "mps":
                    size = tensor.numel() * tensor.element_size()
                    if size > large_outputs.get(name, {}).get("bytes", 0):
                        large_outputs[name] = dict(bytes=size, shape=list(tensor.shape), dtype=str(tensor.dtype))
        return hook

    for prefix, net in [("zipvoice", worker.model), ("vocos", worker.vocoder)]:
        for name, layer in net.named_modules():
            if isinstance(layer, module.PackedLinear):
                handles.append(layer.register_forward_pre_hook(linear_hook(prefix + "." + name)))
            if type(layer).__name__ in ("RelPositionMultiheadAttentionWeights", "FeedforwardModule", "ConvolutionModule", "VocosBackbone", "ConvNeXtBlock", "ISTFTHead"):
                handles.append(layer.register_forward_hook(large_hook(prefix + "." + name)))

    def timed(fn, label):
        def wrapped(*fn_args, **fn_kwargs):
            nonlocal phase
            previous = phase
            phase = label
            torch.mps.synchronize()
            before = snapshot()
            start = time.perf_counter()
            result = fn(*fn_args, **fn_kwargs)
            torch.mps.synchronize()
            elapsed = time.perf_counter() - start
            if record:
                report["stages"].append(dict(stage=label, elapsed_seconds=elapsed,
                                             before=before, after=snapshot()))
            phase = previous
            return result
        return wrapped

    worker.model.sample = timed(worker.model.sample, "zipvoice")
    worker.vocoder.decode = timed(worker.vocoder.decode, "vocos")
    worker.feature_extractor.extract = timed(worker.feature_extractor.extract, "features")
    record = True
    report["timed_result"] = request(LONG, "timed_long")
    record = False
    report["after_timed_request"] = snapshot(True)
    for handle in handles:
        handle.remove()
    report["linear_shapes"] = [dict(phase=p, m=m, n=n, k=k, calls=count)
                               for (p, m, n, k), count in counts.most_common()]
    report["linear_input_dtypes"] = [dict(phase=p, dtype=d, calls=c) for (p, d), c in dtype_counts.items()]
    report["linear_input_contiguity"] = [dict(phase=p, contiguous=contiguous, calls=c) for (p, contiguous), c in contiguous_counts.items()]
    report["large_outputs"] = sorted([dict(module=name, **data) for name, data in large_outputs.items()], key=lambda item: -item["bytes"])[:12]

    # Separate memory sampling from stage timing. No per-kernel synchronization.
    stop = threading.Event()
    sample_peaks = {}
    samples = 0
    sample_error = []

    def sample_loop():
        nonlocal samples
        try:
            while not stop.is_set():
                snap = snapshot()
                for key, value in snap.items():
                    sample_peaks[key] = max(sample_peaks.get(key, 0), value)
                samples += 1
                stop.wait(0.005)
        except Exception as ex:
            sample_error.append(str(ex))

    sampler = threading.Thread(target=sample_loop, daemon=True)
    sampler.start()
    try:
        report["sampled_result"] = request(LONG, "sampled_long")
    finally:
        stop.set()
        sampler.join()
    report["memory_sampling"] = dict(interval_ms=5, samples=samples, peaks=sample_peaks, errors=sample_error)
    report["after_sampled_request"] = snapshot(True)
    gc.collect()
    torch.mps.empty_cache()
    report["after_empty_cache"] = snapshot(True)
    time.sleep(1)
    report["one_second_after_empty_cache"] = snapshot(True)

    # Match actual model shapes and compare only prepared native MM calls.
    total_shapes = collections.Counter()
    for (_, m, n, k), count in counts.items():
        total_shapes[(m, n, k)] += count
    dominant = sorted(total_shapes, key=lambda shape: math.prod(shape) * total_shapes[shape], reverse=True)[:5]
    if dominant:
        m, n, k = dominant[0]
        dominant.append((1, n, k))  # GEMV control for the INT4 kernel's design target.
    report["microbenchmarks"] = []
    torch.manual_seed(123)
    for m, n, k in dominant:
        weight = torch.randn(n, k) / math.sqrt(k)
        x = torch.randn(m, k, device="mps", dtype=torch.float16)
        int8 = module.PackedLinear(weight, None, 8)
        int4 = module.PackedLinear(weight, None, 4)
        input8 = torch.nn.functional.pad(x, (0, int8.padded_k - k)).contiguous()
        input4 = torch.nn.functional.pad(x, (0, int4.padded_k - k)).contiguous()
        fp16_weight = weight.to("mps", dtype=torch.float16)
        funcs = {
            "int8": lambda: torch._weight_int8pack_mm(input8, int8.packed_weight, int8.scales),
            "int4": lambda: torch._weight_int4pack_mm(input4, int4.packed_weight, 32, int4.scales_and_zeros),
            "fp16": lambda: torch.nn.functional.linear(x, fp16_weight),
        }
        row = dict(m=m, n=n, k=k, production_calls=total_shapes[(m, n, k)], timings={})
        with torch.inference_mode():
            for mode, fn in funcs.items():
                for _ in range(3):
                    value = fn()
                trials = []
                gpu_trials = []
                iterations = 10
                for _ in range(3):
                    torch.mps.synchronize()
                    start_event = torch.mps.Event(enable_timing=True)
                    end_event = torch.mps.Event(enable_timing=True)
                    start = time.perf_counter()
                    start_event.record()
                    for _ in range(iterations):
                        value = fn()
                    end_event.record()
                    torch.mps.synchronize()
                    trials.append((time.perf_counter() - start) * 1000 / iterations)
                    gpu_trials.append(start_event.elapsed_time(end_event) / iterations)
                row["timings"][mode] = dict(wall_ms=float(np.median(trials)), event_ms=float(np.median(gpu_trials)))
        report["microbenchmarks"].append(row)
        del int8, int4, x, input8, input4, fp16_weight, value, funcs
        torch.mps.synchronize()
        torch.mps.empty_cache()
        print("PROFILE_MICRO", row, file=sys.stderr, flush=True)
    (out / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
