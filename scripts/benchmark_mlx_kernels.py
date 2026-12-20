"""Compare prepared MLX and PyTorch MPS kernels on ZipVoice's actual shapes.

Run each framework in its own environment/process. Every timed operation is
evaluated and synchronized, including dispatch overhead; weights are prepared
before timing. This is a kernel feasibility probe, not a speech benchmark.
"""
import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import sys
import time

SHAPES = [(1740, 1152, 512), (1740, 1024, 512), (1740, 1920, 512),
          (1740, 512, 1920), (1740, 1536, 512), (1, 1152, 512)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=("mlx", "torch"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.framework == "mlx":
        import mlx.core as mx
        version = mx.__version__
        mx.random.seed(123)
        sync = mx.synchronize
        clear = mx.clear_cache

        def prepare(m, n, k):
            x = mx.random.normal((m, k)).astype(mx.float16)
            w = (mx.random.normal((n, k)) / math.sqrt(k)).astype(mx.float16)
            q8 = mx.quantize(w, group_size=32, bits=8)
            q4 = mx.quantize(w, group_size=32, bits=4)
            mx.eval(x, w, *q8, *q4)
            return {
                "fp16": lambda: x @ w.T,
                "int8": lambda: mx.quantized_matmul(x, *q8, group_size=32, bits=8),
                "int4": lambda: mx.quantized_matmul(x, *q4, group_size=32, bits=4),
            }

        def execute(fn):
            value = fn()
            mx.eval(value)
            mx.synchronize()
    else:
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from quantized_linear import PackedLinear
        if not torch.backends.mps.is_available():
            parser.error("MPS is required")
        torch.set_num_threads(4)
        torch.manual_seed(123)
        version = torch.__version__
        sync = torch.mps.synchronize
        clear = torch.mps.empty_cache

        def prepare(m, n, k):
            x = torch.randn(m, k, device="mps", dtype=torch.float16)
            w = torch.randn(n, k) / math.sqrt(k)
            q8, q4 = PackedLinear(w, None, 8), PackedLinear(w, None, 4)
            w = w.to("mps", dtype=torch.float16)
            return {
                "fp16": lambda: torch.nn.functional.linear(x, w),
                "int8": lambda: torch._weight_int8pack_mm(x, q8.packed_weight, q8.scales),
                "int4": lambda: torch._weight_int4pack_mm(x, q4.packed_weight, 32, q4.scales_and_zeros),
            }

        def execute(fn):
            value = fn()
            torch.mps.synchronize()

    report = dict(framework=args.framework, version=version,
                  quantization="MLX affine group32; Torch INT8 per-row symmetric / INT4 affine group32",
                  method="FP16 inputs; prepared random weights; synchronize each operation; median of 3x10; excludes packing, padding, bias and speech model",
                  results=[])
    for m, n, k in SHAPES:
        funcs = prepare(m, n, k)
        row = dict(m=m, n=n, k=k, timings_ms={})
        for mode, fn in funcs.items():
            for _ in range(5):
                execute(fn)
            trials = []
            for _ in range(3):
                sync()
                start = time.perf_counter()
                for _ in range(10):
                    execute(fn)
                trials.append((time.perf_counter() - start) * 1000 / 10)
            row["timings_ms"][mode] = statistics.median(trials)
        report["results"].append(row)
        print(json.dumps(row), flush=True)
        del funcs, fn
        gc.collect()
        sync()
        clear()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
