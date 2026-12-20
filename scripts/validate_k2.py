"""Compare real k2 ZipVoice kernels against saved fixed-noise PyTorch tensors."""

import argparse
import contextlib
import json
from pathlib import Path
import sys
import types

from benchmark_memory import ROOT, SOURCE_REVISION
from benchmark_k2 import DisableK2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("k2", "fallback"), default="k2")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--fixture", type=Path, default=ROOT / "dist/mlx-parity")
    parser.add_argument("--output", type=Path, default=ROOT / "dist/k2-parity")
    args = parser.parse_args()
    if args.backend == "fallback":
        sys.meta_path.insert(0, DisableK2())
    import torch
    import numpy as np

    path = ROOT / "scripts/torch_worker.py"
    source = path.read_text()
    if args.precision == "fp16":
        for net in ("model", "vocoder"):
            old = f"self.{net}.eval().to(self.device)"
            if source.count(old) != 1:
                raise RuntimeError("Worker loading expression changed")
            source = source.replace(
                old, f"self.{net}.eval().to(device=self.device, dtype=torch.float16)"
            )
    module = types.ModuleType("k2_parity_worker")
    exec(compile(source, str(path), "exec"), module.__dict__)
    with contextlib.redirect_stdout(sys.stderr):
        worker = module.Worker(
            argparse.Namespace(
                source_dir=str(ROOT / "models" / ("ZipVoice-" + SOURCE_REVISION)),
                model_dir=str(ROOT / "models"),
                device="cpu",
                threads=4,
            )
        )
    if ("k2" in sys.modules) != (args.backend == "k2"):
        raise AssertionError("Wrong k2 dispatch")
    if args.precision == "fp16":
        worker.vocoder.head.out.register_forward_hook(
            lambda mod, inputs, value: value.float()
        )
        worker.vocoder.head.istft.float()
    fixture = np.load(args.fixture / "torch-golden.npz")
    meta = json.loads((args.fixture / "inputs.json").read_text())
    results, tensors = {}, {}

    def array(name):
        return torch.from_numpy(fixture[name].copy())

    def check(name, actual, tolerance=None):
        actual = actual.detach().cpu().numpy()
        expected = fixture[name]
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            raise AssertionError("Invalid result: " + name)
        a, b = actual.astype(np.float64), expected.astype(np.float64)
        rel = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))
        results[name] = dict(
            shape=list(a.shape),
            dtype=str(actual.dtype),
            finite=True,
            relative_rmse=rel,
            cosine=float(
                np.sum(a * b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
            ),
            max_abs_error=float(np.max(np.abs(a - b))),
        )
        if tolerance is not None and rel > tolerance:
            raise AssertionError(f"{name}: error {rel} > {tolerance}")
        tensors[name] = actual

    tolerance = 0.001 if args.precision == "fp32" else None
    amp = (
        torch.autocast("cpu", dtype=torch.float16)
        if args.precision == "fp16"
        else contextlib.nullcontext()
    )
    with torch.inference_mode(), amp, contextlib.redirect_stdout(sys.stderr):
        feat = array("prompt_features")
        text, mask = worker.model.forward_text_inference_ratio_duration(
            meta["tokens"],
            meta["prompt_tokens"],
            torch.tensor([feat.shape[1]]),
            1.0,
        )
        check("text_condition", text, tolerance)
        if not np.array_equal(mask.numpy(), fixture["padding_mask"]):
            raise AssertionError("Padding mask changed")
        noise, speech = array("initial_noise"), array("speech_condition")
        check(
            "velocity",
            worker.model.solver.model(
                t=torch.tensor(0.0),
                x=noise,
                text_condition=text,
                speech_condition=speech,
                padding_mask=mask,
                guidance_scale=3.0,
            ),
            tolerance,
        )
        sampled = worker.model.solver.sample(
            x=noise,
            text_condition=text,
            speech_condition=speech,
            padding_mask=mask,
            num_step=4,
            guidance_scale=3.0,
            t_shift=0.5,
        )
        check("sampled_features", sampled, tolerance)
        # This waveform includes the decoder's own feature error, rather than
        # isolating Vocos with the golden mel; phase errors amplify waveform RMSE.
        check(
            "vocos_waveform",
            worker.vocoder.decode((sampled[:, feat.shape[1] :] / 0.1).transpose(1, 2)),
            0.01 if args.precision == "fp32" else None,
        )
        for size in (91, 96):
            prefix = f"case{size}_"
            check(
                prefix + "velocity",
                worker.model.solver.model(
                    t=torch.tensor(0.37),
                    x=array(prefix + "x"),
                    text_condition=array(prefix + "text"),
                    speech_condition=array(prefix + "speech"),
                    padding_mask=array(prefix + "mask"),
                    guidance_scale=3.0,
                ),
                tolerance,
            )
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"cpu-{args.precision}-{args.backend}"
    np.savez(args.output / (name + ".npz"), **tensors)
    report = dict(
        backend=args.backend,
        precision=args.precision,
        device="cpu",
        torch=torch.__version__,
        k2_loaded="k2" in sys.modules,
        results=results,
    )
    (args.output / (name + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
