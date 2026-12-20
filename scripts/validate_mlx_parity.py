"""Compare the MLX port against saved deterministic PyTorch CPU tensors."""

import argparse
import json
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
from mlx_zipvoice.weights import load
from mlx_zipvoice.frontend import resample, extract_features
from mlx_zipvoice.tokenizer import EmiliaTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--fixture", type=Path, default=Path("dist/mlx-parity"))
    parser.add_argument(
        "--mode", choices=("fp32", "fp16", "int8", "int4"), default="fp32"
    )
    parser.add_argument("--eval-boundary", choices=("step", "layer"), default="step")
    args = parser.parse_args()
    fixture = np.load(args.fixture / "torch-golden.npz")
    meta = json.loads((args.fixture / "inputs.json").read_text())
    model, vocoder = load(args.model_dir, args.mode)
    for _, module in model.named_modules():
        if module.__class__.__name__ == "Zipformer2Encoder":
            module.materialize_layers = args.eval_boundary == "layer"
    tok = EmiliaTokenizer(str(args.model_dir / "zipvoice-distill/tokens.txt"))
    results = {}

    def check(name, actual, expected=None, tolerance=None):
        a = np.array(actual, dtype=np.float64)
        b = (
            fixture[name].astype(np.float64)
            if expected is None
            else np.asarray(expected, dtype=np.float64)
        )
        if a.shape != b.shape:
            raise AssertionError((name, a.shape, b.shape))
        finite = bool(np.isfinite(a).all())
        if not finite:
            raise AssertionError(name + " contains non-finite output")
        rel = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))
        cosine = float(
            np.sum(a * b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
        )
        results[name] = dict(
            shape=list(a.shape),
            relative_rmse=rel,
            cosine=cosine,
            max_abs_error=float(np.max(np.abs(a - b))),
            finite=finite,
        )
        print(name, results[name], flush=True)
        if tolerance is not None and rel > tolerance:
            raise AssertionError(f"{name}: relative RMSE {rel} > {tolerance}")

    for case in meta["tokenizer_cases"]:
        actual = tok.texts_to_token_ids([case["text"]])
        if actual != case["tokens"]:
            raise AssertionError((case["text"], actual, case["tokens"]))
    results["tokenizer_cases_passed"] = len(meta["tokenizer_cases"])
    wave = resample(fixture["raw_audio"], meta["sample_rate"])
    check("resampled_audio", wave, tolerance=1e-5)
    rms = np.sqrt(np.mean(wave**2))
    if rms < 0.1:
        wave = wave * 0.1 / rms
    features = extract_features(wave)[None] * 0.1
    check("prompt_features", features, tolerance=0.001)
    dtype = mx.float32 if args.mode == "fp32" else mx.float16
    array = lambda key: (
        mx.array(fixture[key]).astype(dtype)
        if fixture[key].dtype.kind == "f"
        else mx.array(fixture[key])
    )
    feat = array("prompt_features")
    lens = mx.array([feat.shape[1]], dtype=mx.int32)
    tokens, prompt = meta["tokens"], meta["prompt_tokens"]
    embed, _ = model.forward_text_embed([prompt[0] + tokens[0]])
    tolerance = (
        0.001 if args.mode == "fp32" else (0.05 if args.mode == "fp16" else None)
    )
    check("text_embed", embed, tolerance=tolerance)
    text, mask = model.forward_text_inference_ratio_duration(tokens, prompt, lens, 1.0)
    check("text_condition", text, tolerance=tolerance)
    if not np.array_equal(np.array(mask), fixture["padding_mask"]):
        raise AssertionError("padding mask mismatch")
    noise, speech = array("initial_noise"), array("speech_condition")
    velocity = model.solver.model(
        t=mx.array(0.0),
        x=noise,
        text_condition=text,
        speech_condition=speech,
        padding_mask=mask,
        guidance_scale=3.0,
    )
    check("velocity", velocity, tolerance=tolerance)
    sampled = model.solver.sample(
        x=noise,
        text_condition=text,
        speech_condition=speech,
        padding_mask=mask,
        num_step=4,
        guidance_scale=3.0,
        t_shift=0.5,
    )
    check("sampled_features", sampled, tolerance=tolerance)
    # Isolate the vocoder with exactly the same Torch-sampled mel.
    mel = array("sampled_features")[:, feat.shape[1] :] / 0.1
    backbone = vocoder.backbone(mel)
    check("vocos_backbone", backbone, tolerance=tolerance)
    wav = vocoder.head(backbone)
    check("vocos_waveform", wav, tolerance=0.01 if args.mode == "fp32" else None)
    for size in [91, 96]:
        prefix = f"case{size}_"
        velocity = model.solver.model(
            t=mx.array(0.37),
            x=array(prefix + "x"),
            text_condition=array(prefix + "text"),
            speech_condition=array(prefix + "speech"),
            padding_mask=array(prefix + "mask"),
            guidance_scale=3.0,
        )
        check(prefix + "velocity", velocity, tolerance=tolerance)
    if "torch" in sys.modules or "torchaudio" in sys.modules:
        raise AssertionError("Torch imported into MLX process")
    report = dict(
        mode=args.mode,
        eval_boundary=args.eval_boundary,
        mlx=mx.__version__,
        torch_imported=False,
        results=results,
    )
    (args.fixture / (args.mode + "-" + args.eval_boundary + "-parity.json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
