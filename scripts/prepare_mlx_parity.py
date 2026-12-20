"""Save deterministic PyTorch CPU reference tensors for the MLX port."""

import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from benchmark_memory import SHORT, LONG, SOURCE_REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/mlx-parity")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location(
        "worker", ROOT / "scripts/torch_worker.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    worker = mod.Worker(
        argparse.Namespace(
            source_dir=str(ROOT / "models" / ("ZipVoice-" + SOURCE_REVISION)),
            model_dir=str(ROOT / "models"),
            device="cpu",
            threads=4,
        )
    )
    torch = worker.torch
    arrays = {}

    def save(name, x):
        arrays[name] = x.detach().cpu().numpy()

    raw, sr = worker.soundfile.read(args.reference, dtype="float32", always_2d=True)
    arrays["raw_audio"] = raw[:, 0]
    with torch.inference_mode():
        wave = torch.from_numpy(raw.T.copy())
        wave = worker.torchaudio.functional.resample(wave, sr, 24000)
        save("resampled_audio", wave.reshape(-1))
        rms = wave.square().mean().sqrt()
        if rms < 0.1:
            wave = wave * 0.1 / rms
        feat = worker.feature_extractor.extract(wave, sampling_rate=24000)[None] * 0.1
        save("prompt_features", feat)
        lens = torch.tensor([feat.shape[1]])
        tokens = worker.tokenizer.texts_to_token_ids([SHORT])
        prompt = worker.tokenizer.texts_to_token_ids([args.reference_text])
        all_tokens = [prompt[0] + tokens[0]]
        embed, tokens_lens = worker.model.forward_text_embed(all_tokens)
        save("text_embed", embed)
        text, mask = worker.model.forward_text_inference_ratio_duration(
            tokens, prompt, lens, 1.0
        )
        save("text_condition", text)
        save("padding_mask", mask)
        speech = torch.nn.functional.pad(feat, (0, 0, 0, text.shape[1] - feat.shape[1]))
        save("speech_condition", speech)
        torch.manual_seed(123)
        noise = torch.randn_like(speech)
        save("initial_noise", noise)
        velocity = worker.model.solver.model(
            t=torch.tensor(0.0),
            x=noise,
            text_condition=text,
            speech_condition=speech,
            padding_mask=mask,
            guidance_scale=3.0,
        )
        save("velocity", velocity)
        sampled = worker.model.solver.sample(
            x=noise,
            text_condition=text,
            speech_condition=speech,
            padding_mask=mask,
            num_step=4,
            guidance_scale=3.0,
            t_shift=0.5,
        )
        save("sampled_features", sampled)
        mel = sampled[:, feat.shape[1] :] / 0.1
        save("vocos_backbone", worker.vocoder.backbone(mel.transpose(1, 2)))
        wav = worker.vocoder.decode(mel.transpose(1, 2))
        save("vocos_waveform", wav)
        for size in [91, 96]:
            torch.manual_seed(size)
            x = torch.randn(1, size, 100)
            cond = torch.randn_like(x)
            sp = torch.randn_like(x)
            pm = torch.zeros(1, size, dtype=torch.bool)
            pm[:, -3:] = True
            save(f"case{size}_x", x)
            save(f"case{size}_text", cond)
            save(f"case{size}_speech", sp)
            save(f"case{size}_mask", pm)
            v = worker.model.solver.model(
                t=torch.tensor(0.37),
                x=x,
                text_condition=cond,
                speech_condition=sp,
                padding_mask=pm,
                guidance_scale=3.0,
            )
            save(f"case{size}_velocity", v)
    texts = [
        SHORT,
        LONG,
        args.reference_text,
        "Hello, this is a voice test. 123",
        "今天是2026年10月14日。",
    ]
    metadata = dict(
        sample_rate=sr,
        short=SHORT,
        reference_text=args.reference_text,
        tokens=tokens,
        prompt_tokens=prompt,
        tokenizer_cases=[
            dict(text=t, tokens=worker.tokenizer.texts_to_token_ids([t])) for t in texts
        ],
    )
    np.savez(args.output / "torch-golden.npz", **arrays)
    (args.output / "inputs.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(dict(shapes={k: list(v.shape) for k, v in arrays.items()})))


if __name__ == "__main__":
    main()
