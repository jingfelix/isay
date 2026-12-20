"""Embedded JSON-lines worker. Original FP32 ZipVoice-Distill + Vocos, no ONNX."""

import argparse
import contextlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
import traceback


def split_text(text, min_chars):
    """Match the CLI's punctuation/minimum-length sentence chunking."""
    chunks, current = [], ""
    for part in re.findall(r"[^。！？!?；;.\n]+[。！？!?；;.\n]*|[。！？!?；;.\n]+", text):
        current += part
        if len(current.strip()) >= min_chars:
            chunks.append(current.strip())
            current = ""
    if current.strip():
        if chunks:
            chunks[-1] += current.strip()
        else:
            chunks.append(current.strip())
    return chunks


class Worker:
    def __init__(self, args):
        sys.path.insert(0, args.source_dir)
        import torch
        import torchaudio
        import soundfile
        import safetensors.torch
        from vocos import Vocos
        from zipvoice.models.zipvoice_distill import ZipVoiceDistill
        from zipvoice.tokenizer.tokenizer import EmiliaTokenizer
        from zipvoice.utils.feature import VocosFbank

        self.torch, self.torchaudio, self.soundfile = torch, torchaudio, soundfile
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(args.threads)
        torch.manual_seed(42)
        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable; use --provider cpu")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use --provider cpu")
        self.device = torch.device(device)
        root = Path(args.model_dir)
        self.tokenizer = EmiliaTokenizer(token_file=root / "zipvoice-distill/tokens.txt")
        config = json.loads((root / "zipvoice-distill/model.json").read_text())
        self.sample_rate = config["feature"]["sampling_rate"]
        # Build on meta and assign memory-mapped safetensors: avoid initializing
        # another complete FP32 copy before loading the checkpoint.
        with torch.device("meta"):
            self.model = ZipVoiceDistill(
                **config["model"], vocab_size=self.tokenizer.vocab_size,
                pad_id=self.tokenizer.pad_id,
            )
        state = safetensors.torch.load_file(root / "zipvoice-distill/model.safetensors")
        self.model.load_state_dict(state, strict=True, assign=True)
        del state
        # Upstream positional encodings cache a tensor outside registered
        # buffers. A meta construction leaves that cache on meta; rebuild it
        # lazily on the real input device during the first forward pass.
        for module in self.model.modules():
            if isinstance(getattr(module, "pe", None), torch.Tensor) and module.pe.is_meta:
                module.pe = None
        self.model = self.model.eval().to(self.device)
        self.vocoder = Vocos.from_hparams(str(root / "vocos-mel-24khz/config.yaml"))
        state = torch.load(root / "vocos-mel-24khz/pytorch_model.bin", weights_only=True, map_location="cpu", mmap=True)
        self.vocoder.load_state_dict(state, assign=True)
        del state
        self.vocoder = self.vocoder.eval().to(self.device)
        self.feature_extractor = VocosFbank()

    def sync(self):
        if self.device.type == "mps":
            self.torch.mps.synchronize()
        elif self.device.type == "cuda":
            self.torch.cuda.synchronize()

    def generate(self, req):
        torch = self.torch
        started = time.perf_counter()
        data, sr = self.soundfile.read(req["reference"], dtype="float32", always_2d=True)
        if data.shape[1] != 1 or len(data) == 0:
            raise ValueError("reference must be a non-empty mono WAV")
        prompt = torch.from_numpy(data.T.copy())
        if sr != self.sample_rate:
            prompt = self.torchaudio.functional.resample(prompt, sr, self.sample_rate)
        rms = prompt.square().mean().sqrt()
        if not torch.isfinite(rms) or rms <= 0:
            raise ValueError("reference WAV is silent or contains invalid samples")
        if rms < 0.1:
            prompt = prompt * (0.1 / rms)
        with torch.inference_mode():
            features = self.feature_extractor.extract(prompt, sampling_rate=self.sample_rate)
            features = features.unsqueeze(0).to(self.device) * 0.1
            lens = torch.tensor([features.size(1)], device=self.device)
            prompt_tokens = self.tokenizer.texts_to_token_ids([req["reference_text"]])
            if not prompt_tokens[0]:
                raise ValueError("reference transcript contains no supported tokens")
            chunks = split_text(req["text"], req["min_chars"])
            samples = 0
            # Write each sentence immediately instead of keeping all acoustic
            # features and waveforms on the device for an entire document.
            with self.soundfile.SoundFile(req["output"], mode="w", samplerate=self.sample_rate, channels=1, format="WAV", subtype="PCM_16") as output:
                for index, chunk in enumerate(chunks):
                    tokens = self.tokenizer.texts_to_token_ids([chunk])
                    if not tokens[0]:
                        raise ValueError("text contains no supported tokens")
                    prediction, _, _, _ = self.model.sample(
                        tokens=tokens, prompt_tokens=prompt_tokens,
                        prompt_features=features, prompt_features_lens=lens,
                        speed=req["speed"], t_shift=0.5, duration="predict",
                        num_step=req["steps"], guidance_scale=3.0,
                    )
                    mel = prediction.permute(0, 2, 1) / 0.1
                    wav = self.vocoder.decode(mel).reshape(-1).clamp(-1, 1)
                    if rms < 0.1:
                        wav = wav * rms.to(self.device) / 0.1
                    cpu_wav = wav.cpu().numpy()
                    output.write(cpu_wav)
                    samples += len(cpu_wav)
                    del prediction, mel, wav, cpu_wav
                    print(f"Generating… {int((index+1)*100/len(chunks))}%", file=sys.stderr, flush=True)
        self.sync()
        elapsed = time.perf_counter() - started
        duration = samples / self.sample_rate
        if not samples:
            raise ValueError("speech generation returned no audio")
        return dict(provider=self.device.type, sample_rate=self.sample_rate,
                    num_samples=samples, duration_seconds=duration,
                    elapsed_millis=round(elapsed * 1000), rtf=elapsed / duration)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    protocol = sys.stdout

    def emit(value):
        print(json.dumps(value, ensure_ascii=False), file=protocol, flush=True)

    logging.basicConfig(level=logging.DEBUG if os.getenv("ISAY_DEBUG") else logging.WARNING)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            worker = Worker(args)
        emit(dict(ready=True, provider=worker.device.type))
    except Exception as ex:
        traceback.print_exc(file=sys.stderr)
        emit(dict(error=str(ex)))
        return 1
    for line in sys.stdin:
        try:
            req = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                result = worker.generate(req)
            emit(dict(result=result))
        except Exception as ex:
            if os.getenv("ISAY_DEBUG"):
                traceback.print_exc(file=sys.stderr)
            emit(dict(error=str(ex)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
