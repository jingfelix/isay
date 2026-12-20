"""Offline checkpoint extraction; Torch is used here only for the Vocos .bin."""

import argparse
import json
from pathlib import Path
import torch
from safetensors.numpy import load_file, save_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("models/mlx-zipvoice/raw"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    voice = load_file(str(args.model_dir / "zipvoice-distill/model.safetensors"))
    vocos = torch.load(
        args.model_dir / "vocos-mel-24khz/pytorch_model.bin",
        weights_only=True,
        mmap=True,
        map_location="cpu",
    )
    vocos = {
        k: v.numpy() for k, v in vocos.items() if k.startswith(("backbone.", "head."))
    }
    for state in [voice, vocos]:
        for key, value in list(state.items()):
            if key.endswith(".weight") and value.ndim == 3:
                state[key] = value.transpose(0, 2, 1).copy()
    save_file(voice, str(args.output / "zipvoice.safetensors"))
    save_file(vocos, str(args.output / "vocos.safetensors"))
    (args.output / "conversion.json").write_text(
        json.dumps(
            dict(
                voice_tensors=len(voice),
                vocos_tensors=len(vocos),
                transform="Conv1d O,I,K -> O,K,I; Vocos feature-extractor-only buffers omitted",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
