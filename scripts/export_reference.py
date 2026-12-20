#!/usr/bin/env python3
"""Unpack PyTorch reference tensors so that `isay-bench compare` can read them."""

import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("fixture", type=Path, help="directory with torch-golden.npz and inputs.json")
parser.add_argument("output", type=Path)
args = parser.parse_args()

args.output.mkdir(parents=True, exist_ok=True)
meta = json.loads((args.fixture / "inputs.json").read_text())
arrays = {}
with np.load(args.fixture / "torch-golden.npz") as fixture:
    for name in fixture.files:
        value = fixture[name]
        if value.dtype != np.float32:
            continue
        if value.ndim > 1:
            value = value[0]  # Drop the batch axis.
        arrays[name] = {"shape": value.shape}
        value.astype("<f4").tofile(args.output / f"{name}.f32")
(args.output / "arrays.json").write_text(
    json.dumps(
        {
            "arrays": arrays,
            "sample_rate": meta["sample_rate"],
            "tokens": meta["tokens"][0],
            "prompt_tokens": meta["prompt_tokens"][0],
        }
    )
)
