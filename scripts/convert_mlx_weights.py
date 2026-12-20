"""Convert extracted original weights into directly loadable MLX checkpoints."""

import argparse
import json
from pathlib import Path
from mlx_zipvoice.weights import convert

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fp32", "fp16", "int8", "int4"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    print(json.dumps(convert(args.model_dir, args.mode)))
