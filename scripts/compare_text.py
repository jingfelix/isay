#!/usr/bin/env python3
"""Compare the Swift text frontend with the original Python one, symbol by symbol.

swift-chinese-g2p reads words outside pypinyin's dictionary by way of their parts. Its
own comparison script supplies the matching reference, taken from the build's checkout.

Of 174,288 texts, 34 in the mixed suites are known to differ: the espeak-ng release isay
uses reads a full stop right before an emoji or bracket slightly differently.

The suites run in parallel processes; each one starts its own isay-bench.
"""

import argparse
import contextlib
import importlib.util
import io
import json
import logging
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

ENGLISH = """Hello world. This is a voice test; does it work? Yes! The quick brown fox
jumps over the lazy dog. Dr. Smith met Mrs. Jones at 221 Baker St. on the 3rd of May, 1999.
It costs $5.50, or £30, about 12.5% more than 1,234,567 units. Apple's GPU runs at 1.4 GHz.
He said "don't", etc. 3/4 of users prefer PyTorch 2.8 (released in 2025), naïve café.""".split()
PUNCTUATION = list("，。！？；：、“”‘’…—,.!?;:'\"()（）《》- \n") + ["...", "···", "⋯", "～", "℃", "%"]
SPECIAL = ["<zhong1>", "<guo2>", "<lü4>", "<xx9>", "<abc", "[laughter]", "[sigh]", "[", "〇", "𠮷", "é", "ß", "Ａ", "１２", "😀", "\t"]


def suites():
    from benchmark_rjieba import CORPUS
    from jieba import get_module_res
    from pypinyin.constants import PHRASES_DICT, PINYIN_DICT

    with get_module_res("dict.txt") as file:
        words = [line.split(" ")[0] for line in file.read().decode().splitlines()]
    phrases, characters = sorted(PHRASES_DICT), [chr(c) for c in sorted(PINYIN_DICT)]
    han = [c for c in characters if "\u4e00" <= c <= "\u9fa5"]
    common = [w for w in words if len(w) > 1 and all("\u4e00" <= c <= "\u9fa5" for c in w)]

    def chunks(items, size, joiner=""):
        return [joiner.join(items[i : i + size]) for i in range(0, len(items), size)]

    def number(rng):
        n = rng.choice([rng.randrange(10), rng.randrange(100), rng.randrange(10000), rng.randrange(10**9), rng.randrange(10**18)])
        return rng.choice(
            [str(n), f"{n}.{rng.randrange(1000)}", f"-{n}", f"{n}%", f"{rng.randrange(1, 50)}/{rng.randrange(1, 50)}",
             f"{rng.randrange(1900, 2100)}年{rng.randrange(1, 13)}月{rng.randrange(1, 32)}日", f"{rng.randrange(1, 13)}月",
             f"{rng.randrange(20)}-{rng.randrange(20, 90)}{rng.choice(['个', '公斤', '分钟', '岁'])}", f"{n}℃", f"0{n}",
             f"{rng.randrange(24)}:{rng.randrange(60):02}", f"1{n:010}"[:11]]
        )

    def mixed(seed, count):
        rng = random.Random(seed)
        result = []
        for _ in range(count):
            parts = []
            for _ in range(rng.randrange(1, 18)):
                kind = rng.random()
                if kind < 0.45:
                    parts.append(rng.choice(common))
                elif kind < 0.60:
                    parts.append("".join(rng.choices(han, k=rng.randrange(1, 5))))
                elif kind < 0.72:
                    parts.append(rng.choice(PUNCTUATION))
                elif kind < 0.82:
                    parts.append(number(rng))
                elif kind < 0.97:
                    parts.append(" ".join(rng.choices(ENGLISH, k=rng.randrange(1, 5))))
                else:
                    parts.append(rng.choice(SPECIAL))
            result.append("".join(parts))
        return result

    english = []
    rng = random.Random(7)
    for n in list(range(0, 3100)) + [rng.randrange(10 ** rng.randrange(4, 34)) for _ in range(1500)]:
        english.append(f"value {n}")
    for n in list(range(0, 130)) + [rng.randrange(10**6) for _ in range(300)]:
        english += [f"the {n}th", f"cost ${n}", f"a ${n}.{rng.randrange(100):02} b", f"x {n}/{rng.randrange(1, 40)} y",
                    f"up {n}.{rng.randrange(100)}%", f"£{n:,} and {n:,}"]
    english += [f"{a} {b}" for a in ["Mr.", "Dr", "st", "etc", "BTW", "Capt."] for b in ENGLISH]
    result = {
        "corpus": CORPUS,
        "characters": characters,
        "phrases-a": phrases[::2],
        "phrases-b": phrases[1::2],
        "words-a": chunks(words[::2], 8, "，"),
        "words-b": chunks(words[1::2], 8, "，"),
        "unsegmented": chunks(random.Random(3).sample(common, 60000), 6),
        "english": english,
    }
    for seed in range(4):
        result[f"mixed-{seed}"] = mixed(seed, 6000)
    return result


def check(job):
    name, texts, bench, models, g2p = job
    logging.disable(logging.CRITICAL)
    from mlx_zipvoice import tokenizer as zipvoice

    spec = importlib.util.spec_from_file_location("g2p", Path(g2p) / "scripts/compare_with_python.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    zipvoice.lazy_pinyin = reference.lazy_pinyin_by_parts
    tokenizer = zipvoice.EmiliaTokenizer(str(Path(models) / "isay/tokens.txt"))
    lines = "".join(json.dumps(text) + "\n" for text in texts)
    process = subprocess.run(
        [bench, "symbols", "--model-dir", models], input=lines, capture_output=True, text=True, check=True
    )
    actual = [json.loads(line) for line in process.stdout.splitlines()]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        expected = [tokenizer.texts_to_tokens([text])[0] for text in texts]
    failures = [(t, e, a) for t, e, a in zip(texts, expected, actual) if e != a]
    if len(actual) != len(texts):
        failures.append(("(output lines)", len(texts), len(actual)))
    return name, len(texts), failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", default=str(ROOT / ".build/xcode/Build/Products/Release/isay-bench"))
    parser.add_argument("--model-dir", default=str(ROOT / "models"))
    parser.add_argument("--g2p", default=str(ROOT / ".build/xcode/SourcePackages/checkouts/swift-chinese-g2p"))
    parser.add_argument("--suite", action="append", help="run only this suite")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--show", type=int, default=5)
    args = parser.parse_args()
    jobs = [
        (name, texts, args.bench, args.model_dir, args.g2p)
        for name, texts in suites().items()
        if not args.suite or name in args.suite
    ]
    failed = False
    with ProcessPoolExecutor(args.jobs) as pool:
        for name, count, failures in pool.map(check, jobs):
            print(f"{name}: {count - len(failures)}/{count} identical", flush=True)
            failed |= bool(failures)
            for text, expected, actual in failures[: args.show]:
                print(f"  {text!r}\n    python {expected}\n    swift  {actual}")
    sys.exit(failed)


if __name__ == "__main__":
    main()
