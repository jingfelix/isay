"""Compare isolated jieba/rjieba and the unchanged MLX inference pipeline.

Install rjieba into a separate --target directory, then pass --rjieba-path.
Each backend/repetition runs in a fresh process. Production dependencies stay
unchanged; the Rust backend is injected only into these benchmark children.
"""

import argparse
import ctypes
import gc
import importlib
import importlib.metadata
import json
import logging
import os
import platform
import statistics
import subprocess
import sys
import time
import types
from pathlib import Path

from benchmark_memory import LONG, SHORT
from benchmark_mlx_memory import Usage

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_TEXT = "这是一段测试语音，用来测试 TTS 模型的生成效果"
CORPUS = [
    REFERENCE_TEXT,
    SHORT,
    LONG,
    "你好，这是同一段文字的音色对比测试。希望你今天一切顺利。",
    "南京市长江大桥。研究生命的起源。乒乓球拍卖完了。",
    "重庆银行行长重新安排了行程。音乐很好听，他很快乐。",
    "这个模型很重要，请重复一遍。重量是三千克。",
    "长大以后，他成为了长江上的船长。",
    "单先生住在单县，曾先生曾经来过这里。",
    "朝阳区今天有朝霞。厦门的事情处理好了。",
    "我想了解一下苹果公司的最新产品。",
    "中华人民共和国成立于一九四九年。",
    "今天是2026年10月14日，温度是26.5摄氏度。",
    "这件商品售价￥123.45，折扣为八五折。",
    "请拨打010-12345678，或者发送邮件。",
    "第一阶段耗时1.5秒，内存占用407MiB。",
    "使用Apple GPU运行MLX FP16，比较PyTorch和ONNX。",
    "Hello world! 你好，世界！Welcome to Singapore.",
    "ZipVoice是一个zero-shot text-to-speech模型。",
    "USB-C接口支持24kHz音频，版本号是v1.2.3。",
    "一个人，两个人，第三个人，不是一个问题。",
    "很好，真好，太好了！不对，不是，不要着急。",
    "我不是不会，而是不想这么做。你也一样吗？",
    "花儿开了，小孩儿来了，一会儿再说。",
    "葡萄、萝卜、东西、朋友、先生、孩子、妈妈。",
    "我们中出了一个叛徒。小明硕士毕业于中国科学院计算所。",
    "上海自来水来自海上，山西悬空寺寺悬空。",
    "他来到了网易杭研大厦。结婚的和尚未结婚的。",
    "智能语音合成、语音识别与自然语言处理。",
    "苯酚和聚四氟乙烯的性质有什么区别？",
    "我爱北京天安门，天安门上太阳升。",
    "今天天气不错，我们去公园散步吧。",
    "嗯，哦，啊，诶，嘿嘿……真的？",
    "这是『测试』文本：包括“引号”、括号（内容）和破折号——。",
    "<zhong4>要，<chong2>复，[laugh]。",
    "𠮷野家、龘、喆、玥、淼、垚，这些名字怎么读？",
    "CPU占用50%，GPU占用80%，内存还剩16GB。",
    "四川成都、浙江杭州、福建厦门、内蒙古呼和浩特。",
    "黑龙江齐齐哈尔，新疆乌鲁木齐，西藏拉萨。",
    "今天上午九点半开会，下午三点十五分结束。",
]


def memory():
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    lib.proc_pid_rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    lib.proc_pid_rusage.restype = ctypes.c_int
    usage = Usage()
    if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage)):
        raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    return {
        name: getattr(usage, name)
        for name in ("phys_footprint", "resident_size", "lifetime_max_phys_footprint")
    }


def child(args):
    sys.path.insert(0, str(args.rjieba_path))
    report = {
        "backend": args.backend,
        "stages": [dict(stage="python_ready", **memory())],
    }
    started = time.perf_counter()
    segmenter = importlib.import_module(args.backend)
    report["import_ms"] = (time.perf_counter() - started) * 1000
    report["version"] = importlib.metadata.version(args.backend)
    report["stages"].append(dict(stage="segmenter_imported", **memory()))
    started = time.perf_counter()
    list(segmenter.cut(REFERENCE_TEXT))
    report["first_cut_ms"] = (time.perf_counter() - started) * 1000
    gc.collect()
    report["stages"].append(dict(stage="dictionary_ready", **memory()))
    if args.backend == "jieba":
        freq = segmenter.dt.FREQ
        unique_values = {id(v): v for v in freq.values()}
        report["dictionary"] = {
            "entries_including_prefixes": len(freq),
            "python_object_bytes": sys.getsizeof(freq)
            + sum(map(sys.getsizeof, freq.keys()))
            + sum(map(sys.getsizeof, unique_values.values())),
        }
        del unique_values
    else:
        # tokenizer.py uses only default_logger and cut. Avoid retaining the
        # original jieba module/dictionary alongside the native replacement.
        shim = types.ModuleType("jieba")
        shim.default_logger = logging.getLogger("rjieba-benchmark")
        shim.cut = segmenter.cut
        sys.modules["jieba"] = shim

    from mlx_zipvoice.tokenizer import EmiliaTokenizer

    tokenizer = EmiliaTokenizer(str(ROOT / "models/zipvoice-distill/tokens.txt"))
    report["cases"] = []
    for text in CORPUS:
        report["cases"].append(
            {
                "text": text,
                "words": list(segmenter.cut(text)),
                "phones": tokenizer.texts_to_tokens([text])[0],
                "ids": tokenizer.texts_to_token_ids([text])[0],
            }
        )
    report["stages"].append(dict(stage="frontend_ready", **memory()))

    def timed(operation, iterations):
        batches = []
        for _ in range(7):
            started = time.perf_counter()
            for _ in range(iterations):
                for text in CORPUS:
                    operation(text)
            batches.append(
                (time.perf_counter() - started) * 1000 / iterations / len(CORPUS)
            )
        return {"median_ms_per_text": statistics.median(batches), "batches": batches}

    report["cut"] = timed(lambda text: list(segmenter.cut(text)), 50)
    report["whole_tokenizer"] = timed(
        lambda text: tokenizer.texts_to_token_ids([text]), 10
    )
    if args.inference:
        import mlx.core as mx
        import numpy as np
        import soundfile as sf
        from mlx_zipvoice.worker import Worker

        mx.set_cache_limit(0)
        worker = Worker(ROOT / "models", "fp16")
        gc.collect()
        mx.synchronize()
        report["stages"].append(dict(stage="model_ready_dictionary_loaded", **memory()))
        runs = []
        for label, text in [
            ("short_1", SHORT),
            ("short_2", SHORT),
            ("long_1", LONG),
            ("long_2", LONG),
            ("long_3", LONG),
        ]:
            mx.random.seed(42)
            output = args.output / f"{args.backend}-{args.repeat}-{label}.wav"
            result = worker.generate(
                {
                    "text": text,
                    "reference": str(args.reference),
                    "reference_text": REFERENCE_TEXT,
                    "output": str(output),
                    "steps": 4,
                    "speed": 1,
                    "min_chars": 10,
                }
            )
            wav, sr = sf.read(output, dtype="float32")
            runs.append(
                dict(
                    label=label,
                    result=result,
                    output=str(output),
                    sample_rate=sr,
                    finite=bool(np.isfinite(wav).all()),
                    **memory(),
                )
            )
        report["inference"] = runs
        mx.clear_cache()
        mx.synchronize()
        gc.collect()
        report["stages"].append(dict(stage="idle_after_inference", **memory()))
    gc.collect()
    report["stages"].append(dict(stage="final_idle", **memory()))
    report["original_jieba_loaded"] = hasattr(sys.modules.get("jieba"), "dt")
    print(json.dumps(report, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rjieba-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/rjieba-benchmark")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--inference", action="store_true")
    parser.add_argument("--backend", choices=("jieba", "rjieba"))
    parser.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.inference and not args.reference:
        parser.error("--inference requires --reference")
    if args.backend:
        child(args)
        return
    results = []
    for repeat in range(args.repeats):
        for backend in ("jieba", "rjieba") if repeat % 2 == 0 else ("rjieba", "jieba"):
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--rjieba-path",
                str(args.rjieba_path),
                "--output",
                str(args.output),
                "--backend",
                backend,
                "--repeat",
                str(repeat),
            ]
            if args.inference:
                command += ["--inference", "--reference", str(args.reference)]
            completed = subprocess.run(
                command, check=True, capture_output=True, text=True
            )
            result = json.loads(completed.stdout)
            results.append(result)
            print(
                backend,
                "cut ms",
                result["cut"]["median_ms_per_text"],
                "frontend ms",
                result["whole_tokenizer"]["median_ms_per_text"],
                "dictionary MiB",
                result["stages"][2]["phys_footprint"] / 1048576,
                flush=True,
            )
    pairs = {r["backend"]: r["cases"] for r in results}
    differences = []
    for a, b in zip(pairs["jieba"], pairs["rjieba"]):
        if any(a[key] != b[key] for key in ("words", "phones", "ids")):
            differences.append({"jieba": a, "rjieba": b})
    final = {"corpus_size": len(CORPUS), "results": results, "differences": differences}
    annotate(final)
    (args.output / "results.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2)
    )
    print("differences", len(differences), "report", args.output / "results.json")


def annotate(report):
    """Record output parity and summarize the paired fresh-process runs."""
    report["environment"] = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "model": "MLX ZipVoice-Distill FP16, fast preset, cache limit zero",
        "reference_text": REFERENCE_TEXT,
        "seed_per_request": 42,
        "steps": 4,
    }
    report["phone_mismatches"] = sum(
        d["jieba"]["phones"] != d["rjieba"]["phones"] for d in report["differences"]
    )
    report["id_mismatches"] = sum(
        d["jieba"]["ids"] != d["rjieba"]["ids"] for d in report["differences"]
    )
    audio = {}
    for row in report["results"]:
        for run in row.get("inference", []):
            # Output names include backend, repetition, and request label.
            key = Path(run["output"]).name.split("-", 1)[1]
            audio.setdefault(key, {})[row["backend"]] = Path(run["output"])
    report["audio_parity"] = [
        {
            "request": key,
            "wav_byte_exact": paths["jieba"].read_bytes()
            == paths["rjieba"].read_bytes(),
        }
        for key, paths in audio.items()
        if len(paths) == 2
    ]
    summary = {}
    for backend in ("jieba", "rjieba"):
        rows = [r for r in report["results"] if r["backend"] == backend]
        summary[backend] = {
            "cold_import_and_first_cut_ms": [
                r["import_ms"] + r["first_cut_ms"] for r in rows
            ],
            "segmenter_footprint_increment_mib": [
                (r["stages"][2]["phys_footprint"] - r["stages"][0]["phys_footprint"])
                / 1048576
                for r in rows
            ],
            "median_cut_ms_per_text": statistics.median(
                r["cut"]["median_ms_per_text"] for r in rows
            ),
            "median_tokenizer_ms_per_text": statistics.median(
                r["whole_tokenizer"]["median_ms_per_text"] for r in rows
            ),
        }
        measured = [r for r in rows if "inference" in r]
        if measured:
            summary[backend].update(
                idle_footprint_mib=[
                    next(
                        s["phys_footprint"]
                        for s in r["stages"]
                        if s["stage"] == "idle_after_inference"
                    )
                    / 1048576
                    for r in measured
                ],
                peak_footprint_mib=[
                    r["stages"][-1]["lifetime_max_phys_footprint"] / 1048576
                    for r in measured
                ],
                warm_long_median_ms=statistics.median(
                    run["result"]["elapsed_millis"]
                    for r in measured
                    for run in r["inference"]
                    if run["label"] in ("long_2", "long_3")
                ),
            )
    report["summary"] = summary


if __name__ == "__main__":
    main()
