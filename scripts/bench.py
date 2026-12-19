#!/usr/bin/env python3
"""モデル読み込み時間・メモリ・1 回の問題生成/判定の計算時間を測る。

Bot の経路と同じ ``asyncio.to_thread`` 越しの計算も測る。

使い方::

    python scripts/bench.py --model data/wiki_kanji2 --iterations 30

出力は README に貼れる形（``--json`` で JSON）。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotobazan.model import load_model
from kotobazan.quiz import QuizGame


def rss_mb() -> float | None:
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    k = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * p)))
    return ordered[k]


def _summary(latencies: list[float]) -> dict:
    if not latencies:
        return {"min": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "min": round(min(latencies), 2),
        "median": round(statistics.median(latencies), 2),
        "p95": round(_percentile(latencies, 0.95), 2),
        "max": round(max(latencies), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ことば算のベンチマーク")
    parser.add_argument("--model", type=Path, default=Path("data/wiki_kanji2"))
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="JSON で出力")
    args = parser.parse_args(argv)

    rss_before = rss_mb()
    started = time.perf_counter()
    words, mat = load_model(args.model)
    load_seconds = time.perf_counter() - started
    rss_after = rss_mb()

    quiz = QuizGame(words, mat, rng=random.Random(args.seed))

    # 問題生成（行列積を数回）と、その問題への判定を 1 回ずつ測る。
    generate_ms = []
    judge_ms = []
    for _ in range(args.iterations):
        t0 = time.perf_counter()
        problem = quiz.new_problem(1)
        generate_ms.append((time.perf_counter() - t0) * 1000)

        t1 = time.perf_counter()
        quiz.evaluate(1, problem.top_word)
        judge_ms.append((time.perf_counter() - t1) * 1000)

    # Discord と同じく defer → asyncio.to_thread 越しの 1 往復
    async def threaded_roundtrip() -> list[float]:
        out = []
        for _ in range(max(5, args.iterations // 3)):
            t0 = time.perf_counter()
            await asyncio.to_thread(quiz.new_problem, 1)
            out.append((time.perf_counter() - t0) * 1000)
        return out

    threaded = asyncio.run(threaded_roundtrip())
    rss_end = rss_mb()

    payload = {
        "model": str(args.model),
        "vocab_size": len(words),
        "dim": int(mat.shape[1]),
        "matrix_mb": round(mat.nbytes / (1024 * 1024), 1),
        "load_seconds": round(load_seconds, 3),
        "rss_before_mb": None if rss_before is None else round(rss_before, 1),
        "rss_after_load_mb": None if rss_after is None else round(rss_after, 1),
        "rss_end_mb": None if rss_end is None else round(rss_end, 1),
        "iterations": args.iterations,
        "generate_ms": _summary(generate_ms),
        "judge_ms": _summary(judge_ms),
        "threaded_ms": {
            "min": round(min(threaded), 2),
            "median": round(statistics.median(threaded), 2),
            "max": round(max(threaded), 2),
        },
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print("== ことば算 benchmark ==")
    print(
        f"モデル: {payload['model']} "
        f"({payload['vocab_size']} 語 / {payload['dim']} 次元)"
    )
    print(f"行列: {payload['matrix_mb']} MB / 読み込み {payload['load_seconds']} 秒")
    if payload["rss_after_load_mb"] is not None:
        print(
            f"RSS: 読み込み前 {payload['rss_before_mb']} MB → "
            f"読み込み後 {payload['rss_after_load_mb']} MB → "
            f"計測後 {payload['rss_end_mb']} MB"
        )
    g = payload["generate_ms"]
    print(
        f"問題生成 {payload['iterations']} 回: "
        f"中央値 {g['median']} ms / p95 {g['p95']} ms / 最大 {g['max']} ms"
    )
    j = payload["judge_ms"]
    print(f"判定 {payload['iterations']} 回: 中央値 {j['median']} ms / 最大 {j['max']} ms")
    t = payload["threaded_ms"]
    print(
        f"to_thread 経由: 中央値 {t['median']} ms / 最小 {t['min']} ms / 最大 {t['max']} ms"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
