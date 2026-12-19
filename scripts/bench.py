#!/usr/bin/env python3
"""モデル読み込み時間・メモリ・1 回の /guess の計算時間を測る。

Bot の経路と同じ ``asyncio.to_thread`` 越しの計算も測る。

使い方::

    python scripts/bench.py --model data/model --iterations 30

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

from kotobazan.game import KotobazanGame
from kotobazan.model import load_model
from kotobazan.topics import load_topics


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ことば算のベンチマーク")
    parser.add_argument("--model", type=Path, default=Path("data/model"))
    parser.add_argument("--topics", type=Path, default=Path("config/topics.txt"))
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="JSON で出力")
    args = parser.parse_args(argv)

    rss_before = rss_mb()
    started = time.perf_counter()
    words, mat = load_model(args.model)
    load_seconds = time.perf_counter() - started
    rss_after = rss_mb()

    topics = [t for t in load_topics(args.topics) if t in set(words)]
    game = KotobazanGame(words, mat, topics, threshold=3, rng=random.Random(args.seed))

    rng = random.Random(args.seed + 1)
    expressions = []
    for _ in range(args.iterations):
        n = rng.randint(1, 4)
        picked = [rng.choice(words) for _ in range(n)]
        # お題は式に使えないので、衝突したら別の語に置き換える。
        current = game.topic_for(1)
        if current in picked:
            picked = [w for w in picked if w != current] or [words[0]]
        terms = " ".join(
            f"{'+' if i == 0 else rng.choice('+-')} {w}" if i else w
            for i, w in enumerate(picked)
        )
        # 先頭は符号なしの式にする（パーサの通常入力）
        expressions.append(terms)

    # 直列に evaluate だけ測る（validate は軽いので除外）
    latencies = []
    for text in expressions:
        prepared = game.validate(1, text)
        t0 = time.perf_counter()
        game.evaluate(1, prepared)
        latencies.append((time.perf_counter() - t0) * 1000)

    # Discord と同じく defer → asyncio.to_thread 越しの 1 往復
    async def threaded_roundtrip(texts: list[str]) -> list[float]:
        out = []
        for text in texts[: max(5, len(texts) // 3)]:
            prepared = game.validate(1, text)
            t0 = time.perf_counter()
            await asyncio.to_thread(game.evaluate, 1, prepared)
            out.append((time.perf_counter() - t0) * 1000)
        return out

    threaded = asyncio.run(threaded_roundtrip(expressions))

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
        "calculate_ms": {
            "min": round(min(latencies), 2),
            "median": round(statistics.median(latencies), 2),
            "p95": round(_percentile(latencies, 0.95), 2),
            "max": round(max(latencies), 2),
        },
        "threaded_ms": {
            "min": round(min(threaded), 2),
            "median": round(statistics.median(threaded), 2),
            "max": round(max(threaded), 2),
        },
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print("== ことば算 benchmark ==")
        print(f"モデル: {payload['model']} ({payload['vocab_size']} 語 / {payload['dim']} 次元)")
        print(f"行列: {payload['matrix_mb']} MB / 読み込み {payload['load_seconds']} 秒")
        if payload["rss_after_load_mb"] is not None:
            print(
                f"RSS: 読み込み前 {payload['rss_before_mb']} MB → "
                f"読み込み後 {payload['rss_after_load_mb']} MB → "
                f"計測後 {payload['rss_end_mb']} MB"
            )
        c = payload["calculate_ms"]
        print(
            f"順位計算 {payload['iterations']} 回: "
            f"中央値 {c['median']} ms / p95 {c['p95']} ms / 最小 {c['min']} ms / 最大 {c['max']} ms"
        )
        t = payload["threaded_ms"]
        print(
            f"to_thread 経由: 中央値 {t['median']} ms / 最小 {t['min']} ms / 最大 {t['max']} ms"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
