#!/usr/bin/env python3
"""お題リストの検証スクリプト。

「そのお題に届く式があるか」を、Bot と同じ順位計算で確かめる。
近傍語から単語1〜2個の式を生成し、rank <= しきい値になるものを探す。

使い方::

    python scripts/validate_topics.py --model data/model --topics config/topics.txt

出力:

- 各お題の最小 rank・その式・一致率
- 届く式が見つからなかったお題（お題リストから外す候補）
- ``--output`` を指定すると JSON レポートを保存
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# プロジェクト直下から実行する想定。src を import パスに足す。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotobazan.expression import Term, build_vector, format_expression
from kotobazan.model import load_model
from kotobazan.scoring import score_from_rank
from kotobazan.topics import load_topics


@dataclass
class Candidate:
    terms: list[Term]


def _candidates(
    neighbors: list[tuple[str, np.ndarray]], pair_count: int, min_terms: int
) -> list[Candidate]:
    """近傍語から式の候補を作る（単語1個 + 単語2個の + / -）。"""
    out: list[Candidate] = []
    if min_terms <= 1:
        for word, _ in neighbors:
            out.append(Candidate([Term("+", word)]))
    pool = neighbors[:pair_count]
    for i, (a, _) in enumerate(pool):
        for j, (b, _) in enumerate(pool):
            if i == j:
                continue
            out.append(Candidate([Term("+", a), Term("-", b)]))
            out.append(Candidate([Term("+", a), Term("+", b)]))
    return out


def evaluate_topic(
    topic: str,
    mat: np.ndarray,
    index: dict[str, int],
    *,
    top_k: int,
    pair_count: int,
    min_terms: int,
    threshold: int,
    chunk_size: int = 128,
) -> dict:
    topic_index = index[topic]
    sims = mat @ mat[topic_index]
    order = np.argsort(-sims)
    neighbors: list[tuple[str, np.ndarray]] = []
    # index は単語→行。行→単語の逆引きを局所で作る。
    inv = {i: w for w, i in index.items()}
    for idx in order:
        if int(idx) == topic_index:
            continue
        neighbors.append((inv[int(idx)], mat[int(idx)]))
        if len(neighbors) >= top_k:
            break

    candidates = _candidates(neighbors, pair_count, min_terms)
    best_rank = 10**9
    best_terms: list[Term] | None = None
    vocab_limit = int(mat.shape[0])

    for start in range(0, len(candidates), chunk_size):
        chunk = candidates[start : start + chunk_size]
        vecs = np.stack(
            [build_vector(c.terms, index, mat) for c in chunk], axis=0
        )
        # まとめて行列積: (chunk, N)
        sims_chunk = vecs @ mat.T
        for row, cand in zip(sims_chunk, chunk, strict=True):
            term_indices = {index[t.word] for t in cand.terms}
            row = row.copy()
            row[list(term_indices)] = -np.inf
            target = float(row[topic_index])
            rank = 1 + int(np.count_nonzero(row > target))
            if rank < best_rank:
                best_rank = rank
                best_terms = cand.terms

    assert best_terms is not None
    return {
        "topic": topic,
        "best_rank": best_rank,
        "best_score": score_from_rank(best_rank, vocab_limit),
        "best_expression": format_expression(best_terms),
        "passes": best_rank <= threshold,
        "neighbors": [w for w, _ in neighbors[:10]],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="お題が届く式を持つか検証する")
    parser.add_argument("--model", type=Path, default=Path("data/model"))
    parser.add_argument("--topics", type=Path, default=Path("config/topics.txt"))
    parser.add_argument("--threshold", type=int, default=3, help="正解とみなす rank")
    parser.add_argument("--top-k", type=int, default=20, help="近傍語を何語使うか")
    parser.add_argument("--pairs", type=int, default=8, help="2語の式に使う近傍語の数")
    parser.add_argument(
        "--min-terms",
        type=int,
        choices=(1, 2),
        default=1,
        help="式の最小項数。2 にすると 2 語以上の式だけで検証する",
    )
    parser.add_argument("--output", type=Path, help="JSON レポートの保存先")
    parser.add_argument(
        "--only-passing",
        action="store_true",
        help="合格したお題だけを 1 行 1 語で標準出力に出す",
    )
    args = parser.parse_args(argv)

    words, mat = load_model(args.model)
    index = {w: i for i, w in enumerate(words)}
    topics = [t for t in load_topics(args.topics) if t in index]
    missing = [t for t in load_topics(args.topics) if t not in index]
    if missing:
        print(f"辞書に無いお題（除外）: {missing}", file=sys.stderr)

    results = []
    for i, topic in enumerate(topics, 1):
        result = evaluate_topic(
            topic,
            mat,
            index,
            top_k=args.top_k,
            pair_count=args.pairs,
            min_terms=args.min_terms,
            threshold=args.threshold,
        )
        results.append(result)
        mark = "OK" if result["passes"] else "NG"
        print(
            f"[{mark}] {i:2d}/{len(topics)} {topic}: "
            f"rank {result['best_rank']:>5} "
            f"({result['best_score']:.1f}%) 式: {result['best_expression']}",
            flush=True,
        )

    passing = [r for r in results if r["passes"]]
    failing = [r for r in results if not r["passes"]]
    print()
    print(
        f"合格 {len(passing)} / {len(results)} 件 "
        f"(rank <= {args.threshold}, vocab {len(words)})"
    )
    if failing:
        print("届く式が無いお題:", [r["topic"] for r in failing])

    if args.output:
        payload = {
            "threshold": args.threshold,
            "vocab_size": len(words),
            "top_k": args.top_k,
            "pairs": args.pairs,
            "min_terms": args.min_terms,
            "results": results,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"レポート: {args.output}")

    if args.only_passing:
        for r in passing:
            print(r["topic"])

    return 0 if not failing else 1


if __name__ == "__main__":
    sys.exit(main())
