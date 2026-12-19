#!/usr/bin/env python3
"""単語ベクトルモデルを eval/ の固定問題で採点する。

    python scripts/eval_model.py --model data/wiki_1m_retry
    python scripts/eval_model.py --model data/wiki_1m_stop --json /tmp/stop.json

採点内容:

- アナロジー（``eval/analogies.json``）: ``a + b - c`` の最近傍が expected に入るか。
  top-1 / top-5 の的中率と MRR を出す。
- 近傍（``eval/neighbors.json``）: 各語の top-10 に expected がいくつ入るか（recall@10）。

モデルの読み込みは Bot と同じ ``words.json`` + ``matrix.npy``（無ければ ``mat.npy``）。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO_ROOT / "data" / "wiki_1m_retry"
DEFAULT_EVAL = REPO_ROOT / "eval"
TOP_K = 5
NEIGHBOR_K = 10


def load_model(model_dir: Path) -> tuple[np.ndarray, dict[str, int], list[str]]:
    """(正規化済み行列, 語→行, 行→語) を返す。"""
    with (model_dir / "words.json").open(encoding="utf-8") as f:
        words = json.load(f)

    mat_path = model_dir / "matrix.npy"
    if not mat_path.is_file():
        mat_path = model_dir / "mat.npy"
    mat = np.load(mat_path).astype(np.float32, copy=False)

    if mat.shape[0] != len(words):
        raise SystemExit(
            f"行列の行数 {mat.shape[0]} と words.json の語数 {len(words)} が一致しません"
        )

    # 念のため正規化し直す（保存時に L2 正規化済みでも誤差は 1e-7 程度）。
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = np.ascontiguousarray(mat / norms, dtype=np.float32)

    index = {word: i for i, word in enumerate(words)}
    return mat, index, words


def _top_k(scores: np.ndarray, k: int, exclude: Iterable[int] = ()) -> list[int]:
    excluded = list(exclude)
    if excluded:
        scores = scores.copy()
        scores[excluded] = -np.inf
    k = min(k, scores.shape[0])
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])].tolist()


def evaluate(model_dir: Path, eval_dir: Path) -> dict:
    mat, index, words = load_model(model_dir)

    with (eval_dir / "analogies.json").open(encoding="utf-8") as f:
        analogies = json.load(f)["items"]
    with (eval_dir / "neighbors.json").open(encoding="utf-8") as f:
        neighbors = json.load(f)["items"]

    total = len(analogies)
    hits1 = hits5 = 0
    mrr = 0.0
    by_category: dict[str, list[int]] = {}
    failures: list[dict] = []

    for item in analogies:
        a, b, c = item["a"], item["b"], item["c"]
        category = item["category"]
        stats = by_category.setdefault(category, [0, 0, 0])  # n, top1, top5
        stats[0] += 1

        if not all(w in index for w in (a, b, c)):
            failures.append({**item, "predicted": [], "reason": "語彙になし"})
            continue

        query = mat[index[a]] + mat[index[b]] - mat[index[c]]
        norm = float(np.linalg.norm(query))
        if norm == 0:
            failures.append({**item, "predicted": [], "reason": "ゼロベクトル"})
            continue
        query = query / norm

        scores = mat @ query
        # 入力に使った a / b / c は必ず上位に来るので、評価から除く。
        top = _top_k(scores, TOP_K, exclude=(index[a], index[b], index[c]))
        predicted = [words[i] for i in top]
        expected = set(item["expected"])

        rank = next((r for r, w in enumerate(predicted, 1) if w in expected), None)
        if rank is not None:
            hits5 += 1
            stats[2] += 1
            mrr += 1.0 / rank
            if rank == 1:
                hits1 += 1
                stats[1] += 1
        else:
            failures.append({**item, "predicted": predicted})

    neighbor_total = sum(len(item["expected"]) for item in neighbors)
    neighbor_hit = 0
    neighbor_details: list[dict] = []
    for item in neighbors:
        word = item["word"]
        expected = set(item["expected"])
        if word not in index:
            neighbor_details.append({**item, "predicted": [], "recall": 0.0})
            continue
        scores = mat @ mat[index[word]]
        predicted = [
            words[i] for i in _top_k(scores, NEIGHBOR_K, exclude=(index[word],))
        ]
        found = [w for w in predicted if w in expected]
        neighbor_hit += len(found)
        neighbor_details.append(
            {
                "word": word,
                "expected": item["expected"],
                "predicted": predicted,
                "recall": len(found) / len(expected),
            }
        )

    return {
        "model": str(model_dir),
        "vocab_size": len(words),
        "analogy": {
            "total": total,
            "top1": hits1,
            "top5": hits5,
            "top1_rate": hits1 / total if total else 0.0,
            "top5_rate": hits5 / total if total else 0.0,
            "mrr": mrr / total if total else 0.0,
            "by_category": {
                cat: {
                    "n": n,
                    "top1": t1,
                    "top5": t5,
                }
                for cat, (n, t1, t5) in sorted(by_category.items())
            },
        },
        "neighbors": {
            "words": len(neighbors),
            "pairs": neighbor_total,
            "hit": neighbor_hit,
            "recall_at_10": neighbor_hit / neighbor_total if neighbor_total else 0.0,
            "details": neighbor_details,
        },
        "failures": failures,
    }


def _print_report(result: dict, show_failures: int) -> None:
    analog = result["analogy"]
    print(f"モデル: {result['model']}  (語彙 {result['vocab_size']:,} 語)")
    print()
    print("== アナロジー ==")
    print(f"  問題数     : {analog['total']}")
    print(f"  top-1 的中 : {analog['top1']:3d}  ({analog['top1_rate']:.1%})")
    print(f"  top-5 的中 : {analog['top5']:3d}  ({analog['top5_rate']:.1%})")
    print(f"  MRR        : {analog['mrr']:.4f}")
    print()
    print("  カテゴリ別 (top1 / top5 / 問題数):")
    for cat, s in analog["by_category"].items():
        print(f"    {cat:<6} {s['top1']:2d} / {s['top5']:2d} / {s['n']:2d}")

    neigh = result["neighbors"]
    print()
    print("== 近傍 (recall@10) ==")
    print(f"  単語数: {neigh['words']}  期待語 {neigh['pairs']} 個中 {neigh['hit']} 個")
    print(f"  recall@10: {neigh['recall_at_10']:.1%}")
    for d in neigh["details"]:
        print(f"    {d['word']:<6} {d['recall']:.0%}  {' '.join(d['predicted'][:6])}")

    if show_failures and result["failures"]:
        print()
        print(f"== 外した問題 (先頭 {show_failures} 件) ==")
        for f in result["failures"][:show_failures]:
            exp = "/".join(f["expected"]) if "expected" in f else "?"
            pred = " ".join(f["predicted"]) or f.get("reason", "")
            print(f"    {f['a']}+{f['b']}-{f['c']} → {exp}  :  {pred}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL, dest="eval_dir")
    parser.add_argument("--json", type=Path, help="結果を JSON でも書き出す")
    parser.add_argument(
        "--show-failures", type=int, default=15, help="外した問題を何件表示するか"
    )
    args = parser.parse_args(argv)

    if not (args.model / "words.json").is_file():
        raise SystemExit(f"モデルがありません: {args.model}")

    result = evaluate(args.model, args.eval_dir)
    _print_report(result, args.show_failures)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nJSON: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
