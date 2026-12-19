#!/usr/bin/env python3
"""引き算（``A - B = ?``）を eval/subtractions.json で採点する。

    python scripts/eval_subtraction.py --model data/wiki_kanji2

採点は Bot と同じ判定式。式のベクトルは ``正規化((A - B) + c)``
（``c = 正規化(A + B)``）で、そのコサインが近い語を答えとする。``A`` と ``B`` は
候補から除く。3 語の組のうち残った 1 語を expected として、
top-1 / top-5 の的中率と MRR を出す。

``--b-dependence`` を付けると、引く語 ``B`` を無関係な語に差し替えたときに
1 位の答えが変わるか（= B が効いているか）も測る。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from eval_model import _top_k, load_model

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO_ROOT / "data" / "wiki_kanji2"
DEFAULT_EVAL = REPO_ROOT / "eval"
TOP_K = 5


def answer_scores(mat: np.ndarray, a: int, b: int) -> np.ndarray:
    """x ごとのコサイン。(A - B) に共通方向 c を足してクラスタへ戻す。"""
    va, vb = mat[a], mat[b]
    common = va + vb
    norm = float(np.linalg.norm(common))
    if norm > 0.0:
        common = common / norm
    vector = (va - vb) + common
    vector = vector / np.linalg.norm(vector)
    return mat @ vector


def evaluate(model_dir: Path, eval_dir: Path, b_dependence: bool = False) -> dict:
    mat, index, words = load_model(model_dir)
    with (eval_dir / "subtractions.json").open(encoding="utf-8") as f:
        items = json.load(f)["items"]

    total = len(items)
    hits1 = hits5 = 0
    mrr = 0.0
    by_category: dict[str, list[int]] = {}
    failures: list[dict] = []
    stable = 0
    rng = np.random.default_rng(0)

    for item in items:
        a, b = item["a"], item["b"]
        category = item["category"]
        stats = by_category.setdefault(category, [0, 0, 0])  # n, top1, top5
        stats[0] += 1

        if a not in index or b not in index:
            failures.append({**item, "predicted": [], "reason": "語彙になし"})
            continue

        scores = answer_scores(mat, index[a], index[b])
        top = _top_k(scores, TOP_K, exclude=(index[a], index[b]))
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

        if b_dependence:
            # B を無関係な語に差し替えても 1 位が同じなら「B が効いていない」。
            changed = 0
            for _ in range(3):
                other = int(rng.integers(len(words)))
                if other in (index[a], index[b]):
                    continue
                scores2 = answer_scores(mat, index[a], other)
                top2 = _top_k(scores2, 1, exclude=(index[a], other))
                if words[top2[0]] != predicted[0]:
                    changed += 1
            if changed >= 2:
                stable += 1

    result = {
        "model": str(model_dir),
        "vocab_size": len(words),
        "subtraction": {
            "total": total,
            "top1": hits1,
            "top5": hits5,
            "top1_rate": hits1 / total if total else 0.0,
            "top5_rate": hits5 / total if total else 0.0,
            "mrr": mrr / total if total else 0.0,
            "by_category": {
                cat: {"n": n, "top1": t1, "top5": t5}
                for cat, (n, t1, t5) in sorted(by_category.items())
            },
        },
        "failures": failures,
    }
    if b_dependence:
        result["subtraction"]["b_changes_top1"] = stable
        result["subtraction"]["b_changes_top1_rate"] = stable / total if total else 0.0
    return result


def _print_report(result: dict, show_failures: int) -> None:
    sub = result["subtraction"]
    print(f"モデル: {result['model']}  (語彙 {result['vocab_size']:,} 語)")
    print()
    print("== 引き算 (A - B) ==")
    print(f"  問題数     : {sub['total']}")
    print(f"  top-1 的中 : {sub['top1']:3d}  ({sub['top1_rate']:.1%})")
    print(f"  top-5 的中 : {sub['top5']:3d}  ({sub['top5_rate']:.1%})")
    print(f"  MRR        : {sub['mrr']:.4f}")
    if "b_changes_top1_rate" in sub:
        print(f"  B を替えると 1 位が変わる: {sub['b_changes_top1_rate']:.1%}")
    print()
    print("  カテゴリ別 (top1 / top5 / 問題数):")
    for cat, s in sub["by_category"].items():
        print(f"    {cat:<6} {s['top1']:2d} / {s['top5']:2d} / {s['n']:2d}")

    if show_failures and result["failures"]:
        print()
        print(f"== 外した問題 (先頭 {show_failures} 件) ==")
        for f in result["failures"][:show_failures]:
            exp = "/".join(f["expected"])
            pred = " ".join(f["predicted"]) or f.get("reason", "")
            print(f"    {f['a']} - {f['b']} → {exp}  :  {pred}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL, dest="eval_dir")
    parser.add_argument("--json", type=Path, help="結果を JSON でも書き出す")
    parser.add_argument(
        "--b-dependence",
        action="store_true",
        help="引く語を差し替えたときに答えが変わるかも測る",
    )
    parser.add_argument(
        "--show-failures", type=int, default=15, help="外した問題を何件表示するか"
    )
    args = parser.parse_args(argv)

    if not (args.model / "words.json").is_file():
        raise SystemExit(f"モデルがありません: {args.model}")

    result = evaluate(args.model, args.eval_dir, b_dependence=args.b_dependence)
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
