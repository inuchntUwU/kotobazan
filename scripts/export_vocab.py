#!/usr/bin/env python3
"""学習済みモデルから、辞書（words.json + matrix.npy）だけを作り直す。

再学習せずに語彙を差し替えたいときに使う。

    python scripts/export_vocab.py --src data/wiki_1m_tuned --dst data/wiki_kanji2 \
        --kanji2 --limit 20000

``--src`` には ``wiki_ja.kv``（学習済みベクトル）と ``nouns.json``（普通名詞の一覧）
が必要。``--kanji2`` を付けると漢字 2 文字の熟語だけを、頻度順に ``--limit`` 語残す。

出力は Bot が読む ``words.json`` + ``matrix.npy``（と仕様名の ``mat.npy``）と、
条件を記録した ``meta.json``。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

KANJI2_RE = re.compile(r"^[\u4e00-\u9fff々]{2}$")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=Path("data/wiki_1m_tuned"))
    parser.add_argument("--dst", type=Path, default=Path("data/wiki_kanji2"))
    parser.add_argument("--limit", type=int, default=20_000)
    parser.add_argument(
        "--kanji2", action="store_true", help="漢字 2 文字の熟語だけ残す"
    )
    args = parser.parse_args(argv)

    from gensim.models import KeyedVectors

    src = args.src
    kv = KeyedVectors.load(str(src / "wiki_ja.kv"), mmap="r")
    with (src / "nouns.json").open(encoding="utf-8") as f:
        nouns = set(json.load(f))

    words = []
    for word in kv.index_to_key:
        if word not in nouns:
            continue
        if args.kanji2 and not KANJI2_RE.match(word):
            continue
        words.append(word)
        if len(words) >= args.limit:
            break

    if not words:
        raise SystemExit("条件に合う語がありません")

    mat = np.asarray(kv.vectors[[kv.key_to_index[w] for w in words]], dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    if not np.isfinite(mat).all() or (norms == 0).any():
        raise SystemExit("単語ベクトルに NaN/inf またはゼロベクトルがあります")
    mat = np.ascontiguousarray(mat / norms, dtype=np.float32)

    args.dst.mkdir(parents=True, exist_ok=True)
    np.save(args.dst / "matrix.npy", mat)
    shutil.copyfile(args.dst / "matrix.npy", args.dst / "mat.npy")
    (args.dst / "words.json").write_text(
        json.dumps(words, ensure_ascii=False, indent=0) + "\n", encoding="utf-8"
    )

    meta = {
        "source_model": str(src),
        "exported_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "filter": "漢字2文字の熟語のみ" if args.kanji2 else "普通名詞すべて",
        "limit": args.limit,
        "vocab_size": len(words),
        "dim": int(mat.shape[1]),
        "normalized": True,
        "dtype": "float32",
        "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
    }
    (args.dst / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"出力: {args.dst} / {len(words):,} 語 / {mat.shape[1]} 次元")
    print(f"  先頭: {' '.join(words[:10])}")
    print(f"  末尾: {' '.join(words[-10:])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
