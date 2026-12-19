#!/usr/bin/env python3
"""既存の corpus.txt / nouns.json から stoplist の語を除いた複製を作る。

分かち書きをやり直さずに、build_model.py の STOPWORDS を効かせたモデルを
試すためのもの。

    python scripts/apply_stopwords.py --src data/wiki_1m_retry --dst data/wiki_1m_stop

``--dst`` に corpus.txt と nouns.json ができるので、あとは build_model.py に
``--output`` で渡すと学習から再開する（分かち書きは飛ばされる）。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from build_model import MIN_TOKENS, is_stopword

# 空白区切りのトークン 1 個を、前の空白ごと消す。
_DROP_RE = re.compile(r"(?:^| )[\w%]+(?= |$)")
_SPACES_RE = re.compile(r" +")


def _filter_line(line: str) -> str:
    return _SPACES_RE.sub(
        " ",
        _DROP_RE.sub(
            lambda m: "" if is_stopword(m.group().strip()) else m.group(), line
        ),
    ).strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=Path("data/wiki_1m_retry"))
    parser.add_argument("--dst", type=Path, default=Path("data/wiki_1m_stop"))
    args = parser.parse_args(argv)

    src_corpus = args.src / "corpus.txt"
    src_nouns = args.src / "nouns.json"
    for path in (src_corpus, src_nouns):
        if not path.is_file():
            raise SystemExit(f"ありません: {path}")

    args.dst.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    kept = 0
    dropped = 0
    read = 0

    with (
        src_corpus.open(encoding="utf-8") as fin,
        (args.dst / "corpus.txt").open("w", encoding="utf-8", newline="\n") as fout,
    ):
        for line in fin:
            read += 1
            filtered = _filter_line(line)
            if filtered.count(" ") + 1 < MIN_TOKENS:
                dropped += 1
                continue
            fout.write(filtered)
            fout.write("\n")
            kept += 1
            if read % 5_000_000 == 0:
                rate = read / (time.perf_counter() - started)
                print(f"  {read:,} 行 / 残り {rate:.0f} 行/秒", flush=True)

    with src_nouns.open(encoding="utf-8") as f:
        nouns = json.load(f)
    filtered_nouns = [w for w in nouns if not is_stopword(w)]
    (args.dst / "nouns.json").write_text(
        json.dumps(filtered_nouns, ensure_ascii=False, indent=0) + "\n",
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - started
    print(
        f"完了: {read:,} 行 → {kept:,} 行（{dropped:,} 行は語数不足で削除）"
        f" / {elapsed:.1f} 秒"
    )
    print(f"nouns.json: {len(nouns):,} → {len(filtered_nouns):,} 語")
    print(f"出力: {args.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
