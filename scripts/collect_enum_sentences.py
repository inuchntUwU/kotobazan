#!/usr/bin/env python3
"""Wikipedia の生テキストから「列挙文」だけを集めて、分かち書きした行を書き出す。

``corpus.txt`` は分かち書きのときに句読点を捨てているため、「りんご、みかん、
バナナ」のような列挙を後から検出できない。そこで生テキストをもう一度 streaming
で読み、次の形を列挙とみなして、``build_model.py`` と同じ規則でトークン列にする。

- 中黒で 3 語以上つながる語（``赤・青・黄``）
- 読点で並べたあとに「など」「等」「といった」「ほか」が付く語（``英語、仏語、独語など``）

学習時は、ここで集めた行を ``corpus.txt`` に追加して使う（列挙文の重みを上げる）。

使い方::

    python scripts/collect_enum_sentences.py --articles 400000 \
        --output data/wiki_enum/enum_lines.txt

生テキストの再取得が入るので、100 万記事では数時間かかる。``--max-lines`` に
達したら、記事を読み切っていなくても止める。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import build_model as bm  # noqa: E402

log = logging.getLogger("collect_enum")

# 列挙の候補。語は 8 文字まで、句読点と空白は語に含めない。
_ITEM = r"[^、。\s]{1,8}"
_PAT_MIDDLE_DOT = re.compile(_ITEM + r"(?:・" + _ITEM + r"){2,}")
_PAT_NADO = re.compile(_ITEM + r"(?:、" + _ITEM + r")+(?:など|等|といった|ほか)")

MAX_SENTENCE_CHARS = 200


def _candidates(text: str):
    for raw_line in text.splitlines():
        for piece in bm._SENTENCE_SPLIT_RE.split(raw_line):
            sentence = piece.strip()
            if not (bm.MIN_LINE_CHARS <= len(sentence) <= MAX_SENTENCE_CHARS):
                continue
            if _PAT_MIDDLE_DOT.search(sentence) or _PAT_NADO.search(sentence):
                yield sentence


def _tokenize_sentence(sentence: str) -> list[str]:
    assert bm._tokenizer is not None and bm._split_mode is not None
    tokens: list[str] = []
    for morpheme in bm._tokenizer.tokenize(sentence, bm._split_mode):
        keep, _ = bm._keep_token(morpheme.part_of_speech())
        if not keep:
            continue
        word = morpheme.normalized_form()
        if not word or bm._WHITESPACE_RE.search(word) or bm.is_stopword(word):
            continue
        tokens.append(word)
    return tokens


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--articles", type=int, default=400_000, help="読む記事数")
    parser.add_argument("--max-chars", type=int, default=10_000, help="1 記事の先頭何文字を使うか")
    parser.add_argument("--max-lines", type=int, default=1_500_000, help="書き出す行数の上限")
    parser.add_argument("--output", type=Path, default=Path("data/wiki_enum/enum_lines.txt"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    bm._init_worker()

    seen: set[str] = set()
    written = 0
    candidates = 0
    started = time.perf_counter()
    articles = 0
    with args.output.open("w", encoding="utf-8") as out:
        for text in bm._iter_articles(args.articles, args.max_chars):
            articles += 1
            for sentence in _candidates(text):
                candidates += 1
                tokens = _tokenize_sentence(sentence)
                if len(tokens) < bm.MIN_TOKENS or len(tokens) > 60:
                    continue
                line = " ".join(tokens)
                if line in seen:
                    continue
                seen.add(line)
                out.write(line + "\n")
                written += 1
                if written >= args.max_lines:
                    break
            if written % 20_000 < 10 and written:
                log.info(
                    "  %d 行 / 記事 %d / 候補 %d / 経過 %s",
                    written, articles, candidates, bm._fmt_duration(time.perf_counter() - started),
                )
            if written >= args.max_lines:
                log.info("上限 %d 行に達したので停止します", args.max_lines)
                break

    elapsed = time.perf_counter() - started
    stats = {
        "articles_read": articles,
        "candidate_sentences": candidates,
        "unique_lines": written,
        "elapsed_seconds": round(elapsed, 1),
        "max_chars_per_article": args.max_chars,
        "patterns": ["middle_dot_3+", "comma_list+など/等/といった/ほか"],
        "tokenizer": "SudachiPy SplitMode.C / normalized_form()（build_model.py と同一）",
    }
    (args.output.parent / "enum_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    log.info("完了: %d 行 / %d 記事 / %s", written, articles, bm._fmt_duration(elapsed))
    log.info("出力: %s", args.output)
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except KeyboardInterrupt:
        log.warning("中断しました")
        code = 130
    except BaseException:
        log.exception("エラーで停止しました")
    finally:
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
    # datasets の streaming は終了時にスレッドが残って固まるので明示的に終える。
    os._exit(code)
