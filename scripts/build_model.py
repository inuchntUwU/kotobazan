#!/usr/bin/env python3
"""chiVe のテキスト形式から、Bot 用の小さいモデルを作る。

やること:

1. 公式配布の ``chive-1.3-mc90.tar.gz``（テキスト形式）を読む
   （ファイル内の行順 = 学習時の語彙順 = 頻度の降順。先頭ほど高頻度）
2. 名詞だけを SudachiPy で判定して残す（助詞・記号・数字・URL 片・非自立名詞などは除く）
3. 先頭から ``--limit`` 語を取る（= 頻度上位 N 語）
4. L2 正規化した float32 行列 ``matrix.npy`` と ``words.json`` を保存する

出力は ``load_model()`` が読む形式そのもの。モデルを差し替えるときは
このスクリプトを別モデル向けに使うか、同じ 2 ファイルを置くだけでよい。

使い方::

    python scripts/build_model.py                     # ダウンロードして data/model へ
    python scripts/build_model.py --input path/to/chive.tar.gz
    python scripts/build_model.py --limit 50000 --output data/model
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re
import sys
import tarfile
import time
import urllib.request
import warnings
from collections.abc import Iterator
from pathlib import Path

import numpy as np

DEFAULT_URL = "https://sudachi.s3-ap-northeast-1.amazonaws.com/chive/chive-1.3-mc90.tar.gz"
DEFAULT_DEST = Path("data/chive-1.3-mc90.tar.gz")

log = logging.getLogger("build_model")

# 明らかに単語でないもの（URL 片・数字だけ・記号だけ）を先に落とす。
_URL_RE = re.compile(r"(://|^www\.|\.(com|jp|net|org|html?)(/|$))", re.IGNORECASE)
_NUMBER_RE = re.compile(r"^[0-9０-９]+([.,．，][0-9０-９]+)*$")
_SYMBOL_RE = re.compile(r"^[\W_]+$", re.UNICODE)
_WS_RE = re.compile(r"\s")
# 英字・数字・記号だけの語（URL 片、英字略語、コード片）は日本語の遊びに使わない。
_ASCII_ONLY_RE = re.compile(r"^[\x00-\x7f]+$")

# 名詞として残す品詞。名詞の下位分類のうち、単語として遊びに使えないものは除く。
_NOUN_EXCLUDE_SUBTYPES = {"非自立", "数詞", "接尾辞"}
_ALLOWED_POS = {"名詞", "接頭辞", "接尾辞"}


def _prefilter(word: str) -> bool:
    if not (1 <= len(word) <= 24):
        return False
    if _WS_RE.search(word):
        return False
    if _URL_RE.search(word):
        return False
    if _NUMBER_RE.match(word):
        return False
    if _ASCII_ONLY_RE.match(word):
        return False
    return not _SYMBOL_RE.match(word)


class NounJudge:
    """SudachiPy で「単語全体が名詞（複合語なら名詞＋接頭辞/接尾辞）か」を判定する。"""

    def __init__(self) -> None:
        try:
            from sudachipy import dictionary, tokenizer
        except ImportError as exc:  # pragma: no cover - 環境依存
            raise SystemExit(
                "モデル変換には SudachiPy が必要です: "
                "uv pip install sudachipy sudachidict_core"
            ) from exc
        # 既定で sudachidict_core を使う（インストールされていれば）。
        self._tokenizer = dictionary.Dictionary().tokenizer()
        self._mode = tokenizer.Tokenizer.SplitMode.C
        self._cache: dict[str, bool] = {}

    def is_noun(self, word: str) -> bool:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        result = self._judge(word)
        self._cache[word] = result
        return result

    def _judge(self, word: str) -> bool:
        morphemes = self._tokenizer.tokenize(word, self._mode)
        if not morphemes:
            return False
        noun_count = 0
        for m in morphemes:
            pos = m.part_of_speech()
            pos1, pos2 = pos[0], pos[1] if len(pos) > 1 else ""
            if m.is_oov():
                return False  # 辞書にない語はノイズ（URL 片など）が多いので捨てる
            if pos1 == "名詞":
                if pos2 in _NOUN_EXCLUDE_SUBTYPES:
                    return False
                noun_count += 1
            elif pos1 in ("接頭辞", "接尾辞"):
                continue
            else:
                return False
        return noun_count > 0


def _iter_text_vectors(path: Path) -> Iterator[tuple[str, np.ndarray, int, int]]:
    """テキスト形式（word2vec C 形式）の (word, vec) を順に返す。

    tar.gz でもプレーンテキストでもよい。最初の 1 ファイルだけ読む。
    """
    if path.suffix == ".gz" or path.suffixes[-2:] == [".tar", ".gz"]:
        yield from _iter_tar_vectors(path)
        return

    with path.open("rb") as f:
        header = f.readline()
        dim_header = tuple(int(x) for x in header.split()[:2])
        yield from _iter_lines(f, dim_header)


def _iter_tar_vectors(path: Path) -> Iterator[tuple[str, np.ndarray, int, int]]:
    with tarfile.open(path, "r|gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            f = tf.extractfile(member)
            if f is None:
                continue
            header = f.readline()
            parts = header.split()
            if len(parts) != 2:
                raise SystemExit(f"想定外のヘッダーです: {header!r}")
            dim_header = (int(parts[0]), int(parts[1]))
            log.info(
                "読み込み開始: %s (%d 語, %d 次元)",
                member.name,
                dim_header[0],
                dim_header[1],
            )
            yield from _iter_lines(f, dim_header)
            return
    raise SystemExit(f"tar.gz 内にファイルが見つかりません: {path}")


def _iter_lines(
    f, dim_header: tuple[int, int]
) -> Iterator[tuple[str, np.ndarray, int, int]]:
    total, dim = dim_header
    seen = 0
    for raw in f:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        word, sep, values = line.partition(" ")
        if not sep:
            continue
        seen += 1
        if seen > total:
            break
        # 文字列 → float の変換は C 実装の fromstring が速い（非推奨警告は抑止）。
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            vec = np.fromstring(values, sep=" ", dtype=np.float32)
        if vec.shape[0] != dim:
            raise SystemExit(
                f"次元数が合いません: {word!r} は {vec.shape[0]} 次元（想定 {dim}）"
            )
        yield word, vec, seen, total


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("ダウンロード: %s", url)
    with urllib.request.urlopen(url) as response, dest.open("wb") as f:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        last_report = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if done - last_report >= 100 * 1024 * 1024:
                last_report = done
                pct = f"{100 * done / total:.0f}%" if total else "?"
                log.info("  %d MB (%s)", done // (1024 * 1024), pct)
    log.info("保存: %s", dest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--input",
        type=Path,
        help="chiVe のテキスト形式 (.tar.gz 可)。省略時は公式からダウンロード",
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="--input 省略時のダウンロード URL")
    parser.add_argument("--output", type=Path, default=Path("data/model"), help="出力ディレクトリ")
    parser.add_argument("--limit", type=int, default=50000, help="残す語数（頻度上位から）")
    parser.add_argument("--min-length", type=int, default=1, help="単語の最短文字数")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    if args.limit < 2:
        parser.error("--limit は 2 以上にしてください")

    source = args.input
    if source is None:
        source = DEFAULT_DEST
        if not source.is_file():
            _download(args.url, source)
    if not source.is_file():
        parser.error(f"入力が見つかりません: {source}")

    judge = NounJudge()

    words: list[str] = []
    vectors: list[np.ndarray] = []
    seen_words: set[str] = set()
    lines = 0
    rejected_prefilter = 0
    rejected_pos = 0
    started = time.perf_counter()

    for word, vec, seen, total in _iter_text_vectors(source):
        lines = seen
        if len(words) >= args.limit:
            break
        if len(word) < args.min_length or not _prefilter(word):
            rejected_prefilter += 1
            continue
        if word in seen_words:
            continue
        if not judge.is_noun(word):
            rejected_pos += 1
            continue
        norm = float(np.linalg.norm(vec))
        if norm == 0.0 or not np.isfinite(vec).all():
            continue
        words.append(word)
        vectors.append(vec)
        seen_words.add(word)
        if len(words) % 10000 == 0:
            log.info("  %d 語採用（%d 行目を走査）", len(words), seen)

    if not words:
        log.error("条件を満たす単語が 1 つもありませんでした")
        return 1

    mat = np.stack(
        [v / np.linalg.norm(v) for v in vectors], axis=0
    ).astype(np.float32, copy=False)

    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "matrix.npy", mat)
    (args.output / "words.json").write_text(
        json.dumps(words, ensure_ascii=False, indent=0) + "\n", encoding="utf-8"
    )

    meta = {
        "name": "chiVe v1.3 mc90 / nouns",
        "source": {
            "url": args.url,
            "file": str(source),
            "format": "word2vec text",
            "version": "v1.3 mc90 (Sudachi 0.6.8, SudachiDict 20240109-core)",
            "license": "Apache License 2.0",
            "copyright": (
                "Copyright (c) 2024 Works Applications Co., Ltd. "
                "Licensed under the Apache License, Version 2.0."
            ),
            "note": (
                "行順は学習時の語彙順（頻度の降順）とみなし、先頭から名詞を採用した。"
            ),
        },
        "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "vocab_size": len(words),
        "dim": int(mat.shape[1]),
        "limit": args.limit,
        "lines_scanned": lines,
        "rejected_by_prefilter": rejected_prefilter,
        "rejected_by_pos": rejected_pos,
        "normalized": True,
        "dtype": "float32",
        "pos_filter": "SudachiPy C mode: 名詞（非自立・数詞・接尾辞を除く）/ OOV は除外",
    }
    (args.output / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    log.info(
        "完了: %d 語 / %d 次元 / %.1f MB / %.1f 秒",
        len(words),
        mat.shape[1],
        mat.nbytes / (1024 * 1024),
        time.perf_counter() - started,
    )
    log.info("出力: %s (words.json, matrix.npy, meta.json)", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
