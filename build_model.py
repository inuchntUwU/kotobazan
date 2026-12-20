#!/usr/bin/env python3
"""日本語 Wikipedia から、Bot 用の単語ベクトルモデルを作る。

流れ:

1. Hugging Face の ``wikimedia/wikipedia``（設定 ``20231101.ja``）を streaming で読み、
   先頭 ``--articles`` 記事の冒頭 ``--max-chars`` 文字だけを使う
2. SudachiPy（C モード）で分かち書きし、名詞・動詞・形容詞だけを残す
   （数詞・固有名詞・代名詞は除外）。語は ``normalized_form()`` に統一する。
   形式語・百科事典の定型語・1 文字の英数字と記号は ``STOPWORDS`` で落とす
3. 1 行 1 文・空白区切りの ``corpus.txt`` と、普通名詞の一覧 ``nouns.json`` を書く
4. gensim Word2Vec（skip-gram）で学習し、``wiki_ja.kv`` を保存する
5. 普通名詞だけを頻度順に最大 50,000 語選び、L2 正規化した float32 行列を
   ``mat.npy``（仕様名）と ``matrix.npy``（Bot が読む名前）の両方に保存する

出力は ``data/wiki_model/``（スモークは ``data/wiki_smoke/``）。``data/`` は
.gitignore 済み。旧 chiVe からの変換は ``legacy-model`` ブランチに保存している。

再実行:

- ``corpus.txt`` と ``nouns.json`` が両方あれば、分かち書きを飛ばして学習から再開する
- 片方だけなら途中停止とみなし、両方削除して分かち書きからやり直す
- ``--force-tokenize`` を付けると、両方あっても削除してやり直す

使い方::

    python build_model.py                                   # data/wiki_model に本番
    python build_model.py --articles 2000 --output data/wiki_smoke
    python build_model.py --articles 100000 --max-chars 2000
    python build_model.py --articles 1400000 --max-chars 20000 \
        --epochs 10 --window 10 --negative 15 --output data/wiki_1m_tuned
    python build_model.py --force-tokenize

出来たモデルの出来は ``scripts/eval_model.py`` で採点する（``eval/`` の固定問題）::

    python scripts/eval_model.py --model data/wiki_kanji2
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import logging
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

# Hugging Face のキャッシュはプロジェクト内に置く（リポジトリ外だと書き込めない環境がある）。
if "HF_HOME" not in os.environ:
    _repo_root = Path(__file__).resolve().parent
    _hf_home = _repo_root / ".cache" / "huggingface"
    _hf_home.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(_hf_home)
    os.environ.setdefault("HF_DATASETS_CACHE", str(_hf_home / "datasets"))

DATASET_NAME = "wikimedia/wikipedia"
# 2026-12-18 時点で get_dataset_config_names() に存在することを確認済み。
# 設定名が変わったら https://huggingface.co/datasets/wikimedia/wikipedia で確認する。
DATASET_CONFIG = "20231101.ja"

DEFAULT_ARTICLES = 100_000
DEFAULT_MAX_CHARS = 2_000
DEFAULT_OUTPUT = Path("data/wiki_model")

VECTOR_SIZE = 300
WINDOW = 5
MIN_COUNT = 10
SG = 1
EPOCHS = 5
NEGATIVE = 5
MAX_VOCAB = 50_000

MIN_LINE_CHARS = 10
MIN_TOKENS = 3
PROGRESS_EVERY = 2_000
BATCH_ARTICLES = 50

# 内容を持たない語を学習から外す。Wikipedia の定型文（「〜は〜年に放送された」）と
# 形式名詞が上位を占め、5 万語の枠と文脈を薄めていた（2026-12 の実測で、上位 200 語の
# うち 3 割がこれらだった）。形式語・指示語・助数詞・同語参照。
_STOPWORDS_FUNCTION = """
こと もの 物 為 事 場合 時 中 前 後 他 名 部 社 役 回 号 者 性 目 方 上 下 内 外 等
以上 以下 以内 以前 以降 一部 同 同年 同月 同日 同社 同氏 当時 当初 前述 後述 上述
下記 上記 別名 通称 俗称 略称 総称 呼称 名称 際 頃 共 全て うち 自身 必要 以外 最初
最後 多く 関係 中心 一人 とも 初 旧 数 人 度 所 点 側 機 期 式 巻 番 編 分 元 代 版 間
ザ オブ デ ラ ド アンド フォー
"""

# 百科事典の定型文でしか出てこない語。記事の「〜年に放送・発売された」を学んでも
# 語の意味は分からないので落とす（実測で 800 万トークン＝全体の 2.5%）。
_STOPWORDS_BOILERPLATE = """
放送 作品 発売 使用 番組 現在 出演 収録 設置 変更 発表 開催 設立 廃止 制作 製作 担当
所属 出場 一覧 公式 シリーズ 存在 登場 活動 開始 終了 公開 指定 獲得
"""

STOPWORDS = frozenset(_STOPWORDS_FUNCTION.split()) | frozenset(
    _STOPWORDS_BOILERPLATE.split()
)


# 出力ディスクの空きがこれを切ったら止める（data/ が 18GB の環境を想定）。
MIN_FREE_BYTES = 2 * 1024**3

_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?]+")
_WHITESPACE_RE = re.compile(r"\s+")

log = logging.getLogger("build_wiki_model")

# --- worker 側（各プロセスで Sudachi を初期化する） -------------------------

_tokenizer = None
_split_mode = None


def _init_worker() -> None:
    """ワーカーごとに Sudachi の Tokenizer を作る。"""
    global _tokenizer, _split_mode
    from sudachipy import dictionary, tokenizer

    _tokenizer = dictionary.Dictionary().tokenizer()
    _split_mode = tokenizer.Tokenizer.SplitMode.C


def is_stopword(word: str) -> bool:
    """学習に使わない語か。形式語のほか、1 文字の英数字・記号も落とす。"""
    if word in STOPWORDS:
        return True
    if len(word) == 1:
        # 「a」「m」「%」など。数式・楽曲表記の切れ端で、意味を持たない。
        return word.isascii() or not word.isalpha()
    return False


def _keep_token(pos: tuple[str, ...]) -> tuple[bool, bool]:
    """(残すか, 普通名詞か) を返す。"""
    pos1 = pos[0]
    pos2 = pos[1] if len(pos) > 1 else ""
    if pos1 == "名詞":
        if pos2 in ("数詞", "固有名詞", "代名詞"):
            return False, False
        return True, pos2 == "普通名詞"
    if pos1 in ("動詞", "形容詞"):
        return True, False
    return False, False


def _tokenize_text(text: str) -> tuple[list[str], Counter]:
    """1 記事を文に分けてトークン化する。corpus 行と普通名詞の出現数を返す。"""
    assert _tokenizer is not None and _split_mode is not None
    lines: list[str] = []
    nouns: Counter = Counter()

    for raw_line in text.splitlines():
        for piece in _SENTENCE_SPLIT_RE.split(raw_line):
            sentence = piece.strip()
            # 「10 文字未満の行は捨てる」はトークン化前の文の長さで判定する。
            if len(sentence) < MIN_LINE_CHARS:
                continue

            tokens: list[str] = []
            for morpheme in _tokenizer.tokenize(sentence, _split_mode):
                keep, is_common_noun = _keep_token(morpheme.part_of_speech())
                if not keep:
                    continue
                word = morpheme.normalized_form()
                if not word or _WHITESPACE_RE.search(word) or is_stopword(word):
                    continue
                tokens.append(word)
                if is_common_noun:
                    nouns[word] += 1

            if len(tokens) < MIN_TOKENS:
                continue
            lines.append(" ".join(tokens))

    return lines, nouns


def _process_batch(texts: list[str]) -> tuple[int, list[str], Counter]:
    all_lines: list[str] = []
    all_nouns: Counter = Counter()
    for text in texts:
        lines, nouns = _tokenize_text(text)
        all_lines.extend(lines)
        all_nouns.update(nouns)
    return len(texts), all_lines, all_nouns


# --- データ読み込み ---------------------------------------------------------


def _iter_articles(n_articles: int, max_chars: int) -> Iterator[str]:
    """HF の日本語 Wikipedia を streaming で先頭 n_articles 件だけ返す。"""
    from datasets import load_dataset

    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split="train", streaming=True)
    for i, example in enumerate(dataset):
        if i >= n_articles:
            break
        text = example.get("text") or ""
        yield text[:max_chars] if max_chars > 0 else text


def _batched(items: Iterator[str], size: int) -> Iterator[list[str]]:
    batch: list[str] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


# --- 分かち書き -------------------------------------------------------------


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _write_nouns(path: Path, counts: Counter) -> None:
    # 頻度の降順（同数は語の昇順）。Bot の語彙・お題候補としてそのまま使える配列。
    words = sorted(counts, key=lambda w: (-counts[w], w))
    path.write_text(
        json.dumps(words, ensure_ascii=False, indent=0) + "\n", encoding="utf-8"
    )


def _tokenize(
    n_articles: int,
    max_chars: int,
    output: Path,
    workers: int,
) -> tuple[int, float]:
    """corpus.txt と nouns.json を作る。(文数, 所要秒) を返す。"""
    corpus_path = output / "corpus.txt"
    nouns_path = output / "nouns.json"
    noun_counts: Counter = Counter()
    line_count = 0
    processed = 0
    started = time.perf_counter()

    log.info(
        "分かち書き開始: %s / %s, 先頭 %d 記事, 各 %d 文字, %d ワーカー",
        DATASET_NAME,
        DATASET_CONFIG,
        n_articles,
        max_chars,
        workers,
    )

    with (
        corpus_path.open("w", encoding="utf-8", newline="\n") as corpus,
        mp.Pool(processes=workers, initializer=_init_worker) as pool,
    ):
        batches = _batched(_iter_articles(n_articles, max_chars), BATCH_ARTICLES)
        for batch_size, lines, nouns in pool.imap(_process_batch, batches, chunksize=1):
            for line in lines:
                corpus.write(line)
                corpus.write("\n")
            line_count += len(lines)
            noun_counts.update(nouns)
            processed += batch_size

            if processed % PROGRESS_EVERY == 0 or processed >= n_articles:
                corpus.flush()
                elapsed = time.perf_counter() - started
                rate = processed / elapsed if elapsed > 0 else 0.0
                remaining = max(0, n_articles - processed)
                eta = remaining / rate if rate > 0 else 0.0
                log.info(
                    "  %d/%d 記事 (%.1f%%) / %s / %.1f 記事/秒 / ETA %s / 文 %d",
                    processed,
                    n_articles,
                    100.0 * processed / n_articles if n_articles else 0.0,
                    _fmt_duration(elapsed),
                    rate,
                    _fmt_duration(eta),
                    line_count,
                )
                free = shutil.disk_usage(output).free
                if free < MIN_FREE_BYTES:
                    raise SystemExit(
                        f"ディスクの空きが {free / 1024**3:.2f} GB になったので停止します"
                    )

    # nouns.json は最後に書く。これがある = 分かち書きが完走した、という目印。
    _write_nouns(nouns_path, noun_counts)
    elapsed = time.perf_counter() - started
    log.info(
        "分かち書き完了: %d 記事 / %d 文 / 普通名詞 %d 語 / %s",
        processed,
        line_count,
        len(noun_counts),
        _fmt_duration(elapsed),
    )
    return line_count, elapsed


def _prepare_tokenization(output: Path, force: bool) -> bool:
    """分かち書きをやり直す必要があれば True。再開できるなら False。"""
    corpus_path = output / "corpus.txt"
    nouns_path = output / "nouns.json"

    if force:
        for path in (corpus_path, nouns_path):
            if path.exists():
                path.unlink()
                log.info("--force-tokenize: 削除 %s", path)
        return True

    has_corpus = corpus_path.is_file()
    has_nouns = nouns_path.is_file()
    if has_corpus and has_nouns:
        log.info(
            "分かち書き済みの corpus.txt と nouns.json があるので、学習から再開します"
        )
        return False
    if has_corpus or has_nouns:
        log.info(
            "corpus.txt と nouns.json の片方だけなので、途中停止とみなして削除します"
        )
        for path in (corpus_path, nouns_path):
            if path.exists():
                path.unlink()
                log.info("  削除 %s", path)
    return True


def _count_lines(path: Path) -> int:
    count = 0
    with path.open("rb") as f:
        for _ in f:
            count += 1
    return count


# --- 学習と書き出し ---------------------------------------------------------


def _train_and_export(
    output: Path,
    workers: int,
    corpus_lines: int,
    tokenize_seconds: float,
    n_articles: int,
    max_chars: int,
    *,
    epochs: int = EPOCHS,
    window: int = WINDOW,
    negative: int = NEGATIVE,
    vector_size: int = VECTOR_SIZE,
) -> dict:
    import numpy as np
    from gensim.models import Word2Vec
    from gensim.models.word2vec import LineSentence

    corpus_path = output / "corpus.txt"
    nouns_path = output / "nouns.json"

    train_started = time.perf_counter()
    log.info(
        "学習開始: vector_size=%d window=%d min_count=%d sg=%d negative=%d "
        "epochs=%d workers=%d",
        vector_size,
        window,
        MIN_COUNT,
        SG,
        negative,
        epochs,
        workers,
    )
    model = Word2Vec(
        sentences=LineSentence(str(corpus_path)),
        vector_size=vector_size,
        window=window,
        min_count=MIN_COUNT,
        sg=SG,
        negative=negative,
        epochs=epochs,
        workers=workers,
    )
    train_seconds = time.perf_counter() - train_started
    wv = model.wv
    log.info(
        "学習完了: 語彙 %d 語 / %s",
        len(wv),
        _fmt_duration(train_seconds),
    )

    with nouns_path.open(encoding="utf-8") as f:
        nouns = set(json.load(f))

    # 普通名詞だけを、wv.index_to_key（頻度順）の順で最大 50,000 語。
    selected = [
        word for word in wv.index_to_key if word in nouns and not is_stopword(word)
    ][:MAX_VOCAB]
    if not selected:
        raise SystemExit("nouns.json に含まれる語が Word2Vec の語彙にありません")

    indices = [wv.key_to_index[word] for word in selected]
    mat = np.asarray(wv.vectors[indices], dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    if not np.isfinite(mat).all() or (norms == 0).any():
        raise SystemExit("単語ベクトルに NaN/inf またはゼロベクトルがあります")
    mat = np.ascontiguousarray(mat / norms, dtype=np.float32)

    log.info(
        "語彙を選定: %d 語（上限 %d）, 次元 %d", len(selected), MAX_VOCAB, mat.shape[1]
    )

    # Bot が読む形式（words.json + matrix.npy）と、仕様名の mat.npy の両方を出す。
    np.save(output / "mat.npy", mat)
    shutil.copyfile(output / "mat.npy", output / "matrix.npy")
    (output / "words.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=0) + "\n", encoding="utf-8"
    )

    kv_path = output / "wiki_ja.kv"
    # separately=[] で 1 ファイルにまとめる（.vectors.npy を横に作らない）。
    wv.save(str(kv_path), separately=[])
    stale_sidecar = output / "wiki_ja.kv.vectors.npy"
    if stale_sidecar.exists():
        stale_sidecar.unlink()

    built_at = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    meta = {
        "name": "Wikipedia 日本語 / Sudachi 普通名詞",
        "source": {
            "dataset": DATASET_NAME,
            "config": DATASET_CONFIG,
            "url": "https://huggingface.co/datasets/wikimedia/wikipedia",
            "license": "CC BY-SA 4.0",
            "articles": n_articles,
            "max_chars_per_article": max_chars,
            "note": "各記事の冒頭 max_chars 文字のみを使用",
        },
        "built_at": built_at,
        "tokenizer": "SudachiPy SplitMode.C / normalized_form()",
        "pos_filter": "名詞・動詞・形容詞（数詞・固有名詞・代名詞は除外）",
        "common_nouns": "名詞-普通名詞 のみを nouns.json に収録",
        "min_line_chars": MIN_LINE_CHARS,
        "min_tokens": MIN_TOKENS,
        "stopwords": {
            "count": len(STOPWORDS),
            "note": "形式語・指示語・助数詞のほか、1 文字の英数字と記号を除外",
        },
        "word2vec": {
            "vector_size": vector_size,
            "window": window,
            "min_count": MIN_COUNT,
            "sg": SG,
            "negative": negative,
            "epochs": epochs,
            "workers": workers,
        },
        "vocab_size": len(selected),
        "dim": int(mat.shape[1]),
        "normalized": True,
        "dtype": "float32",
        "corpus_lines": corpus_lines,
        "tokenize_seconds": round(tokenize_seconds, 1),
        "train_seconds": round(train_seconds, 1),
        "versions": {
            "python": sys.version.split()[0],
            "datasets": importlib.metadata.version("datasets"),
            "gensim": importlib.metadata.version("gensim"),
            "numpy": np.__version__,
            "sudachipy": importlib.metadata.version("SudachiPy"),
            "sudachidict_core": importlib.metadata.version("SudachiDict-core"),
        },
        "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
    }
    (output / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    log.info("書き出し完了: words.json / mat.npy / matrix.npy / wiki_ja.kv / meta.json")
    log.info("出力: %s（%.1f MB の行列）", output, mat.nbytes / (1024 * 1024))
    return meta


# --- エントリポイント -------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--articles",
        type=int,
        default=DEFAULT_ARTICLES,
        help=f"読む記事数（既定 {DEFAULT_ARTICLES}）",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help=f"各記事の冒頭何文字を使うか（既定 {DEFAULT_MAX_CHARS}）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"出力ディレクトリ（既定 {DEFAULT_OUTPUT}）",
    )
    parser.add_argument(
        "--force-tokenize",
        action="store_true",
        help="corpus.txt と nouns.json があっても削除して分かち書きからやり直す",
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS, help=f"学習の周回数（既定 {EPOCHS}）"
    )
    parser.add_argument(
        "--window", type=int, default=WINDOW, help=f"文脈の幅（既定 {WINDOW}）"
    )
    parser.add_argument(
        "--negative",
        type=int,
        default=NEGATIVE,
        help=f"負例サンプリング数（既定 {NEGATIVE}）",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=VECTOR_SIZE,
        help=f"ベクトルの次元数（既定 {VECTOR_SIZE}）",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s"
    )
    # HF クライアントの HTTP リクエスト 1 本ごとのログは邪魔なので抑える。
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.articles < 1:
        parser.error("--articles は 1 以上にしてください")
    if args.max_chars < MIN_LINE_CHARS:
        parser.error(f"--max-chars は {MIN_LINE_CHARS} 以上にしてください")
    for name in ("epochs", "window", "negative"):
        if getattr(args, name) < 1:
            parser.error(f"--{name} は 1 以上にしてください")
    if args.dim < 2:
        parser.error("--dim は 2 以上にしてください")

    cpu_count = os.cpu_count() or 2
    workers = max(1, cpu_count - 1)
    args.output.mkdir(parents=True, exist_ok=True)

    log.info(
        "設定: articles=%d max_chars=%d output=%s workers=%d "
        "epochs=%d window=%d negative=%d dim=%d",
        args.articles,
        args.max_chars,
        args.output,
        workers,
        args.epochs,
        args.window,
        args.negative,
        args.dim,
    )

    needs_tokenize = _prepare_tokenization(args.output, args.force_tokenize)
    if needs_tokenize:
        if "HOME" not in os.environ:  # 念のため（datasets が参照することがある）
            os.environ["HOME"] = str(Path.home())
        corpus_lines, tokenize_seconds = _tokenize(
            args.articles, args.max_chars, args.output, workers
        )
    else:
        corpus_lines = _count_lines(args.output / "corpus.txt")
        tokenize_seconds = 0.0
        log.info("既存の corpus.txt: %d 文", corpus_lines)

    meta = _train_and_export(
        args.output,
        workers,
        corpus_lines,
        tokenize_seconds,
        args.articles,
        args.max_chars,
        epochs=args.epochs,
        window=args.window,
        negative=args.negative,
        vector_size=args.dim,
    )

    log.info(
        "完了: %d 語 / %d 次元 / 分かち書き %s / 学習 %s / 合計 %s",
        meta["vocab_size"],
        meta["dim"],
        _fmt_duration(tokenize_seconds),
        _fmt_duration(meta["train_seconds"]),
        _fmt_duration(tokenize_seconds + meta["train_seconds"]),
    )
    return 0


if __name__ == "__main__":
    try:
        _exit_code = main()
    except KeyboardInterrupt:
        log.warning("中断しました")
        _exit_code = 130
    except SystemExit as exc:
        if exc.code not in (0, None) and not isinstance(exc.code, int):
            log.error("%s", exc.code)
        _exit_code = exc.code if isinstance(exc.code, int) else 1
    except BaseException:
        log.exception("予期しないエラーで停止しました")
        _exit_code = 1
    finally:
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
    # datasets の streaming は終了時にスレッドが残って固まることがあるため、
    # ログを flush してから明示的にプロセスを終える（Pool は main 内で join 済み）。
    os._exit(_exit_code)
