"""モデル読み込み。ここだけがモデル形式を知っている。

`load_model()` が返すのは次の 2 つに統一する:

- ``words``: 単語リスト（行順 = matrix の行順）
- ``mat``: L2 正規化済み float32 の ``(語彙数, 次元数)`` 行列

対応形式:

1. ディレクトリ: ``words.json`` (文字列の JSON 配列) + ``matrix.npy``
2. 単一ファイル: ``.npz`` に ``words`` と ``matrix`` を格納したもの

どちらも、保存時に正規化されていなくても読み込み時に正規化する。
つまり別モデルはこの 2 形式のどちらかで置けば Bot のコードを触らずに動く。
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np


def _read_words_and_matrix(model_path: Path) -> tuple[list[str], np.ndarray]:
    if model_path.is_file() and model_path.suffix == ".npz":
        with np.load(model_path, allow_pickle=False) as data:
            missing = {"words", "matrix"} - set(data.files)
            if missing:
                raise ValueError(
                    f"{model_path} に {sorted(missing)} がありません。"
                    " words と matrix の 2 つが必要です。"
                )
            words = [str(w) for w in data["words"]]
            mat = np.array(data["matrix"], dtype=np.float32)
        return words, mat

    if model_path.is_dir():
        words_path = model_path / "words.json"
        mat_path = model_path / "matrix.npy"
        if not words_path.is_file() or not mat_path.is_file():
            raise FileNotFoundError(
                f"{model_path} に words.json と matrix.npy が見つかりません。"
                " モデルの置き場所は config.toml の [model] dir で指定します。"
            )
        with words_path.open(encoding="utf-8") as f:
            words = json.load(f)
        if not isinstance(words, list) or not all(isinstance(w, str) for w in words):
            raise ValueError(f"{words_path} は文字列の JSON 配列にしてください。")
        # mmap で読んでから正規化した新しい配列を作る（元ファイルは閉じられる）。
        mat = np.load(mat_path, mmap_mode="r")
        mat = np.array(mat, dtype=np.float32)
        return words, mat

    raise FileNotFoundError(
        f"モデルが見つかりません: {model_path}"
        "（ディレクトリ（words.json + matrix.npy）か .npz ファイルを指定）"
    )


def _drop_duplicate_words(words: list[str], mat: np.ndarray) -> tuple[list[str], np.ndarray]:
    seen: dict[str, int] = {}
    keep: list[int] = []
    duplicates: list[str] = []
    for i, word in enumerate(words):
        if word in seen:
            duplicates.append(word)
            continue
        seen[word] = i
        keep.append(i)
    if duplicates:
        warnings.warn(
            f"単語リストに重複が {len(duplicates)} 件あったので先頭だけ残しました"
            f"（例: {duplicates[:5]}）",
            stacklevel=2,
        )
        words = [words[i] for i in keep]
        mat = mat[keep]
    return words, mat


def load_model(model_path: str | Path) -> tuple[list[str], np.ndarray]:
    """モデルを読み込み、(words, 正規化済み行列) を返す。"""
    words, mat = _read_words_and_matrix(Path(model_path))

    if not words:
        raise ValueError("単語リストが空です。")
    if any(not isinstance(w, str) or w == "" for w in words):
        raise ValueError("単語リストに空文字列が含まれています。")
    if mat.ndim != 2:
        raise ValueError(f"行列は 2 次元である必要があります（実際: {mat.ndim} 次元）")
    if mat.shape[0] != len(words):
        raise ValueError(
            f"行数と単語数が一致しません: matrix {mat.shape[0]} 行 / words {len(words)} 語"
        )
    if mat.shape[1] < 1:
        raise ValueError("ベクトルの次元数が 0 です。")

    words, mat = _drop_duplicate_words(words, mat)

    mat = np.asarray(mat, dtype=np.float32)
    if not np.isfinite(mat).all():
        raise ValueError("行列に NaN または inf が含まれています。")

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    zero_rows = np.flatnonzero(norms[:, 0] == 0.0)
    if zero_rows.size:
        raise ValueError(
            f"長さ 0 のベクトルが {zero_rows.size} 語あります"
            f"（例: {[words[i] for i in zero_rows[:5]]}）"
        )
    # 正規化はここ 1 回だけ。以降の演算は「正規化済み」を前提にする。
    mat = np.ascontiguousarray(mat / norms, dtype=np.float32)
    return words, mat
