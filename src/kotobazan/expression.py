"""式のパースとベクトル合成。

`+` / `-` 区切りで項を並べる。演算子ごとに適用関数を分けてあるので、
将来 ``2*人生``（係数）や ``人生 ~ 金``（平均）を足すときは、
パーサの演算子集合と ``OPERATORS`` に 1 つずつ追加すればよい。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

MAX_TERMS = 6
MAX_TEXT_LEN = 60

# 全角の＋－と、Unicode のマイナス記号も演算子として受け付ける。
_SIGN_TRANSLATION = str.maketrans({"\uFF0B": "+", "\uFF0D": "-", "\u2212": "-"})
_SPACES = (" ", "\u3000")

_SPLIT_RE = re.compile(r"([+\-])")


class ExpressionError(ValueError):
    """式が仕様を満たさないときに投げる。message はそのままユーザーに返せる日本語。"""


@dataclass(frozen=True)
class Term:
    op: str  # "+" or "-"
    word: str


def normalise_text(text: str) -> str:
    """全角の演算子を ASCII に直し、半角・全角スペースを取り除く。"""
    text = text.translate(_SIGN_TRANSLATION)
    for space in _SPACES:
        text = text.replace(space, "")
    return text


def parse_expression(text: str) -> list[Term]:
    """式を Term のリストにする。最初の項に符号が無ければ '+' とみなす。"""
    if not isinstance(text, str):
        raise ExpressionError("式は文字列で指定してください。")
    if len(text) > MAX_TEXT_LEN:
        raise ExpressionError(
            f"式は {MAX_TEXT_LEN} 文字までです（現在 {len(text)} 文字）。"
        )
    s = normalise_text(text)
    if not s:
        raise ExpressionError("式が空です。「友達 + 猫」のように指定してください。")

    parts = _SPLIT_RE.split(s)
    terms: list[Term] = []
    pending = "+"
    i = 0
    if parts[0] == "":
        # 先頭が演算子（例: "-人生 + 友達"）。符号として受け取る。
        if len(parts) < 2 or parts[1] not in ("+", "-"):
            raise ExpressionError("式の形式が正しくありません。")
        pending = parts[1]
        i = 2

    while i < len(parts):
        word = parts[i]
        if word == "":
            raise ExpressionError(
                "演算子「+」「-」が続いています。項と項の間に 1 つだけ置いてください。"
            )
        if word in ("+", "-"):
            raise ExpressionError("式の形式が正しくありません。")
        terms.append(Term(pending, word))
        if i + 1 >= len(parts):
            break
        op = parts[i + 1]
        if op not in ("+", "-"):
            raise ExpressionError("式の形式が正しくありません。")
        if i + 2 >= len(parts) or parts[i + 2] == "":
            raise ExpressionError(
                "式の末尾が演算子です。演算子の後ろに単語を置いてください。"
            )
        pending = op
        i += 2

    if not terms:
        raise ExpressionError("式に単語がありません。")
    if len(terms) > MAX_TERMS:
        raise ExpressionError(
            f"単語は最大 {MAX_TERMS} 個までです（現在 {len(terms)} 個）。"
        )
    if all(term.op == "-" for term in terms):
        raise ExpressionError("「+」で足す単語を最低 1 つ入れてください。")
    return terms


def format_expression(terms: list[Term]) -> str:
    """返信に出す正規化済みの式。最初の項が + なら符号を省く。"""
    if not terms:
        return ""
    head = terms[0].word if terms[0].op == "+" else f"-{terms[0].word}"
    rest = "".join(f" {term.op} {term.word}" for term in terms[1:])
    return head + rest


# --- 演算子ごとの適用関数 -------------------------------------------------
# 引数は (累積ベクトル, 単語ベクトル)。新しい演算子はここに足す。


def _apply_add(acc: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return acc + vec


def _apply_subtract(acc: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return acc - vec


OPERATORS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "+": _apply_add,
    "-": _apply_subtract,
}


def build_vector(
    terms: list[Term],
    word_index: dict[str, int],
    mat: np.ndarray,
) -> np.ndarray:
    """式のベクトル = 正規化済み単語ベクトルの足し引き → 正規化。"""
    acc = np.zeros(mat.shape[1], dtype=np.float32)
    for term in terms:
        try:
            apply = OPERATORS[term.op]
        except KeyError:  # パーサと OPERATORS の不整合は早期に気付きたい
            raise ExpressionError(f"未対応の演算子です: {term.op}") from None
        acc = apply(acc, mat[word_index[term.word]])
    norm = float(np.linalg.norm(acc))
    if norm == 0.0:
        raise ExpressionError(
            "足し引きの結果がゼロベクトルになりました。単語の組み合わせを変えてください。"
        )
    return acc / norm
