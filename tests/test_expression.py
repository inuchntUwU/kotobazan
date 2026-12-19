import numpy as np
import pytest

from kotobazan.expression import (
    ExpressionError,
    Term,
    build_vector,
    format_expression,
    normalise_text,
    parse_expression,
)


def test_parse_standard_expression():
    terms = parse_expression("人生 - 金 + 友達")
    assert terms == [Term("+", "人生"), Term("-", "金"), Term("+", "友達")]


def test_spaces_are_ignored():
    assert parse_expression("  人生\u3000-\u3000金  +  友達 ")
    assert format_expression(parse_expression("  人生\u3000-\u3000金  +  友達 ")) == (
        "人生 - 金 + 友達"
    )


def test_full_width_signs_are_accepted():
    assert parse_expression("人生－金＋友達") == [
        Term("+", "人生"),
        Term("-", "金"),
        Term("+", "友達"),
    ]


def test_first_term_defaults_to_plus():
    assert parse_expression("猫") == [Term("+", "猫")]
    assert parse_expression("猫 + 犬") == [Term("+", "猫"), Term("+", "犬")]


def test_leading_minus_is_allowed_if_a_plus_term_exists():
    assert parse_expression("-人生 + 猫") == [Term("-", "人生"), Term("+", "猫")]


def test_format_expression_keeps_leading_minus():
    terms = parse_expression("-人生 + 猫")
    assert format_expression(terms) == "-人生 + 猫"


@pytest.mark.parametrize("text", ["", "   ", "\u3000"])
def test_empty_expression_is_rejected(text):
    with pytest.raises(ExpressionError, match="空"):
        parse_expression(text)


@pytest.mark.parametrize("text", ["人生+", "人生 + + 猫", "人生-", "+", "-"])
def test_dangling_or_doubled_operators_are_rejected(text):
    with pytest.raises(ExpressionError):
        parse_expression(text)


def test_all_minus_is_rejected():
    with pytest.raises(ExpressionError, match="足す"):
        parse_expression("-人生 - 金")


def test_too_many_terms_are_rejected():
    with pytest.raises(ExpressionError, match="最大 6"):
        parse_expression("a+b+c+d+e+f+g")


def test_six_terms_are_allowed():
    assert len(parse_expression("a+b+c+d+e+f")) == 6


def test_expression_length_limit():
    assert len(parse_expression("あ" * 60)) == 1
    with pytest.raises(ExpressionError, match="60 文字"):
        parse_expression("あ" * 61)


def test_normalise_text_keeps_other_characters():
    assert normalise_text(" 人生 ") == "人生"
    assert normalise_text("ＡＩ") == "ＡＩ"  # 全角英字は単語の一部として残す


def test_build_vector_uses_normalised_rows():
    words = ["a", "b"]
    mat = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    index = {w: i for i, w in enumerate(words)}

    vec = build_vector([Term("+", "a"), Term("-", "b")], index, mat)
    assert vec.shape == (2,)
    assert np.isclose(np.linalg.norm(vec), 1.0)
    assert vec[0] > 0 and vec[1] < 0


def test_build_vector_rejects_zero_vector():
    mat = np.array([[1.0, 0.0]], dtype=np.float32)
    index = {"a": 0}
    with pytest.raises(ExpressionError, match="ゼロベクトル"):
        build_vector([Term("+", "a"), Term("-", "a")], index, mat)
