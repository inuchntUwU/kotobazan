import math

import numpy as np
import pytest

from kotobazan.scoring import rank_of_topic, score_from_rank


def test_rank_one_is_full_score():
    assert score_from_rank(1, 50000) == 100.0


def test_last_rank_is_zero():
    assert score_from_rank(50000, 50000) == 0.0


def test_formula_matches_spec():
    rank, limit = 128, 50000
    expected = 100.0 * (1.0 - math.log(rank) / math.log(limit))
    assert score_from_rank(rank, limit) == pytest.approx(expected)


def test_score_decreases_with_rank():
    scores = [score_from_rank(r, 50000) for r in (1, 2, 10, 100, 1000, 10000, 50000)]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == 100.0
    assert scores[-1] == 0.0


def test_score_is_clamped_to_zero_when_rank_exceeds_limit():
    assert score_from_rank(100, 10) == 0.0


@pytest.mark.parametrize("rank,limit", [(0, 50000), (1, 1)])
def test_invalid_parameters(rank, limit):
    with pytest.raises(ValueError):
        score_from_rank(rank, limit)


def _normalise(vectors) -> np.ndarray:
    mat = np.asarray(vectors, dtype=np.float32)
    return mat / np.linalg.norm(mat, axis=1, keepdims=True)


def test_used_words_are_excluded_from_ranking():
    # topic と near がほぼ同じ向き。式に near を使うと near は順位から消える。
    mat = _normalise(
        [
            [1.0, 0.0],      # 0: topic
            [0.99, 0.141],   # 1: near
            [0.5, 0.866],    # 2: mid
            [0.0, 1.0],      # 3: far
        ]
    )
    query = mat[1]

    # near を除外しないと near が topic より上に来るので 2 位
    rank_without, _ = rank_of_topic(mat, query, 0, exclude_indices=None, vocab_limit=4)
    assert rank_without == 2

    # near を除外すると 1 位
    rank_with, score = rank_of_topic(mat, query, 0, exclude_indices={1}, vocab_limit=4)
    assert rank_with == 1
    assert score == 100.0


def test_topic_cannot_be_excluded():
    mat = _normalise([[1.0, 0.0], [0.0, 1.0]])
    query = mat[0]
    with pytest.raises(ValueError, match="お題"):
        rank_of_topic(mat, query, 0, exclude_indices={0})


def test_equal_similarity_is_the_same_rank():
    # topic と同じ向きの語がもう 1 つある → どちらも 1 位
    mat = _normalise(
        [
            [1.0, 0.0],  # topic
            [1.0, 0.0],  # 同点
            [0.0, 1.0],  # 低い
        ]
    )
    query = mat[0]
    rank, _ = rank_of_topic(mat, query, 0, exclude_indices=None, vocab_limit=3)
    assert rank == 1
