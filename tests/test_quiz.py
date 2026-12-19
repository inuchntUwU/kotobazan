import random

import numpy as np
import pytest

from kotobazan.quiz import (
    AlreadySolvedError,
    AnswerFormatError,
    NoActiveProblemError,
    OperandAnswerError,
    QuizError,
    QuizGame,
    UnknownAnswerWordsError,
)


def normalise(vectors) -> np.ndarray:
    mat = np.asarray(vectors, dtype=np.float32)
    return mat / np.linalg.norm(mat, axis=1, keepdims=True)


@pytest.fixture
def words() -> list[str]:
    return ["a", "b", "c", "near", "far", "x", "y", "z"]


@pytest.fixture
def mat() -> np.ndarray:
    # a + b = [1, 0, 0] に正規化される。c がそのままの向き。
    # near は c に近く、far は遠い。
    return normalise(
        [
            [1.0, 0.0, 0.0],   # a
            [1.0, 0.0, 0.0],   # b
            [1.0, 0.0, 0.0],   # c
            [0.95, 0.312, 0.0],  # near
            [0.5, 0.866, 0.0],   # far
            [0.0, 1.0, 0.0],   # x
            [0.0, 0.0, 1.0],   # y
            [0.7, 0.7, 0.0],   # z
        ]
    )


@pytest.fixture
def quiz(words, mat) -> QuizGame:
    return QuizGame(
        words,
        mat,
        seed_problems=[("a", "b")],
        rng=random.Random(0),
        min_similarity=0.0,
        accept_margin=0.12,
        hub_limit=8,
        common_limit=8,
        top_word_limit=8,
    )


def test_first_problem_uses_seed(quiz):
    problem = quiz.new_problem(1)
    assert problem.number == 1
    assert problem.terms == ("a", "b")
    assert problem.display == "a + b"
    assert problem.top_word == "c"
    assert problem.top_similarity == pytest.approx(1.0)
    assert problem.accept_similarity == pytest.approx(0.88)


def test_near_answer_is_correct(quiz):
    quiz.new_problem(1)
    outcome = quiz.evaluate(1, "near")
    assert outcome.correct is True
    assert outcome.similarity == pytest.approx(0.95, abs=1e-3)
    assert outcome.attempts == 1
    assert outcome.top_word == "c"


def test_far_answer_is_incorrect(quiz):
    quiz.new_problem(1)
    outcome = quiz.evaluate(1, "far")
    assert outcome.correct is False
    assert outcome.similarity == pytest.approx(0.5, abs=1e-3)


def test_operand_answer_is_rejected(quiz):
    quiz.new_problem(1)
    with pytest.raises(OperandAnswerError):
        quiz.evaluate(1, "a")
    with pytest.raises(OperandAnswerError):
        quiz.evaluate(1, "a・b")


def test_unknown_word_is_reported(quiz):
    quiz.new_problem(1)
    with pytest.raises(UnknownAnswerWordsError) as exc:
        quiz.evaluate(1, "unknown")
    assert "unknown" in str(exc.value)


def test_compound_answer_is_allowed(quiz):
    quiz.new_problem(1)
    outcome = quiz.evaluate(1, "near・c")
    assert outcome.correct is True
    assert outcome.similarity == pytest.approx(0.9874, abs=1e-3)


def test_answer_format_errors(quiz):
    quiz.new_problem(1)
    with pytest.raises(AnswerFormatError):
        quiz.evaluate(1, "")
    with pytest.raises(AnswerFormatError):
        quiz.evaluate(1, "a b c x y")
    with pytest.raises(AnswerFormatError):
        quiz.evaluate(1, "あ" * 41)


def test_no_active_problem(quiz):
    with pytest.raises(NoActiveProblemError):
        quiz.evaluate(1, "near")


def test_already_solved(quiz):
    quiz.new_problem(1)
    quiz.evaluate(1, "near")
    with pytest.raises(AlreadySolvedError):
        quiz.evaluate(1, "near")


def test_new_problem_increments_and_avoids_repeat(words, mat):
    game = QuizGame(
        words,
        mat,
        seed_problems=[("a", "b"), ("x", "y")],
        rng=random.Random(1),
        hub_limit=1,
        common_limit=1,
        top_word_limit=8,
    )
    first = game.new_problem(1)
    second = game.new_problem(1)
    assert first.number == 1
    assert second.number == 2
    assert second.terms != first.terms
    assert game.current_problem(1) is second


def test_falls_back_to_seed_when_generation_fails(words, mat):
    game = QuizGame(
        words,
        mat,
        seed_problems=[("a", "b")],
        rng=random.Random(0),
        hub_limit=1,
        common_limit=1,
        top_word_limit=8,
    )
    game.new_problem(1)
    problem = game.new_problem(1)
    assert problem.terms == ("a", "b")
    assert problem.number == 2


def test_no_problem_available_raises(words, mat):
    game = QuizGame(
        words,
        mat,
        seed_problems=[],
        rng=random.Random(0),
        hub_limit=1,
        common_limit=1,
    )
    with pytest.raises(QuizError):
        game.new_problem(1)
