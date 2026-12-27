import random

import numpy as np
import pytest

from kotobazan.quiz import (
    AlreadyFailedError,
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
        exclude_ascii=False,
        kanji2_only=False,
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
        exclude_ascii=False,
        kanji2_only=False,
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
        exclude_ascii=False,
        kanji2_only=False,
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


def test_min_answer_rank_is_clamped(words, mat):
    game = QuizGame(
        words,
        mat,
        min_answer_rank=-5,
        top_word_limit=8,
        exclude_ascii=False,
        kanji2_only=False,
    )
    assert game.min_answer_rank == 0


def test_min_answer_rank_blocks_generation(words, mat):
    # 語彙 8 語すべてを下限で拒否すると、自動生成は必ず失敗して seed に戻る。
    game = QuizGame(
        words,
        mat,
        seed_problems=[("a", "b")],
        rng=random.Random(0),
        min_similarity=0.0,
        hub_limit=8,
        common_limit=8,
        top_word_limit=8,
        exclude_ascii=False,
        kanji2_only=False,
        min_answer_rank=8,
    )
    for _ in range(3):
        assert game.new_problem(1).terms == ("a", "b")


def test_min_answer_rank_keeps_generation_when_answer_is_rare(words, mat):
    # near + far の答え z は index 7 なので、下限 3 でも生成できる。
    game = QuizGame(
        words,
        mat,
        seed_problems=[("a", "b")],
        rng=random.Random(0),
        min_similarity=0.0,
        hub_limit=8,
        common_limit=8,
        top_word_limit=8,
        exclude_ascii=False,
        kanji2_only=False,
        min_answer_rank=3,
    )
    game.new_problem(1)
    terms = {tuple(sorted(game.new_problem(1).terms)) for _ in range(10)}
    assert ("far", "near") in terms


def test_is_ambiguous_kana():
    from kotobazan.quiz import is_ambiguous_kana

    assert is_ambiguous_kana("かわ")
    assert is_ambiguous_kana("ひ")
    assert not is_ambiguous_kana("はじめ")
    assert not is_ambiguous_kana("川")
    assert not is_ambiguous_kana("ab")


@pytest.fixture
def sub_quiz() -> QuizGame:
    # (A - B) + 共通方向(A + B) が X の向きになる。N は A + B の方向で、答えにならない。
    words = ["A", "B", "X", "N", "Y"]
    mat = normalise(
        [
            [1.0, 0.0],           # A
            [0.0, 1.0],           # B
            [0.707, -0.707],      # X = A - B の向き
            [0.707, 0.707],       # N = A + B の向き
            [-1.0, 0.0],          # Y
        ]
    )
    return QuizGame(
        words,
        mat,
        seed_problems=[("A", "B")],
        rng=random.Random(0),
        min_similarity=0.0,
        accept_margin=0.12,
        hub_limit=5,
        common_limit=5,
        top_word_limit=5,
        min_answer_rank=0,
        exclude_ascii=False,
        kanji2_only=False,
        operators=("-",),
    )


def test_subtraction_problem_uses_seed_and_minus(sub_quiz):
    problem = sub_quiz.new_problem(1)
    assert problem.operator == "-"
    assert problem.terms == ("A", "B")
    assert problem.display == "A - B"
    assert problem.top_word == "X"
    assert problem.top_similarity == pytest.approx(0.8165, abs=1e-3)
    assert problem.accept_similarity == pytest.approx(0.7665, abs=1e-3)


def test_subtraction_accepts_completion_answer(sub_quiz):
    sub_quiz.new_problem(1)
    outcome = sub_quiz.evaluate(1, "X")
    assert outcome.correct is True
    assert outcome.similarity == pytest.approx(0.8165, abs=1e-3)


def test_subtraction_rejects_unrelated_answer(sub_quiz):
    sub_quiz.new_problem(1)
    outcome = sub_quiz.evaluate(1, "N")
    assert outcome.correct is False


def test_subtraction_rejects_operands(sub_quiz):
    sub_quiz.new_problem(1)
    with pytest.raises(OperandAnswerError):
        sub_quiz.evaluate(1, "A")


def test_subtraction_weak_seed_stays_solvable(sub_quiz):
    # 1 位が下限 0.75 より弱い問題でも、その語だけは正解にできる。
    weak = QuizGame(
        sub_quiz.words,
        sub_quiz.mat,
        seed_problems=[("Y", "B")],
        rng=random.Random(0),
        min_similarity=0.0,
        hub_limit=5,
        common_limit=5,
        top_word_limit=5,
        min_answer_rank=0,
        exclude_ascii=False,
        kanji2_only=False,
        operators=("-",),
    )
    problem = weak.new_problem(1)
    assert problem.top_similarity < 0.75
    assert problem.accept_similarity == pytest.approx(problem.top_similarity)
    assert weak.evaluate(1, problem.top_word).correct is True


def test_operators_reject_unknown_symbol(words, mat):
    with pytest.raises(ValueError):
        QuizGame(words, mat, operators=("*",))


@pytest.fixture
def gate_quiz() -> QuizGame:
    # 上院·下院 = 0.8、上院·定例 = 0.6、上院·火曜 = 0（別の話題）。
    words = ["上院", "下院", "定例", "火曜"]
    mat = normalise(
        [
            [1.0, 0.0],    # 上院
            [0.8, 0.6],    # 下院
            [0.6, 0.8],    # 定例
            [0.0, 1.0],    # 火曜
        ]
    )
    return QuizGame(
        words,
        mat,
        seed_problems=[("上院", "下院")],
        rng=random.Random(0),
        min_similarity=0.0,
        hub_limit=4,
        common_limit=4,
        top_word_limit=4,
        min_answer_rank=0,
        exclude_ascii=False,
        kanji2_only=False,
        operators=("-",),
    )


def test_shares_kanji():
    from kotobazan.quiz import shares_kanji

    assert shares_kanji("上院", "下院")
    assert shares_kanji("長男", "三男")
    assert not shares_kanji("上院", "定例")
    assert not shares_kanji("人妻", "火曜")


def test_sub_gate_rejects_distant_operand(gate_quiz):
    assert gate_quiz._sub_operands_ok(0, 1, []) is True
    assert gate_quiz._sub_operands_ok(0, 3, []) is False  # 火曜は別の話題


def test_sub_gate_requires_shared_kanji_in_answer(gate_quiz):
    assert gate_quiz._sub_answer_ok(0, 1) is True  # 上院 / 下院
    assert gate_quiz._sub_answer_ok(0, 2) is False  # 上院 / 定例


def test_sub_gate_can_disable_kanji_check(gate_quiz):
    gate_quiz.sub_answer_shares_kanji = False
    assert gate_quiz._sub_answer_ok(0, 2) is True


def test_answer_max_rank_blocks_rare_answer(words, mat):
    # 答え c は index 2。上限を 2 にすると自動生成は必ず失敗して seed に戻る。
    game = QuizGame(
        words,
        mat,
        seed_problems=[("a", "b")],
        rng=random.Random(0),
        min_similarity=0.0,
        hub_limit=8,
        common_limit=8,
        top_word_limit=8,
        min_answer_rank=0,
        answer_max_rank=2,
        exclude_ascii=False,
        kanji2_only=False,
    )
    for _ in range(3):
        assert game.new_problem(1).terms == ("a", "b")


def test_answer_max_rank_keeps_generation_when_answer_is_common(words, mat):
    # 上限 8 なら index 2 の c は答えにできる。
    game = QuizGame(
        words,
        mat,
        seed_problems=[("a", "b")],
        rng=random.Random(0),
        min_similarity=0.0,
        hub_limit=8,
        common_limit=8,
        top_word_limit=8,
        min_answer_rank=0,
        answer_max_rank=8,
        exclude_ascii=False,
        kanji2_only=False,
    )
    game.new_problem(1)
    terms = {tuple(sorted(game.new_problem(1).terms)) for _ in range(10)}
    assert ("a", "b") in terms


@pytest.fixture
def alt_quiz() -> QuizGame:
    # 上院 + 下院 の向き（=両院）からは外れるが、上院の近傍にある上級だけを受理したい。
    words = ["上院", "下院", "両院", "上級", "上層"]
    mat = normalise(
        [
            [1.0, 0.0, 0.0],          # 上院
            [0.0, 1.0, 0.0],          # 下院
            [0.707, 0.707, 0.0],      # 両院（答え）
            [0.45, 0.3, 0.84],        # 上級: 上院と 0.45、式と 0.53
            [0.45, 0.0, 0.893],       # 上層: 上院と 0.45、式と 0.32
        ]
    )
    return QuizGame(
        words,
        mat,
        seed_problems=[("上院", "下院")],
        rng=random.Random(0),
        min_similarity=0.0,
        accept_margin=0.12,
        hub_limit=5,
        common_limit=5,
        top_word_limit=5,
        min_answer_rank=0,
        exclude_ascii=False,
        kanji2_only=False,
    )


def test_neighbour_answer_is_accepted(alt_quiz):
    problem = alt_quiz.new_problem(1)
    assert problem.top_word == "両院"
    # 上級は式のベクトルには 0.53 しか届かないが、上院の近傍にはある。
    assert alt_quiz.evaluate(1, "上層").correct is False
    assert alt_quiz.evaluate(1, "上級").correct is True


def test_neighbour_accept_can_be_disabled(alt_quiz):
    alt_quiz.alt_neighbour_k = 0
    alt_quiz.new_problem(1)
    assert alt_quiz.evaluate(1, "上級").correct is False


def test_state_file_keeps_recent_across_restarts(words, mat, tmp_path):
    state = tmp_path / "state.json"
    options = dict(
        seed_problems=[("a", "b"), ("x", "y")],
        rng=random.Random(0),
        hub_limit=1,
        common_limit=1,
        top_word_limit=8,
        exclude_ascii=False,
        kanji2_only=False,
        state_path=state,
    )
    first_game = QuizGame(words, mat, **options)
    first = first_game.new_problem(7)
    assert first.terms == ("a", "b")

    # 再起動しても最近の式と問番号が残り、同じ式から始まらない。
    second_game = QuizGame(words, mat, **options)
    second = second_game.new_problem(7)
    assert second.number == 2
    assert second.terms != first.terms


def test_state_file_can_be_omitted(words, mat):
    game = QuizGame(
        words,
        mat,
        seed_problems=[("a", "b")],
        rng=random.Random(0),
        hub_limit=1,
        common_limit=1,
        top_word_limit=8,
        exclude_ascii=False,
        kanji2_only=False,
    )
    assert game.new_problem(1).terms == ("a", "b")


def test_multiple_choice_problem_builds_four_unique_choices(quiz):
    problem = quiz.new_problem(1, multiple_choice=True)
    assert problem.is_multiple_choice is True
    assert len(problem.choices) == 4
    assert len(set(problem.choices)) == 4
    assert problem.top_word in problem.choices
    assert problem.terms[0] not in problem.choices
    assert problem.terms[1] not in problem.choices
    # near は正解ライン以上（0.95 >= 0.88）なのでダミーに選ばれない。
    assert "near" not in problem.choices


def test_multiple_choice_blocks_failed_user_but_allows_others(quiz):
    problem = quiz.new_problem(1, multiple_choice=True)
    wrong = next(c for c in problem.choices if c != problem.top_word)

    miss = quiz.evaluate_choice(1, 100, wrong)
    assert miss.correct is False
    assert miss.answer == wrong
    assert problem.solved is False

    # 外した本人は同じ問題にもう答えられない。
    with pytest.raises(AlreadyFailedError):
        quiz.evaluate_choice(1, 100, problem.top_word)

    # 別のユーザーならそのまま挑戦して正解できる。
    hit = quiz.evaluate_choice(1, 200, problem.top_word)
    assert hit.correct is True
    assert hit.answer == problem.top_word
    assert problem.solved is True

    # 正解後は誰も答えられない。
    with pytest.raises(AlreadySolvedError):
        quiz.evaluate_choice(1, 300, problem.top_word)


def test_evaluate_choice_rejects_free_problem_and_unknown_choice(quiz):
    quiz.new_problem(1)
    with pytest.raises(QuizError):
        quiz.evaluate_choice(1, 100, "c")

    quiz.new_problem(1, multiple_choice=True)
    with pytest.raises(QuizError):
        quiz.evaluate_choice(1, 100, "a")
