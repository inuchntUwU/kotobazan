import random

import pytest

from kotobazan.expression import ExpressionError
from kotobazan.game import (
    GameError,
    KotobazanGame,
    TopicWordError,
    UnknownWordsError,
)


def test_word_is_looked_up_in_model(tiny_game):
    prepared = tiny_game.validate(1, "syn - x")
    assert prepared.display == "syn - x"
    assert [t.word for t in prepared.terms] == ["syn", "x"]


def test_unknown_word_is_reported(tiny_game):
    with pytest.raises(UnknownWordsError) as excinfo:
        tiny_game.validate(1, "syn + 未知語")
    message = str(excinfo.value)
    assert "未知語" in message
    assert "syn" not in message


def test_all_unknown_words_are_listed_once(tiny_game):
    with pytest.raises(UnknownWordsError) as excinfo:
        tiny_game.validate(1, "未知1 + 未知2 + 未知1")
    assert excinfo.value.words == ["未知1", "未知2"]


def test_topic_word_cannot_be_used(tiny_game):
    tiny_game._topics[1] = "topic"
    with pytest.raises(TopicWordError) as excinfo:
        tiny_game.validate(1, "topic + syn")
    # メッセージから「それがお題」と分からないようにしている
    assert "topic" not in str(excinfo.value)


def test_parse_error_is_expression_error(tiny_game):
    with pytest.raises(ExpressionError):
        tiny_game.validate(1, "syn +")


def test_topic_is_kept_per_guild(tiny_game):
    topic_a = tiny_game.topic_for(1)
    topic_b = tiny_game.topic_for(2)
    assert tiny_game.topic_for(1) == topic_a
    assert tiny_game.topic_for(2) == topic_b


def test_correct_guess_reveals_and_replaces_topic(tiny_game):
    tiny_game._topics[1] = "topic"
    prepared = tiny_game.validate(1, "syn")
    outcome = tiny_game.evaluate(1, prepared)

    assert outcome.solved is True
    assert outcome.revealed_topic == "topic"
    assert outcome.rank == 1
    assert outcome.score == 100.0
    # お題は別の単語に更新される
    assert tiny_game.topic_for(1) != "topic"


def test_wrong_guess_keeps_topic(tiny_words, tiny_mat):
    # しきい値 1 では rank 3 は不正解。お題は変わらない。
    game = KotobazanGame(
        tiny_words, tiny_mat, ["topic", "other"], threshold=1, rng=random.Random(0)
    )
    game._topics[1] = "other"
    prepared = game.validate(1, "syn")
    outcome = game.evaluate(1, prepared)

    assert outcome.solved is False
    assert outcome.revealed_topic is None
    assert game.topic_for(1) == "other"


def test_solving_one_guild_does_not_touch_another(tiny_game):
    tiny_game._topics[1] = "topic"
    tiny_game._topics[2] = "other"

    outcome = tiny_game.evaluate(1, tiny_game.validate(1, "syn"))
    assert outcome.solved is True
    assert tiny_game.topic_for(2) == "other"


def test_threshold_is_configurable(tiny_words, tiny_mat):
    game = KotobazanGame(
        tiny_words, tiny_mat, ["topic"], threshold=1, rng=random.Random(0)
    )
    game._topics[1] = "topic"
    outcome = game.evaluate(1, game.validate(1, "syn"))
    assert outcome.solved is True


def test_single_topic_is_kept_after_solve(tiny_words, tiny_mat):
    game = KotobazanGame(tiny_words, tiny_mat, ["topic"], rng=random.Random(0))
    game._topics[1] = "topic"
    game.evaluate(1, game.validate(1, "syn"))
    assert game.topic_for(1) == "topic"


def test_topics_missing_from_vocab_are_dropped(tiny_words, tiny_mat, caplog):
    with caplog.at_level("WARNING"):
        game = KotobazanGame(
            tiny_words, tiny_mat, ["topic", "辞書に無い語"], rng=random.Random(0)
        )
    assert game.topics == ["topic"]
    assert "辞書に無いお題" in caplog.text


def test_no_valid_topic_is_an_error(tiny_words, tiny_mat):
    with pytest.raises(ValueError, match="語彙内"):
        KotobazanGame(tiny_words, tiny_mat, ["辞書に無い語"])


def test_vocab_limit_must_allow_scoring(tiny_words, tiny_mat):
    with pytest.raises(ValueError, match="語彙数"):
        KotobazanGame(tiny_words, tiny_mat, ["topic"], vocab_limit=1)


def test_game_error_is_catchable(tiny_game):
    with pytest.raises(GameError):
        tiny_game.validate(1, "syn + 未知")
