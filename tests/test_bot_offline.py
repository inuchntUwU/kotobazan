"""Discord に接続せず、Interaction のダックタイピングで /quiz と /answer を確かめる。"""

import asyncio
import random
from types import SimpleNamespace

import numpy as np

from kotobazan import bot as bot_module
from kotobazan.bot import (
    format_answer,
    format_problem,
    handle_answer,
    handle_quiz,
    send_help,
)
from kotobazan.help_text import HELP_TEXT
from kotobazan.quiz import QuizGame


class FakeResponse:
    def __init__(self) -> None:
        self.deferred = 0
        self.sent: list[tuple[str, bool]] = []

    async def defer(self, **kwargs) -> None:
        self.deferred += 1

    async def send_message(self, content=None, ephemeral=False, **kwargs) -> None:
        self.sent.append((content, ephemeral))


class FakeFollowup:
    def __init__(self) -> None:
        self.sent: list[tuple[str, bool]] = []

    async def send(self, content=None, ephemeral=False, **kwargs) -> None:
        self.sent.append((content, ephemeral))


class FakeInteraction:
    def __init__(self, guild_id: int | None = 1) -> None:
        self.guild = SimpleNamespace(id=guild_id) if guild_id is not None else None
        self.response = FakeResponse()
        self.followup = FakeFollowup()


def make_quiz() -> QuizGame:
    words = ["a", "b", "c", "near", "far", "x", "y", "z"]
    mat = np.asarray(
        [
            [1.0, 0.0, 0.0],    # a
            [1.0, 0.0, 0.0],    # b
            [1.0, 0.0, 0.0],    # c
            [0.95, 0.312, 0.0],  # near
            [0.5, 0.866, 0.0],   # far
            [0.0, 1.0, 0.0],    # x
            [0.0, 0.0, 1.0],    # y
            [0.7, 0.7, 0.0],    # z
        ],
        dtype=np.float32,
    )
    mat = mat / np.linalg.norm(mat, axis=1, keepdims=True)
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


def test_quiz_posts_public_problem_after_defer():
    quiz = make_quiz()
    itx = FakeInteraction()

    asyncio.run(handle_quiz(itx, quiz))

    assert itx.response.deferred == 1
    assert itx.response.sent == []
    assert len(itx.followup.sent) == 1
    content, ephemeral = itx.followup.sent[0]
    assert ephemeral is False
    assert "第1問" in content
    assert "a + b = ?" in content


def test_answer_correct_is_public():
    quiz = make_quiz()
    itx = FakeInteraction()
    asyncio.run(handle_quiz(itx, quiz))

    asyncio.run(handle_answer(itx, "near", quiz))

    assert len(itx.response.sent) == 1
    content, ephemeral = itx.response.sent[0]
    assert ephemeral is False
    assert "正解" in content
    assert "95.0%" in content
    assert "いちばん近いことば: **c**" in content


def test_answer_wrong_is_public():
    quiz = make_quiz()
    itx = FakeInteraction()
    asyncio.run(handle_quiz(itx, quiz))

    asyncio.run(handle_answer(itx, "far", quiz))

    content, ephemeral = itx.response.sent[0]
    assert ephemeral is False
    assert "ざんねん" in content
    assert "50.0%" in content


def test_operand_answer_is_ephemeral():
    quiz = make_quiz()
    itx = FakeInteraction()
    asyncio.run(handle_quiz(itx, quiz))

    asyncio.run(handle_answer(itx, "a", quiz))

    content, ephemeral = itx.response.sent[0]
    assert ephemeral is True
    assert "式に使った" in content


def test_unknown_answer_is_ephemeral():
    quiz = make_quiz()
    itx = FakeInteraction()
    asyncio.run(handle_quiz(itx, quiz))

    asyncio.run(handle_answer(itx, "unknown", quiz))

    content, ephemeral = itx.response.sent[0]
    assert ephemeral is True
    assert "辞書にない" in content


def test_answer_without_problem_is_ephemeral():
    quiz = make_quiz()
    itx = FakeInteraction()

    asyncio.run(handle_answer(itx, "near", quiz))

    content, ephemeral = itx.response.sent[0]
    assert ephemeral is True
    assert "まだ問題がない" in content


def test_dm_is_rejected():
    quiz = make_quiz()
    itx = FakeInteraction(guild_id=None)

    asyncio.run(handle_quiz(itx, quiz))

    assert itx.response.deferred == 0
    content, ephemeral = itx.response.sent[0]
    assert ephemeral is True
    assert "サーバー" in content


def test_quiz_generation_runs_off_thread(monkeypatch):
    quiz = make_quiz()
    itx = FakeInteraction()
    state = {"defer_seen": None, "called": False}

    async def fake_to_thread(func, *args, **kwargs):
        state["defer_seen"] = itx.response.deferred
        state["called"] = True
        return func(*args, **kwargs)

    monkeypatch.setattr(bot_module.asyncio, "to_thread", fake_to_thread)

    asyncio.run(handle_quiz(itx, quiz))

    assert state["called"] is True
    assert state["defer_seen"] == 1
    assert len(itx.followup.sent) == 1


def test_help_is_ephemeral():
    itx = FakeInteraction()
    asyncio.run(send_help(itx))
    assert itx.response.deferred == 0
    assert len(itx.response.sent) == 1
    content, ephemeral = itx.response.sent[0]
    assert content == HELP_TEXT
    assert ephemeral is True


def test_help_text_fits_discord_limit():
    assert 0 < len(HELP_TEXT) <= 2000
    assert "/quiz" in HELP_TEXT
    assert "/answer" in HELP_TEXT
    assert "ドナルド・トランプ" in HELP_TEXT


def test_format_problem_and_answer():
    quiz = make_quiz()
    problem = quiz.new_problem(1)
    assert "第1問" in format_problem(problem)
    assert "a + b = ?" in format_problem(problem)

    outcome = quiz.evaluate(1, "far")
    content = format_answer(outcome)
    assert "ざんねん" in content
    assert "far" in content


def test_command_metadata():
    """コマンド定義は Bot を起動せずに確認できる（オプション名と説明）。"""
    quiz = make_quiz()
    instance = bot_module.KotobazanBot(quiz)

    quiz_command = instance.tree.get_command("quiz")
    assert quiz_command is not None
    assert quiz_command.name == "quiz"
    assert quiz_command.parameters == []

    answer_command = instance.tree.get_command("answer")
    assert answer_command is not None
    assert answer_command.name == "answer"
    assert [p.name for p in answer_command.parameters] == ["kotoba"]

    help_command = instance.tree.get_command("help")
    assert help_command is not None
    assert help_command.name == "help"
    assert help_command.parameters == []

    assert instance.tree.get_command("guess") is None
    # チャンネルへの投稿を答えとして読むので、message_content は必須。
    assert instance.intents.message_content


# --- チャンネルへの投稿を答えとして拾う -------------------------------------


class FakeMessage:
    def __init__(
        self,
        content: str,
        *,
        message_id: int = 10,
        guild_id: int = 1,
        channel_id: int = 2,
        is_bot: bool = False,
    ) -> None:
        self.content = content
        self.id = message_id
        self.author = SimpleNamespace(bot=is_bot)
        self.guild = SimpleNamespace(id=guild_id)
        self.channel = SimpleNamespace(id=channel_id)
        self.reactions: list[str] = []
        self.replies: list[str] = []

    async def add_reaction(self, emoji) -> None:
        self.reactions.append(str(emoji))

    async def reply(self, content, mention_author=False) -> None:
        self.replies.append(content)


def _normalise(vectors) -> np.ndarray:
    mat = np.asarray(vectors, dtype=np.float32)
    return mat / np.linalg.norm(mat, axis=1, keepdims=True)


def make_kanji_quiz() -> QuizGame:
    """漢字2文字だけで作った小さなモデル。学校+教師 → 生徒 が答え。"""
    words = ["学校", "教師", "生徒", "勉強", "試験", "宿題"]
    mat = _normalise(
        [
            [1.0, 0.0, 0.0],    # 学校
            [1.0, 0.0, 0.0],    # 教師
            [1.0, 0.0, 0.0],    # 生徒（答え）
            [0.99, 0.14, 0.0],  # 勉強（これも正解）
            [0.8, 0.6, 0.0],    # 試験（おしい）
            [0.0, 1.0, 0.0],    # 宿題（ざんねん）
        ]
    )
    return QuizGame(
        words,
        mat,
        seed_problems=[("学校", "教師")],
        rng=random.Random(0),
        min_similarity=0.62,
        accept_margin=0.12,
        hub_limit=6,
        common_limit=6,
        top_word_limit=6,
        exclude_ascii=False,
        kanji2_only=False,
    )


def test_channel_post_correct_reacts_and_lists_other_answers():
    quiz = make_kanji_quiz()
    quiz.new_problem(1)
    window = bot_module.QuizWindow(guild_id=1, quiz_message_id=10)
    message = FakeMessage("生徒", message_id=11)

    closed = asyncio.run(bot_module.handle_channel_answer(message, quiz, window))

    assert closed is True
    assert message.reactions == ["🎉"]
    assert len(message.replies) == 1
    assert "正解" in message.replies[0]
    assert "ほかの正解" in message.replies[0]
    assert "勉強" in message.replies[0]


def test_channel_post_near_answer_only_reacts():
    quiz = make_kanji_quiz()
    quiz.new_problem(1)
    window = bot_module.QuizWindow(guild_id=1, quiz_message_id=10)
    message = FakeMessage("試験", message_id=11)

    closed = asyncio.run(bot_module.handle_channel_answer(message, quiz, window))

    assert closed is False
    assert message.reactions == ["😯"]
    assert message.replies == []


def test_channel_post_miss_reacts():
    quiz = make_kanji_quiz()
    quiz.new_problem(1)
    window = bot_module.QuizWindow(guild_id=1, quiz_message_id=10)
    message = FakeMessage("宿題", message_id=11)

    asyncio.run(bot_module.handle_channel_answer(message, quiz, window))

    assert message.reactions == ["💦"]
    assert message.replies == []


def test_channel_post_unknown_word_reacts_miss():
    quiz = make_kanji_quiz()
    quiz.new_problem(1)
    window = bot_module.QuizWindow(guild_id=1, quiz_message_id=10)
    message = FakeMessage("未知", message_id=11)

    asyncio.run(bot_module.handle_channel_answer(message, quiz, window))

    assert message.reactions == ["💦"]


def test_channel_post_other_text_is_ignored_but_counts():
    quiz = make_kanji_quiz()
    quiz.new_problem(1)
    window = bot_module.QuizWindow(guild_id=1, quiz_message_id=10)
    message = FakeMessage("これから昼ごはん", message_id=11)

    closed = asyncio.run(bot_module.handle_channel_answer(message, quiz, window))

    assert closed is False
    assert message.reactions == []
    assert window.remaining == bot_module.MESSAGE_WINDOW - 1


def test_channel_window_closes_after_limit():
    quiz = make_kanji_quiz()
    quiz.new_problem(1)
    window = bot_module.QuizWindow(guild_id=1, quiz_message_id=10, remaining=1)

    closed = asyncio.run(
        bot_module.handle_channel_answer(FakeMessage("はい", message_id=11), quiz, window)
    )

    assert closed is True
