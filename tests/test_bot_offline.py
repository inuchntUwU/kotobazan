"""Discord に接続せず、Interaction のダックタイピングで /quiz と /answer を確かめる。"""

import asyncio
import random
from types import SimpleNamespace

import numpy as np

from kotobazan import bot as bot_module
from kotobazan.bot import (
    QUIZ_MODE_CHOICE,
    QUIZ_MODE_FREE,
    ChoiceButton,
    ChoiceQuizView,
    format_problem,
    format_reveal,
    handle_choice_click,
    handle_quiz,
    handle_reveal,
    send_help,
)
from kotobazan.help_text import HELP_TEXT
from kotobazan.quiz import QuizGame


class FakeResponse:
    def __init__(self) -> None:
        self.deferred = 0
        self.sent: list[tuple[str, bool]] = []
        self.edited_views: list[object] = []

    async def defer(self, **kwargs) -> None:
        self.deferred += 1

    async def send_message(self, content=None, ephemeral=False, **kwargs) -> None:
        self.sent.append((content, ephemeral))

    async def edit_message(self, *, view=None, **kwargs) -> None:
        self.edited_views.append(view)


class FakeSentMessage:
    def __init__(self, message_id: int = 100) -> None:
        self.id = message_id
        self.edited_views: list[object] = []

    async def edit(self, *, view=None, **kwargs) -> None:
        self.edited_views.append(view)


class FakeFollowup:
    def __init__(self) -> None:
        self.sent: list[tuple[str, bool]] = []
        self.views: list[object] = []

    async def send(self, content=None, ephemeral=False, view=None, **kwargs):
        self.sent.append((content, ephemeral))
        self.views.append(view)
        return FakeSentMessage()


class FakeInteraction:
    def __init__(self, guild_id: int | None = 1, user_id: int = 42) -> None:
        self.guild = SimpleNamespace(id=guild_id) if guild_id is not None else None
        self.user = SimpleNamespace(id=user_id, mention=f"<@{user_id}>")
        self.response = FakeResponse()
        self.followup = FakeFollowup()


def make_quiz(operators: tuple[str, ...] = ("+",)) -> QuizGame:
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
        operators=operators,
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


def test_quiz_posts_subtraction_problem():
    quiz = make_quiz(operators=("-",))
    itx = FakeInteraction()

    asyncio.run(handle_quiz(itx, quiz))

    content, _ = itx.followup.sent[0]
    assert "a - b = ?" in content


def test_reveal_shows_answer():
    quiz = make_quiz()
    itx = FakeInteraction()
    asyncio.run(handle_quiz(itx, quiz))

    opened = asyncio.run(handle_reveal(itx, quiz))

    assert opened is True
    content, ephemeral = itx.response.sent[0]
    assert ephemeral is False
    assert "第1問の答え" in content
    assert "いちばん近いことば: **c**" in content


def test_reveal_closes_the_problem():
    quiz = make_quiz()
    itx = FakeInteraction()
    asyncio.run(handle_quiz(itx, quiz))

    asyncio.run(handle_reveal(itx, quiz))

    # 答えを開いたら、もう投稿では答えられない（投稿用の窓も閉じる）。
    from kotobazan.quiz import AlreadySolvedError

    try:
        quiz.evaluate(1, "near")
    except AlreadySolvedError:
        pass
    else:  # pragma: no cover - 起きたら失敗
        raise AssertionError("答えを開いたのに判定が通ってしまった")


def test_reveal_without_problem_is_ephemeral():
    quiz = make_quiz()
    itx = FakeInteraction()

    opened = asyncio.run(handle_reveal(itx, quiz))

    assert opened is False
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
    assert "漢字2文字" in HELP_TEXT
    assert "引き算" in HELP_TEXT


def test_format_problem_and_answer():
    quiz = make_quiz()
    problem = quiz.new_problem(1)
    assert "第1問" in format_problem(problem)
    assert "a + b = ?" in format_problem(problem)

    quiz.reveal(1)
    content = format_reveal(problem, quiz.alternatives(1))
    assert "第1問の答え" in content
    assert "いちばん近いことば: **c**" in content


def test_command_metadata():
    """コマンド定義は Bot を起動せずに確認できる（オプション名と説明）。"""
    quiz = make_quiz()
    instance = bot_module.KotobazanBot(quiz)

    quiz_command = instance.tree.get_command("quiz")
    assert quiz_command is not None
    assert quiz_command.name == "quiz"
    assert [p.name for p in quiz_command.parameters] == ["mode"]
    mode_param = quiz_command.parameters[0]
    assert mode_param.default == QUIZ_MODE_FREE
    assert [(c.name, c.value) for c in mode_param.choices] == [
        ("自由入力", QUIZ_MODE_FREE),
        ("4択", QUIZ_MODE_CHOICE),
    ]

    answer_command = instance.tree.get_command("answer")
    assert answer_command is not None
    assert answer_command.name == "answer"
    assert answer_command.parameters == []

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


# --- 4択モード --------------------------------------------------------------


def test_quiz_choice_mode_posts_view_with_four_buttons():
    quiz = make_quiz()
    itx = FakeInteraction()
    views: dict[int, ChoiceQuizView] = {}

    async def run():
        await handle_quiz(itx, quiz, mode=QUIZ_MODE_CHOICE, active_views=views)

    asyncio.run(run())

    content, ephemeral = itx.followup.sent[0]
    assert ephemeral is False
    assert "第1問（4択）" in content
    assert "a + b = ?" in content
    view = itx.followup.views[0]
    assert isinstance(view, ChoiceQuizView)
    buttons = [c for c in view.children if isinstance(c, ChoiceButton)]
    assert len(buttons) == 4
    assert 1 in views


def test_choice_click_flow_miss_retry_block_and_other_user_wins():
    quiz = make_quiz()
    views: dict[int, ChoiceQuizView] = {}

    async def run():
        itx = FakeInteraction(user_id=1)
        await handle_quiz(itx, quiz, mode=QUIZ_MODE_CHOICE, active_views=views)
        view = views[1]
        problem = quiz.current_problem(1)
        wrong = next(c for c in problem.choices if c != problem.top_word)

        # ユーザー 10 がハズレを押す → 本人だけに通知、ボタンはまだ有効。
        miss_itx = FakeInteraction(user_id=10)
        solved = await handle_choice_click(miss_itx, quiz, view, wrong)
        assert solved is False
        assert len(miss_itx.response.sent) == 1
        assert miss_itx.response.sent[0][1] is True
        assert "ハズレ" in miss_itx.response.sent[0][0]
        assert all(not c.disabled for c in view.children)

        # 同じユーザー 10 がもう一度押す → 拒否される。
        retry_itx = FakeInteraction(user_id=10)
        solved = await handle_choice_click(retry_itx, quiz, view, problem.top_word)
        assert solved is False
        assert retry_itx.response.sent[0][1] is True
        assert "もう外してしまった" in retry_itx.response.sent[0][0]

        # 別のユーザー 20 が正解を押す → ボタン無効化＆公開で正解発表。
        win_itx = FakeInteraction(user_id=20)
        solved = await handle_choice_click(win_itx, quiz, view, problem.top_word)
        assert solved is True
        assert len(win_itx.response.edited_views) == 1
        assert all(c.disabled for c in view.children)
        assert len(win_itx.followup.sent) == 1
        msg, ephemeral = win_itx.followup.sent[0]
        assert ephemeral is False
        assert "<@20>" in msg
        assert "正解" in msg

    asyncio.run(run())


def test_reveal_closes_active_choice_view():
    quiz = make_quiz()
    views: dict[int, ChoiceQuizView] = {}

    async def run():
        itx = FakeInteraction()
        await handle_quiz(itx, quiz, mode=QUIZ_MODE_CHOICE, active_views=views)
        view = views[1]
        reveal_itx = FakeInteraction()
        opened = await handle_reveal(reveal_itx, quiz, active_views=views)
        assert opened is True
        assert 1 not in views
        assert all(c.disabled for c in view.children)
        assert len(view.message.edited_views) == 1

    asyncio.run(run())
