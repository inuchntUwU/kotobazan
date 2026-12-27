from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import discord
from discord.ext import commands
from dotenv import load_dotenv

from .config import load_config
from .help_text import HELP_TEXT
from .model import load_model
from .quiz import (
    AlreadyFailedError,
    AlreadySolvedError,
    AnswerOutcome,
    NoActiveProblemError,
    QuizError,
    QuizGame,
    is_kanji2_word,
)

log = logging.getLogger("kotobazan")

QUIZ_MODE_FREE = "free"
QUIZ_MODE_CHOICE = "choice"
CHOICE_VIEW_TIMEOUT = 600.0  # 4択ボタンの有効期限（秒）

# /quiz のあと、そのチャンネルの人の発言を何件まで答えとして拾うか。
MESSAGE_WINDOW = 20
# チャンネルへの投稿は、返信せずリアクションだけで知らせる（会話を流さないため）。
REACT_CORRECT = "🎉"
REACT_NEAR = "😯"
REACT_MISS = "💦"
NEAR_MARGIN = 0.15  # 正解ラインからこの差までを「おしい」とする


def format_problem(problem) -> str:
    if getattr(problem, "is_multiple_choice", False):
        return (
            f"🧩 **第{problem.number}問（4択）**\n"
            f"**{problem.display} = ?**\n"
            "下のボタンから答えを選んでね（1人1回まで）。"
        )
    return (
        f"🧩 **第{problem.number}問**\n"
        f"**{problem.display} = ?**\n"
        "答えは漢字2文字の熟語を、そのままチャンネルに送ってね。"
    )


def format_choice_solved(
    problem,
    outcome: AnswerOutcome,
    alternatives: list[str],
    winner_mention: str | None = None,
) -> str:
    prefix = f"{winner_mention} " if winner_mention else ""
    lines = [
        f"🎉 {prefix}**正解！** 「{outcome.answer}」（似ている度 {outcome.similarity * 100:.1f}%）",
    ]
    if alternatives:
        lines.append("ほかの近いことば: " + " / ".join(alternatives))
    lines.append("つぎは `/quiz` で新しい問題！")
    return "\n".join(lines)


def format_solved(problem, outcome: AnswerOutcome, alternatives: list[str]) -> str:
    lines = [
        f"🎉 **正解！** 「{outcome.answer}」（似ている度 {outcome.similarity * 100:.1f}%）",
        f"いちばん近いことば: **{problem.top_word}**",
    ]
    if alternatives:
        lines.append("ほかの正解: " + " / ".join(alternatives))
    lines.append("つぎは `/quiz` で新しい問題！")
    return "\n".join(lines)


def format_reveal(problem, alternatives: list[str]) -> str:
    """答えを見るコマンドの返事。"""
    lines = [
        f"🔍 **第{problem.number}問の答え**",
        f"いちばん近いことば: **{problem.top_word}**",
    ]
    if alternatives:
        lines.append("ほかの正解: " + " / ".join(alternatives))
    lines.append("つぎは `/quiz` で新しい問題！")
    return "\n".join(lines)


class ChoiceButton(discord.ui.Button["ChoiceQuizView"]):
    def __init__(self, choice: str) -> None:
        super().__init__(label=choice, style=discord.ButtonStyle.primary)
        self.choice = choice

    async def callback(self, interaction: discord.Interaction) -> None:
        if self.view is None:
            return
        await handle_choice_click(interaction, self.view.quiz, self.view, self.choice)


class ChoiceQuizView(discord.ui.View):
    """4択問題のボタン UI。誰かが正解するか終了するとボタンを無効化する。"""

    def __init__(
        self,
        quiz: QuizGame,
        guild_id: int,
        problem,
        *,
        timeout: float | None = CHOICE_VIEW_TIMEOUT,
    ) -> None:
        super().__init__(timeout=timeout)
        self.quiz = quiz
        self.guild_id = guild_id
        self.problem_number = problem.number
        self.correct_word = problem.top_word
        self.message: object | None = None
        for choice in problem.choices:
            self.add_item(ChoiceButton(choice))

    def disable_all(self, *, reveal_answer: bool = False) -> None:
        for item in self.children:
            if isinstance(item, ChoiceButton):
                item.disabled = True
                if reveal_answer and item.choice == self.correct_word:
                    item.style = discord.ButtonStyle.success
                else:
                    item.style = discord.ButtonStyle.secondary

    async def close_message(self, *, reveal_answer: bool = False) -> None:
        self.disable_all(reveal_answer=reveal_answer)
        self.stop()
        if self.message is not None and hasattr(self.message, "edit"):
            try:
                await self.message.edit(view=self)
            except Exception:
                log.debug("4択ボタンの無効化に失敗しました", exc_info=True)

    async def on_timeout(self) -> None:
        await self.close_message(reveal_answer=False)


async def handle_choice_click(
    interaction: discord.Interaction,
    quiz: QuizGame,
    view: ChoiceQuizView,
    choice: str,
) -> bool:
    """4択ボタンが押されたときの処理。正解で終了したら True。"""
    current = quiz.current_problem(view.guild_id)
    if current is None or current.number != view.problem_number or current.solved:
        reveal = bool(
            current is not None
            and current.number == view.problem_number
            and current.solved
        )
        view.disable_all(reveal_answer=reveal)
        view.stop()
        await interaction.response.edit_message(view=view)
        await interaction.followup.send(
            "この問題はもう終わっているよ。`/quiz` で新しい問題を出してね。",
            ephemeral=True,
        )
        return False

    try:
        outcome = quiz.evaluate_choice(view.guild_id, interaction.user.id, choice)
    except AlreadyFailedError as exc:
        await interaction.response.send_message(str(exc), ephemeral=True)
        return False
    except (AlreadySolvedError, NoActiveProblemError) as exc:
        view.disable_all(reveal_answer=isinstance(exc, AlreadySolvedError))
        view.stop()
        await interaction.response.edit_message(view=view)
        await interaction.followup.send(str(exc), ephemeral=True)
        return False
    except QuizError as exc:
        await interaction.response.send_message(str(exc), ephemeral=True)
        return False
    except Exception:
        log.exception("4択の判定に失敗しました")
        await interaction.response.send_message(
            "判定に失敗しました。もう一度試してね。", ephemeral=True
        )
        return False

    if outcome.correct:
        view.disable_all(reveal_answer=True)
        view.stop()
        await interaction.response.edit_message(view=view)
        alternatives = quiz.alternatives(view.guild_id, limit=4)
        mention = getattr(interaction.user, "mention", None)
        await interaction.followup.send(
            format_choice_solved(current, outcome, alternatives, winner_mention=mention)
        )
        return True

    await interaction.response.send_message(
        f"💦 ざんねん！ 「{outcome.answer}」はハズレだよ"
        f"（似ている度 {outcome.similarity * 100:.1f}%）。\n"
        "この問題はもう答えられないよ。",
        ephemeral=True,
    )
    return False


async def handle_quiz(
    interaction: discord.Interaction,
    quiz: QuizGame,
    *,
    mode: str = QUIZ_MODE_FREE,
    active_views: dict[int, ChoiceQuizView] | None = None,
) -> object | None:
    """問題を出す。出せたら投稿したメッセージを返す（発言を拾う窓を開くため）。"""
    if interaction.guild is None:
        await interaction.response.send_message(
            "サーバー内のチャンネルで使ってください。", ephemeral=True
        )
        return None

    multiple_choice = mode == QUIZ_MODE_CHOICE

    # 問題の生成はモデルの行列積を含むので、別スレッドに逃がす。
    await interaction.response.defer()
    try:
        problem = await asyncio.to_thread(
            quiz.new_problem, interaction.guild.id, multiple_choice=multiple_choice
        )
    except QuizError as exc:
        await interaction.followup.send(str(exc), ephemeral=True)
        return None
    except Exception:
        log.exception("問題の生成に失敗しました")
        await interaction.followup.send(
            "問題を作れませんでした。もう一度試してね。", ephemeral=True
        )
        return None

    if active_views is not None:
        old_view = active_views.pop(interaction.guild.id, None)
        if old_view is not None:
            await old_view.close_message(reveal_answer=False)

    if multiple_choice:
        view = ChoiceQuizView(quiz, interaction.guild.id, problem)
        message = await interaction.followup.send(format_problem(problem), view=view)
        view.message = message
        if active_views is not None:
            active_views[interaction.guild.id] = view
        return message

    return await interaction.followup.send(format_problem(problem))


async def handle_reveal(
    interaction: discord.Interaction,
    quiz: QuizGame,
    *,
    active_views: dict[int, ChoiceQuizView] | None = None,
) -> bool:
    """いまの問題の答えを見せる。開けたら True。"""
    if interaction.guild is None:
        await interaction.response.send_message(
            "サーバー内のチャンネルで使ってください。", ephemeral=True
        )
        return False

    try:
        problem = quiz.reveal(interaction.guild.id)
    except NoActiveProblemError as exc:
        await interaction.response.send_message(str(exc), ephemeral=True)
        return False
    except QuizError as exc:
        await interaction.response.send_message(str(exc), ephemeral=True)
        return False
    except Exception:
        log.exception("答えの表示に失敗しました")
        await interaction.response.send_message(
            "答えを出せませんでした。もう一度試してね。", ephemeral=True
        )
        return False

    if active_views is not None:
        old_view = active_views.pop(interaction.guild.id, None)
        if old_view is not None:
            await old_view.close_message(reveal_answer=True)

    alternatives = quiz.alternatives(interaction.guild.id, limit=4)
    await interaction.response.send_message(format_reveal(problem, alternatives))
    return True


async def send_help(interaction: discord.Interaction) -> None:
    """あそびかたを本人にだけ返す（チャンネルを流さない）。"""
    await interaction.response.send_message(HELP_TEXT, ephemeral=True)


@dataclass
class QuizWindow:
    """そのチャンネルで、あと何件の発言を答えとして拾うか。"""

    guild_id: int
    quiz_message_id: int
    remaining: int = MESSAGE_WINDOW


async def handle_channel_answer(message, quiz: QuizGame, window: QuizWindow) -> bool:
    """チャンネルへの投稿を 1 件処理する。窓を閉じるとき True を返す。

    人の発言はどれも窓を 1 つ消費するが、判定するのは漢字 2 文字の熟語だけ。
    """
    window.remaining -= 1
    close = window.remaining <= 0

    text = (message.content or "").strip()
    if not is_kanji2_word(text):
        return close

    try:
        outcome = quiz.evaluate(window.guild_id, text)
    except AlreadySolvedError:
        return True
    except QuizError:
        # 辞書にない語・式のことばそのものなど。返信せずリアクションだけ。
        await message.add_reaction(REACT_MISS)
        return close
    except Exception:
        log.exception("投稿の判定に失敗しました")
        return close

    if outcome.correct:
        await message.add_reaction(REACT_CORRECT)
        problem = quiz.current_problem(window.guild_id)
        if problem is not None:
            alternatives = quiz.alternatives(window.guild_id, limit=4)
            await message.reply(
                format_solved(problem, outcome, alternatives), mention_author=False
            )
        return True

    if outcome.similarity >= outcome.accept_similarity - NEAR_MARGIN:
        await message.add_reaction(REACT_NEAR)
    else:
        await message.add_reaction(REACT_MISS)
    return close


class KotobazanBot(commands.Bot):
    def __init__(
        self,
        quiz: QuizGame,
        *,
        dev_guild_id: int | None = None,
    ) -> None:
        intents = discord.Intents.default()
        intents.message_content = True  # チャンネルへの投稿を答えとして読むため
        super().__init__(
            command_prefix=commands.when_mentioned,
            intents=intents,
        )
        self.quiz = quiz
        self.dev_guild_id = dev_guild_id
        self._windows: dict[int, QuizWindow] = {}
        self._choice_views: dict[int, ChoiceQuizView] = {}

        @self.tree.command(
            name="quiz",
            description="ことば算の問題を出します。",
        )
        @discord.app_commands.describe(mode="遊び方（省略すると自由入力）")
        @discord.app_commands.choices(
            mode=[
                discord.app_commands.Choice(name="自由入力", value=QUIZ_MODE_FREE),
                discord.app_commands.Choice(name="4択", value=QUIZ_MODE_CHOICE),
            ]
        )
        async def quiz_command(
            interaction: discord.Interaction,
            mode: str = QUIZ_MODE_FREE,
        ) -> None:
            message = await handle_quiz(
                interaction, quiz, mode=mode, active_views=self._choice_views
            )
            if message is not None and interaction.channel is not None:
                if mode == QUIZ_MODE_CHOICE:
                    self._windows.pop(interaction.channel.id, None)
                else:
                    self._windows[interaction.channel.id] = QuizWindow(
                        guild_id=interaction.guild.id,
                        quiz_message_id=message.id,
                    )

        @self.tree.command(
            name="answer",
            description="いまの問題の答えを見ます（降参）。",
        )
        async def answer_command(interaction: discord.Interaction) -> None:
            if await handle_reveal(interaction, quiz, active_views=self._choice_views):
                self._windows.pop(interaction.channel.id, None)

        @self.tree.command(
            name="help",
            description="ことば算のあそびかたを表示します。",
        )
        async def help_command(interaction: discord.Interaction) -> None:
            await send_help(interaction)

    async def setup_hook(self) -> None:
        if self.dev_guild_id is not None:
            # 開発用: ギルド登録を先に作り、グローバル側は空にする（二重表示の防止）。
            guild = discord.Object(id=self.dev_guild_id)
            self.tree.copy_global_to(guild=guild)
            await self.tree.sync(guild=guild)
            self.tree.clear_commands(guild=None)
            await self.tree.sync()
            log.info("スラッシュコマンドをギルド %s に登録しました", self.dev_guild_id)
        else:
            await self.tree.sync()
            log.info("スラッシュコマンドをグローバルに登録しました")

    async def on_ready(self) -> None:
        log.info("ログインしました: %s (guilds=%d)", self.user, len(self.guilds))
        for guild in self.guilds:
            log.info("参加サーバー: %s (id=%d)", guild.name, guild.id)

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or message.guild is None:
            return
        window = self._windows.get(message.channel.id)
        if window is None or message.id <= window.quiz_message_id:
            return
        if window.guild_id != message.guild.id:
            return
        if await handle_channel_answer(message, self.quiz, window):
            self._windows.pop(message.channel.id, None)


def current_rss_mb() -> float | None:
    """このプロセスの RSS（MB）。Linux の /proc を読むだけ。"""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = load_config()
    log.info("設定: %s", cfg.source)
    log.info("モデル: %s", cfg.model.dir)

    started = time.perf_counter()
    words, mat = load_model(cfg.model.dir)
    elapsed = time.perf_counter() - started
    rss = current_rss_mb()
    log.info(
        "モデル読み込み: %d 語 / %d 次元 / %.2f 秒%s",
        len(words),
        mat.shape[1],
        elapsed,
        f" / RSS {rss:.0f} MB" if rss is not None else "",
    )

    operators = tuple(
        op for op in os.environ.get("QUIZ_OPERATORS", "+-") if op in "+-"
    ) or ("+",)
    # 出題の重複防止のため、最近の式と問番号をファイルに残す。
    state_path = Path(os.environ.get("QUIZ_STATE_PATH", "data/quiz_state.json"))
    quiz = QuizGame(words, mat, operators=operators, state_path=state_path)
    log.info(
        "クイズ設定: 演算子 %s / 似ている度の下限 %.2f / 上限からの許容幅 %.2f",
        "".join(operators),
        quiz.min_similarity,
        quiz.accept_margin,
    )
    log.info("出題の状態: %s", state_path)

    token = os.environ.get("DISCORD_TOKEN", "").strip()
    if not token:
        raise SystemExit(
            "環境変数 DISCORD_TOKEN が設定されていません。"
            " .env.example を .env にコピーしてトークンを入れてください。"
        )

    dev_guild_raw = os.environ.get("DEV_GUILD_ID", "").strip()
    dev_guild_id = int(dev_guild_raw) if dev_guild_raw else None

    bot = KotobazanBot(quiz, dev_guild_id=dev_guild_id)
    try:
        bot.run(token, log_handler=None)
    except discord.PrivilegedIntentsRequired:
        log.error(
            "MESSAGE CONTENT INTENT が無効です。Discord の開発者ポータルで"
            " Bot → Privileged Gateway Intents → MESSAGE CONTENT INTENT を ON に"
            " してから起動してください（チャンネルへの投稿を読むのに必要）。"
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
