from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass

import discord
from discord import app_commands
from discord.ext import commands
from dotenv import load_dotenv

from .config import load_config
from .help_text import HELP_TEXT
from .model import load_model
from .quiz import (
    AlreadySolvedError,
    AnswerFormatError,
    AnswerOutcome,
    NoActiveProblemError,
    OperandAnswerError,
    QuizError,
    QuizGame,
    UnknownAnswerWordsError,
    is_kanji2_word,
)

log = logging.getLogger("kotobazan")

# /quiz のあと、そのチャンネルの人の発言を何件まで答えとして拾うか。
MESSAGE_WINDOW = 20
# チャンネルへの投稿は、返信せずリアクションだけで知らせる（会話を流さないため）。
REACT_CORRECT = "🎉"
REACT_NEAR = "😯"
REACT_MISS = "💦"
NEAR_MARGIN = 0.15  # 正解ラインからこの差までを「おしい」とする


def format_problem(problem) -> str:
    a, b = problem.terms
    return (
        f"🧩 **第{problem.number}問**\n"
        f"**{a} + {b} = ?**\n"
        "漢字2文字の熟語をそのまま送るか、`/answer kotoba:ことば` で答えてね。"
    )


def format_solved(problem, outcome: AnswerOutcome, alternatives: list[str]) -> str:
    lines = [
        f"🎉 **正解！** 「{outcome.answer}」（似ている度 {outcome.similarity * 100:.1f}%）",
        f"いちばん近いことば: **{problem.top_word}**",
    ]
    if alternatives:
        lines.append("ほかの正解: " + " / ".join(alternatives))
    lines.append("つぎは `/quiz` で新しい問題！")
    return "\n".join(lines)


def format_answer(outcome: AnswerOutcome) -> str:
    percent = outcome.similarity * 100
    if outcome.correct:
        return (
            f"🎉 **正解！** 似ている度 **{percent:.1f}%**"
            f"（{outcome.attempts}回目）\n"
            f"いちばん近いことば: **{outcome.top_word}**\n"
            "つぎは `/quiz` で新しい問題！"
        )
    if outcome.similarity >= outcome.accept_similarity - 0.05:
        head = "おしい！"
    elif outcome.similarity >= outcome.accept_similarity - 0.15:
        head = "もう一歩！"
    else:
        head = "ざんねん…"
    return (
        f"{head}「{outcome.answer}」の似ている度は **{percent:.1f}%**\n"
        "もう一度 `/answer` で挑戦してみてね。"
    )


async def handle_quiz(
    interaction: discord.Interaction,
    quiz: QuizGame,
) -> object | None:
    """問題を出す。出せたら投稿したメッセージを返す（発言を拾う窓を開くため）。"""
    if interaction.guild is None:
        await interaction.response.send_message(
            "サーバー内のチャンネルで使ってください。", ephemeral=True
        )
        return None

    # 問題の生成はモデルの行列積を含むので、別スレッドに逃がす。
    await interaction.response.defer()
    try:
        problem = await asyncio.to_thread(quiz.new_problem, interaction.guild.id)
    except QuizError as exc:
        await interaction.followup.send(str(exc), ephemeral=True)
        return None
    except Exception:
        log.exception("問題の生成に失敗しました")
        await interaction.followup.send(
            "問題を作れませんでした。もう一度試してね。", ephemeral=True
        )
        return None

    return await interaction.followup.send(format_problem(problem))


async def handle_answer(
    interaction: discord.Interaction,
    answer: str,
    quiz: QuizGame,
) -> None:
    if interaction.guild is None:
        await interaction.response.send_message(
            "サーバー内のチャンネルで使ってください。", ephemeral=True
        )
        return

    try:
        outcome = quiz.evaluate(interaction.guild.id, answer)
    except (
        NoActiveProblemError,
        AlreadySolvedError,
        OperandAnswerError,
        UnknownAnswerWordsError,
        AnswerFormatError,
    ) as exc:
        await interaction.response.send_message(str(exc), ephemeral=True)
        return
    except QuizError as exc:
        await interaction.response.send_message(str(exc), ephemeral=True)
        return
    except Exception:
        log.exception("答えの判定に失敗しました")
        await interaction.response.send_message(
            "判定に失敗しました。もう一度試してね。", ephemeral=True
        )
        return

    await interaction.response.send_message(format_answer(outcome))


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

        @self.tree.command(
            name="quiz",
            description="ことば算の問題を出します。",
        )
        async def quiz_command(interaction: discord.Interaction) -> None:
            message = await handle_quiz(interaction, quiz)
            if message is not None and interaction.channel is not None:
                self._windows[interaction.channel.id] = QuizWindow(
                    guild_id=interaction.guild.id,
                    quiz_message_id=message.id,
                )

        @self.tree.command(
            name="answer",
            description="問題に答えます。",
        )
        @app_commands.describe(kotoba="答えのことば（例: ドナルド・トランプ）")
        async def answer_command(
            interaction: discord.Interaction, kotoba: str
        ) -> None:
            await handle_answer(interaction, kotoba, quiz)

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
        log.info(
            "ログインしました: %s (guilds=%d)", self.user, len(self.guilds)
        )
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

    quiz = QuizGame(words, mat)
    log.info(
        "クイズ設定: 似ている度の下限 %.2f / 上限からの許容幅 %.2f",
        quiz.min_similarity,
        quiz.accept_margin,
    )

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
