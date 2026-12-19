from __future__ import annotations

import asyncio
import logging
import os
import time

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
)

log = logging.getLogger("kotobazan")


def format_problem(problem) -> str:
    a, b = problem.terms
    return (
        f"🧩 **第{problem.number}問**\n"
        f"**{a} + {b} = ?**\n"
        "`/answer kotoba:ことば` で答えてね。"
        "「ドナルド・トランプ」のような組み合わせもOK。"
    )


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
) -> None:
    if interaction.guild is None:
        await interaction.response.send_message(
            "サーバー内のチャンネルで使ってください。", ephemeral=True
        )
        return

    # 問題の生成はモデルの行列積を含むので、別スレッドに逃がす。
    await interaction.response.defer()
    try:
        problem = await asyncio.to_thread(quiz.new_problem, interaction.guild.id)
    except QuizError as exc:
        await interaction.followup.send(str(exc), ephemeral=True)
        return
    except Exception:
        log.exception("問題の生成に失敗しました")
        await interaction.followup.send(
            "問題を作れませんでした。もう一度試してね。", ephemeral=True
        )
        return

    await interaction.followup.send(format_problem(problem))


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


class KotobazanBot(commands.Bot):
    def __init__(
        self,
        quiz: QuizGame,
        *,
        dev_guild_id: int | None = None,
    ) -> None:
        super().__init__(
            command_prefix=commands.when_mentioned,
            intents=discord.Intents.default(),
        )
        self.quiz = quiz
        self.dev_guild_id = dev_guild_id

        @self.tree.command(
            name="quiz",
            description="ことば算の問題を出します。",
        )
        async def quiz_command(interaction: discord.Interaction) -> None:
            await handle_quiz(interaction, quiz)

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
    bot.run(token, log_handler=None)


if __name__ == "__main__":
    main()
