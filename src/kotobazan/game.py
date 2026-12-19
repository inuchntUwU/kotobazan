from __future__ import annotations

import logging
import random
import threading

import numpy as np

from .expression import (
    Term,
    build_vector,
    format_expression,
    parse_expression,
)
from .scoring import rank_of_topic

log = logging.getLogger(__name__)


class GameError(Exception):

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class UnknownWordsError(GameError):

    def __init__(self, words: list[str]) -> None:
        self.words = words
        quoted = "、".join(f"「{w}」" for w in words)
        super().__init__(f"辞書にない単語があります: {quoted}")


class TopicWordError(GameError):

    def __init__(self) -> None:
        # メッセージで「それがお題です」と明かさない（推測の手掛かりになるため）。
        super().__init__("その単語は式に使えません。")


class NotInGuildError(GameError):

    def __init__(self) -> None:
        super().__init__("サーバー内のチャンネルで使ってください。")


class PreparedGuess:
    
    __slots__ = ("display", "terms", "topic")

    def __init__(self, terms: list[Term], display: str, topic: str) -> None:
        self.terms = terms
        self.display = display
        self.topic = topic


class GuessOutcome:
    __slots__ = ("display", "rank", "revealed_topic", "score", "solved")

    def __init__(
        self,
        display: str,
        score: float,
        rank: int,
        solved: bool,
        revealed_topic: str | None,
    ) -> None:
        self.display = display
        self.score = score
        self.rank = rank
        self.solved = solved
        self.revealed_topic = revealed_topic


class KotobazanGame:
    def __init__(
        self,
        words: list[str],
        mat: np.ndarray,
        topics: list[str],
        *,
        threshold: int = 3,
        vocab_limit: int | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.words = list(words)
        self.mat = mat
        self.word_index = {word: i for i, word in enumerate(self.words)}
        self.threshold = int(threshold)
        self.vocab_limit = int(vocab_limit) if vocab_limit is not None else len(self.words)
        if self.vocab_limit < 2:
            raise ValueError("語彙数が 2 未満では一致率を計算できません。")
        self._rng = rng or random.Random()

        valid = [t for t in topics if t in self.word_index]
        missing = [t for t in topics if t not in self.word_index]
        if missing:
            # お題リストはモデルより長生きする想定なので、辞書に無い語は捨てる。
            log.warning("辞書に無いお題を %d 件除外しました: %s", len(missing), missing[:10])
        if not valid:
            raise ValueError("お題リストにモデルの語彙内の単語が 1 つもありません。")
        self.topics = valid

        self._topics: dict[int, str] = {}
        self._lock = threading.Lock()

    # --- お題 ------------------------------------------------------------
    def _pick_topic(self, exclude: str | None = None) -> str:
        candidates = [t for t in self.topics if t != exclude]
        if not candidates:
            return self.topics[0]
        return self._rng.choice(candidates)

    def topic_for(self, guild_id: int) -> str:
        """guild のお題（無ければ選んで保持する）。"""
        with self._lock:
            topic = self._topics.get(guild_id)
            if topic is None:
                topic = self._pick_topic()
                self._topics[guild_id] = topic
            return topic

    # --- 検証（軽い処理）・評価（重い処理） -------------------------------
    def validate(self, guild_id: int, text: str) -> PreparedGuess:
        """パース・辞書引き・お題チェック。辞書引きは O(項数) なので軽い。"""
        terms = parse_expression(text)  # ExpressionError はそのまま返す
        unknown = [t.word for t in terms if t.word not in self.word_index]
        if unknown:
            # 同じ単語が複数回出ても 1 回だけ挙げる
            raise UnknownWordsError(list(dict.fromkeys(unknown)))
        topic = self.topic_for(guild_id)
        if any(t.word == topic for t in terms):
            raise TopicWordError()
        return PreparedGuess(terms, format_expression(terms), topic)

    def evaluate(self, guild_id: int, prepared: PreparedGuess) -> GuessOutcome:
        """行列演算を含む重い処理。asyncio.to_thread から呼ぶ。"""
        query = build_vector(prepared.terms, self.word_index, self.mat)
        exclude = {self.word_index[t.word] for t in prepared.terms}
        rank, score = rank_of_topic(
            self.mat,
            query,
            self.word_index[prepared.topic],
            exclude_indices=exclude,
            vocab_limit=self.vocab_limit,
        )
        solved = rank <= self.threshold
        revealed: str | None = None
        if solved:
            with self._lock:
                # 同時に正解された場合は、お題の更新は 1 回だけにする
                if self._topics.get(guild_id) == prepared.topic:
                    self._topics[guild_id] = self._pick_topic(exclude=prepared.topic)
                revealed = prepared.topic
        return GuessOutcome(prepared.display, score, rank, solved, revealed)
