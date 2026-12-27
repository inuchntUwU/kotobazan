"""ことば算クイズ: 式の答えを当てるゲーム。

`A + B = ?` や `A - B = ?` という問題を出し、プレイヤーが送ったことばのベクトルが
式のベクトルに十分近ければ正解とする。完全一致ではないので、
「ドナルド・トランプ」のような言い換えも、近ければ正解になる。

問題はモデルから自動生成する。生成がうまくいかないときだけ、
手で用意した seed（最初の問題を含む）にフォールバックする。
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAX_ANSWER_CHARS = 40
MAX_ANSWER_TERMS = 4
# float32 の行列積と float64 の判定で最下位ビットがずれるので、判定にだけ余裕を持たせる。
SIMILARITY_EPSILON = 1e-6

# 「ドナルド・トランプ」のような組み合わせを 1 つの答えとして扱う。
_SEPARATORS = re.compile(r"[・･·+＋/／、,，\s]+")

# --- 自動生成の調整値 -----------------------------------------------------
# 頻度上位ほど小さい index。モデルの行順は頻度順。
HUB_LIMIT = 10_000  # 問題の中心にする語の範囲
COMMON_LIMIT = 8_000  # 式に使う語の範囲
TOP_WORD_LIMIT = 12_000  # 答え（いちばん近い語）の範囲
MIN_TOP_SIMILARITY = 0.80  # 問題として成立する最低限の近さ
# A + B が中心語にどれだけ近いか。0.84 だと生成の 2 割が失敗して seed に
# 戻っていたので 0.80 にした（実測で成功率 79% → 96%、1 問 70ms → 40ms）。
MIN_SUM_SIMILARITY = 0.80
MAX_OPERAND_SIMILARITY = 0.92  # A と B がほぼ同義だと問題にならない
# 答えが頻度上位すぎる（「曲」「作曲」のような汎用語）問題は捨てる。
# 行順は頻度順なので、index が小さいほど汎用。0 で無効。
# 実測では 300 位までの下限なら生成成功率が落ちなかった（tests 参照）。
MIN_ANSWER_RANK = 1_000
# 答えが難語すぎると遊べない（実プレイで「子嚢」「担子」「艦尾」「当校」など）。
# 行順は頻度順なので、index がこれ以上の語は答えにしない。0 で無効。
ANSWER_MAX_RANK = 5_000
# 制約が強いので、試行を増やさないと seed に戻る回数が増える（実測 60→150 で 82%→98%）。
MAX_GENERATION_ATTEMPTS = 150
PAIRS_PER_HUB = 25

# --- 引き算（A - B = ?）の調整値 ---
# 差ベクトル A - B 単体の近傍はノイズになる（実測: 1 位でも類似度 0.2〜0.3）。
# そこで共通方向 c = 正規化(A + B) を差に足し、クラスタへ戻した
#   v = 正規化((A - B) + c)
# を式のベクトルにして、その近傍を答えにする。
SUB_MIN_TOP_SIMILARITY = 0.75  # 問題として成立する下限（近傍ペアの約 15% が通過）
SUB_ACCEPT_MARGIN = 0.05  # 正解ラインは 1 位からこの差まで
SUB_MIN_ACCEPT = 0.60  # 下限。でたらめな答えの最大は実測 0.43 だった
# 事故（別の話題を混ぜた式・A と無関係な答え）を減らすための出題ゲート。
SUB_MIN_OPERAND_SIMILARITY = 0.30  # A と B がこれより遠いと式が成立しない
SUB_ANSWER_SHARES_KANJI = True  # 答えは A と漢字を1つ以上共有する（A の家族）

# 式のベクトルだけでなく「A の近傍」でも答えを受理する。
# 実プレイ（2026-12-20）で「異母 - 相続」に「実母」、「本校 - 学内」に「校内」の
# ような意味の通る答えが、式の向きの都合で弾かれていたため。単語 1 語の答えだけが対象。
ALT_NEIGHBOUR_K = 100  # A の近傍何位までを受理するか
ALT_MIN_NEIGHBOUR_SIMILARITY = 0.40  # A と答えのコサインの下限
ALT_MIN_EXPRESSION_SIMILARITY = 0.35  # 式のベクトルと答えのコサインの下限
# 近傍で受理するのは、式のどちらかの語と漢字を共有する語だけ（家族の見た目を保つ）。
ALT_REQUIRES_SHARED_KANJI = True

# 4択のダミー選択肢（ちょいムズ）の調整値。
# 正解ラインのすぐ下だと「これも正解では？」になりやすいので少し離した帯域を優先する。
CHOICE_COUNT = 4
CHOICE_DISTRACTOR_MARGIN = 0.05
CHOICE_MIN_SIMILARITY = 0.30
CHOICE_POOL_SIZE = 24

# 英字・数字を含む語（First, 10th, JST など）は出題に使わない。
_ASCII_RE = re.compile(r"[A-Za-z0-9]")
EXCLUDE_ASCII = True

# ひらがなだけで 2 文字以下の語（「かわ」「よし」「ひ」）は、読みが何通りもあり
# 答えとして成立しないので出題に使わない。
_HIRAGANA_RE = re.compile(r"^[ぁ-ゖー]+$")

# 出題語と答えを漢字 2 文字の熟語に限定する。問題文が「漢字2文字 + 漢字2文字」で
# 揃って読みやすく、カタカナ語や送り仮名の揺れも入らない。
_KANJI2_RE = re.compile(r"^[\u4e00-\u9fff々]{2}$")
KANJI2_ONLY = True


def is_ambiguous_kana(word: str) -> bool:
    """読みが定まらない短いひらがな語か。"""
    return len(word) <= 2 and bool(_HIRAGANA_RE.match(word))


def is_kanji2_word(word: str) -> bool:
    """漢字 2 文字の熟語か（チャンネルへの投稿を答えとして拾うときの判定）。"""
    return bool(_KANJI2_RE.match(word))


def shares_kanji(a: str, b: str) -> bool:
    """2 つの語が漢字を 1 つ以上共有するか（同じ家族かどうかの判定）。"""
    return bool(set(a) & set(b))


def kanji_chars(word: str) -> set[str]:
    """語に含まれる漢字の集合（ASCII を含む語で誤って共有と判定しないため）。"""
    return {c for c in word if "\u4e00" <= c <= "\u9fff" or c == "々"}


# 最初の問題と、自動生成に失敗したときのフォールバック。
# すべてモデルの語彙に存在する必要がある（無いものは起動時に捨てる）。
# 答えの頻度順位は 1,000 位より下（汎用語を答えにしない）ものを選んである。
SEED_PROBLEMS: tuple[tuple[str, str], ...] = (
    ("三男", "長男"),
    ("北岸", "南岸"),
    ("改修", "増築"),
    ("出港", "入港"),
    ("批判", "擁護"),
    ("朝廷", "親王"),
)


class QuizError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NoActiveProblemError(QuizError):
    def __init__(self) -> None:
        super().__init__("まだ問題がないよ。`/quiz` で出題してね。")


class AlreadySolvedError(QuizError):
    def __init__(self) -> None:
        super().__init__("この問題はもう解けたよ。`/quiz` で次の問題を出してね。")


class AlreadyFailedError(QuizError):
    def __init__(self) -> None:
        super().__init__(
            "この問題はもう外してしまったよ。ほかの人の挑戦か次の `/quiz` を待ってね。"
        )


class UnknownAnswerWordsError(QuizError):
    def __init__(self, words: list[str]) -> None:
        self.words = words
        quoted = "、".join(f"「{w}」" for w in words)
        super().__init__(f"辞書にないことばがあります: {quoted}")


class OperandAnswerError(QuizError):
    def __init__(self) -> None:
        super().__init__("式に使ったことばは答えにできないよ。別のことばで答えてね。")


class AnswerFormatError(QuizError):
    pass


@dataclass
class ActiveProblem:
    number: int
    terms: tuple[str, str]
    vector: np.ndarray
    top_word: str
    top_similarity: float
    accept_similarity: float
    operator: str = "+"
    attempts: int = 0
    solved: bool = False
    choices: tuple[str, ...] = ()
    failed_user_ids: set[int] = field(default_factory=set)

    @property
    def display(self) -> str:
        return f"{self.terms[0]} {self.operator} {self.terms[1]}"

    @property
    def is_multiple_choice(self) -> bool:
        return bool(self.choices)


@dataclass(frozen=True)
class AnswerOutcome:
    answer: str
    similarity: float
    correct: bool
    attempts: int
    top_word: str
    top_similarity: float
    accept_similarity: float


class QuizGame:
    def __init__(
        self,
        words: list[str],
        mat: np.ndarray,
        *,
        rng: random.Random | None = None,
        seed_problems: tuple[tuple[str, str], ...]
        | list[tuple[str, str]]
        | None = None,
        min_similarity: float = 0.62,
        accept_margin: float = 0.12,
        hub_limit: int = HUB_LIMIT,
        common_limit: int = COMMON_LIMIT,
        top_word_limit: int = TOP_WORD_LIMIT,
        min_answer_rank: int = MIN_ANSWER_RANK,
        answer_max_rank: int = ANSWER_MAX_RANK,
        exclude_ascii: bool = EXCLUDE_ASCII,
        kanji2_only: bool = KANJI2_ONLY,
        operators: tuple[str, ...] = ("+",),
        sub_min_top_similarity: float = SUB_MIN_TOP_SIMILARITY,
        sub_accept_margin: float = SUB_ACCEPT_MARGIN,
        sub_min_accept: float = SUB_MIN_ACCEPT,
        sub_min_operand_similarity: float = SUB_MIN_OPERAND_SIMILARITY,
        sub_answer_shares_kanji: bool = SUB_ANSWER_SHARES_KANJI,
        alt_neighbour_k: int = ALT_NEIGHBOUR_K,
        alt_min_neighbour_similarity: float = ALT_MIN_NEIGHBOUR_SIMILARITY,
        alt_min_expression_similarity: float = ALT_MIN_EXPRESSION_SIMILARITY,
        alt_requires_shared_kanji: bool = ALT_REQUIRES_SHARED_KANJI,
        state_path: str | os.PathLike[str] | None = None,
    ) -> None:
        if mat.ndim != 2 or mat.shape[0] != len(words):
            raise ValueError("words と行列の形が一致しません。")
        self.words = list(words)
        self.mat = mat
        self.word_index = {word: i for i, word in enumerate(self.words)}
        self._rng = rng or random.Random()
        self.min_similarity = float(min_similarity)
        self.accept_margin = float(accept_margin)
        self.hub_limit = max(1, min(int(hub_limit), len(words)))
        self.common_limit = max(1, min(int(common_limit), len(words)))
        self.top_word_limit = max(1, min(int(top_word_limit), len(words)))
        self.min_answer_rank = max(0, int(min_answer_rank))
        self.answer_max_rank = max(0, int(answer_max_rank))
        self.exclude_ascii = bool(exclude_ascii)
        self.kanji2_only = bool(kanji2_only)

        valid_operators = tuple(op for op in operators if op in ("+", "-"))
        if not valid_operators:
            raise ValueError("operators には '+' か '-' を1つ以上指定してください。")
        self.operators = valid_operators
        self.sub_min_top_similarity = float(sub_min_top_similarity)
        self.sub_accept_margin = float(sub_accept_margin)
        self.sub_min_accept = float(sub_min_accept)
        self.sub_min_operand_similarity = float(sub_min_operand_similarity)
        self.sub_answer_shares_kanji = bool(sub_answer_shares_kanji)
        self.alt_neighbour_k = max(0, int(alt_neighbour_k))
        self.alt_min_neighbour_similarity = float(alt_min_neighbour_similarity)
        self.alt_min_expression_similarity = float(alt_min_expression_similarity)
        self.alt_requires_shared_kanji = bool(alt_requires_shared_kanji)

        seeds = seed_problems if seed_problems is not None else SEED_PROBLEMS
        self._seed_problems = [
            (a, b)
            for a, b in seeds
            if a in self.word_index and b in self.word_index and a != b
        ]

        self._problems: dict[int, ActiveProblem] = {}
        self._numbers: dict[int, int] = {}
        self._recent: dict[int, list[tuple[str, str]]] = {}
        self._seed_cursor: dict[int, int] = {}
        self._neighbours_cache: dict[int, list[int]] = {}
        self._lock = threading.Lock()
        self._state_path = Path(state_path) if state_path is not None else None
        self._load_state()

    # --- 問題の生成 -------------------------------------------------------
    def new_problem(
        self, guild_id: int, *, multiple_choice: bool = False
    ) -> ActiveProblem:
        """その guild の新しい問題を作って保持する。"""
        with self._lock:
            number = self._numbers.get(guild_id, 0) + 1
            self._numbers[guild_id] = number
            recent = self._recent.setdefault(guild_id, [])
            operator, terms = self._choose_problem(guild_id, number)
            problem = self._make_problem(number, terms, operator)
            if multiple_choice:
                problem.choices = self._build_choices(problem)
            self._problems[guild_id] = problem
            recent.append(tuple(sorted(terms)))
            del recent[:-30]
            self._save_state()
            return problem

    def _build_choices(self, problem: ActiveProblem) -> tuple[str, ...]:
        """正解 1 語 + ちょいムズなダミー 3 語をシャッフルして返す。"""
        needed = CHOICE_COUNT - 1
        sims = self._scores(problem)
        for term in problem.terms:
            index = self.word_index.get(term)
            if index is not None:
                sims[index] = -np.inf
        top_index = self.word_index.get(problem.top_word)
        if top_index is not None:
            sims[top_index] = -np.inf

        order = np.argsort(-sims)
        upper = problem.accept_similarity - CHOICE_DISTRACTOR_MARGIN
        primary_pool: list[str] = []
        for raw_idx in order:
            idx = int(raw_idx)
            sim = float(sims[idx])
            if not np.isfinite(sim) or sim < CHOICE_MIN_SIMILARITY:
                break
            if sim >= upper:
                continue
            word = self.words[idx]
            if not self._answer_ok(word) or not self._answer_rank_ok(idx):
                continue
            if self._neighbour_accept(problem, word, sim):
                continue
            primary_pool.append(word)
            if len(primary_pool) >= CHOICE_POOL_SIZE:
                break

        if len(primary_pool) >= needed:
            distractors = self._rng.sample(primary_pool, needed)
        else:
            distractors = list(primary_pool)
            picked = set(distractors)
            # 優先帯域で 3 語集まらないときは、頻度制限とマージンを緩めて補完する。
            for raw_idx in order:
                if len(distractors) >= needed:
                    break
                idx = int(raw_idx)
                sim = float(sims[idx])
                if not np.isfinite(sim):
                    break
                if sim >= problem.accept_similarity - SIMILARITY_EPSILON:
                    continue
                word = self.words[idx]
                if word in picked or not self._answer_ok(word):
                    continue
                if self._neighbour_accept(problem, word, sim):
                    continue
                distractors.append(word)
                picked.add(word)

            # 極小の辞書（テスト用など）向けの最終フォールバック。
            for raw_idx in order:
                if len(distractors) >= needed:
                    break
                idx = int(raw_idx)
                if not np.isfinite(float(sims[idx])):
                    break
                word = self.words[idx]
                if word in picked:
                    continue
                distractors.append(word)
                picked.add(word)

        if len(distractors) < needed:
            raise QuizError("4択の選択肢を作れませんでした。")

        choices = [problem.top_word, *distractors]
        self._rng.shuffle(choices)
        return tuple(choices)

    def reveal(self, guild_id: int) -> ActiveProblem:
        """答えを開いて、その問題を終わりにする（もう答えられない）。"""
        with self._lock:
            problem = self._problems.get(guild_id)
            if problem is None:
                raise NoActiveProblemError()
            problem.solved = True
            return problem

    def alternatives(self, guild_id: int, limit: int = 5) -> list[str]:
        """その問題で「正解」になる、いちばん近い語以外のことば。"""
        with self._lock:
            problem = self._problems.get(guild_id)
        if problem is None:
            return []
        sims = self._scores(problem)
        for term in problem.terms:
            index = self.word_index.get(term)
            if index is not None:
                sims[index] = -np.inf
        found: list[str] = []
        for i in np.argsort(-sims):
            similarity = float(sims[i])
            if similarity < problem.accept_similarity:
                break
            word = self.words[int(i)]
            if word == problem.top_word:
                continue
            found.append(word)
            if len(found) >= limit:
                break
        return found

    def current_problem(self, guild_id: int) -> ActiveProblem | None:
        with self._lock:
            return self._problems.get(guild_id)

    def _choose_problem(self, guild_id: int, number: int) -> tuple[str, tuple[str, str]]:
        """(演算子, 式の2語) を決める。"""
        operator = self._rng.choice(self.operators)
        recent = self._recent.setdefault(guild_id, [])
        # この guild で初めてなら seed から出す。再起動しても seed が偏らないよう、
        # 使った seed の位置を state に残して順に回す。
        if not recent and self._seed_problems:
            return operator, self._first_seed(guild_id, recent)
        if operator == "-":
            generated = self._generate_sub_terms(recent)
            if generated is not None:
                return "-", generated
            # 引き算で作れないときは足し算に戻す。引き算だけの指定なら seed に落とす。
            if "+" not in self.operators:
                return "-", self._fallback_terms(recent)
            operator = "+"

        generated = self._generate_terms(recent)
        if generated is not None:
            return "+", generated
        return "+", self._fallback_terms(recent)

    def _first_seed(
        self, guild_id: int, recent: list[tuple[str, str]]
    ) -> tuple[str, str]:
        """まだ出していない seed を、カーソル順に 1 つ返す。"""
        seeds = [s for s in self._seed_problems if tuple(sorted(s)) not in recent]
        if not seeds:
            seeds = self._seed_problems
        cursor = self._seed_cursor.get(guild_id, 0)
        self._seed_cursor[guild_id] = cursor + 1
        return seeds[cursor % len(seeds)]

    # --- 状態の保存（出題の重複防止） -------------------------------------
    def _load_state(self) -> None:
        if self._state_path is None:
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for gid, entry in raw.get("guilds", {}).items():
            try:
                guild_id = int(gid)
            except (TypeError, ValueError):
                continue
            recent = [
                tuple(pair)
                for pair in entry.get("recent", [])
                if isinstance(pair, list) and len(pair) == 2
            ]
            if recent:
                self._recent[guild_id] = recent[-30:]
            try:
                self._numbers[guild_id] = int(entry.get("number", 0))
                self._seed_cursor[guild_id] = int(entry.get("seed_cursor", 0))
            except (TypeError, ValueError):
                continue

    def _save_state(self) -> None:
        """最近出した式と問番号を残す（失敗してもゲームは続ける）。"""
        if self._state_path is None:
            return
        guilds = {}
        for guild_id, recent in self._recent.items():
            guilds[str(guild_id)] = {
                "recent": [list(pair) for pair in recent],
                "number": self._numbers.get(guild_id, 0),
                "seed_cursor": self._seed_cursor.get(guild_id, 0),
            }
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path.with_name(self._state_path.name + ".tmp")
            tmp.write_text(
                json.dumps({"guilds": guilds}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, self._state_path)
        except OSError:
            return

    def _fallback_terms(self, recent: list[tuple[str, str]]) -> tuple[str, str]:
        # 自動生成に失敗したら seed から選ぶ（直近と同じものは避ける）。
        for seed in self._seed_problems:
            if tuple(sorted(seed)) not in recent:
                return seed
        if self._seed_problems:
            return self._seed_problems[0]
        raise QuizError("問題を作れませんでした。少し待ってからもう一度試してね。")

    def _operands_ok(self, a: int, b: int, recent: list[tuple[str, str]]) -> bool:
        wa, wb = self.words[a], self.words[b]
        if len(wa) < 2 or len(wb) < 2:
            # 「庫」「士」のような 1 文字語は接尾辞として混ざりやすい。
            return False
        if wa in wb or wb in wa:
            return False
        if self.exclude_ascii and (_ASCII_RE.search(wa) or _ASCII_RE.search(wb)):
            return False
        if is_ambiguous_kana(wa) or is_ambiguous_kana(wb):
            return False
        if self.kanji2_only and not (_KANJI2_RE.match(wa) and _KANJI2_RE.match(wb)):
            return False
        if tuple(sorted((wa, wb))) in recent:
            return False
        return float(self.mat[a] @ self.mat[b]) <= MAX_OPERAND_SIMILARITY

    def _answer_ok(self, word: str) -> bool:
        if self.exclude_ascii and _ASCII_RE.search(word):
            return False
        if is_ambiguous_kana(word):
            return False
        if self.kanji2_only and not _KANJI2_RE.match(word):
            return False
        return True

    def _answer_rank_ok(self, index: int) -> bool:
        """答えの頻度順位が範囲内か（汎用すぎず、難語すぎない）。"""
        if index >= self.top_word_limit or index < self.min_answer_rank:
            return False
        if self.answer_max_rank and index >= self.answer_max_rank:
            return False
        return True

    def _generate_terms(self, recent: list[tuple[str, str]]) -> tuple[str, str] | None:
        for _ in range(MAX_GENERATION_ATTEMPTS):
            hub = self._rng.randrange(self.hub_limit)
            neighbours = self._neighbours(hub)
            if len(neighbours) < 5:
                continue
            for _ in range(PAIRS_PER_HUB):
                a, b = self._rng.sample(neighbours, 2)
                if not self._operands_ok(a, b, recent):
                    continue

                vector = self.mat[a] + self.mat[b]
                norm = float(np.linalg.norm(vector))
                if norm == 0.0:
                    continue
                vector = vector / norm
                if float(vector @ self.mat[hub]) < MIN_SUM_SIMILARITY:
                    continue

                sims = self.mat @ vector
                sims[a] = -np.inf
                sims[b] = -np.inf
                top = int(np.argmax(sims))
                if float(sims[top]) < MIN_TOP_SIMILARITY:
                    continue
                if not self._answer_rank_ok(top):
                    continue
                if not self._answer_ok(self.words[top]):
                    continue
                return self.words[a], self.words[b]
        return None

    def _generate_sub_terms(self, recent: list[tuple[str, str]]) -> tuple[str, str] | None:
        """引き算の問題になる 2 語を探す。"""
        for _ in range(MAX_GENERATION_ATTEMPTS):
            hub = self._rng.randrange(self.hub_limit)
            neighbours = self._neighbours(hub)
            if len(neighbours) < 5:
                continue
            for _ in range(PAIRS_PER_HUB):
                a, b = self._rng.sample(neighbours, 2)
                if not self._sub_operands_ok(a, b, recent):
                    continue
                sims = self._sub_scores(a, b)
                sims[a] = -np.inf
                sims[b] = -np.inf
                top = int(np.argmax(sims))
                if float(sims[top]) < self.sub_min_top_similarity:
                    continue
                if not self._answer_rank_ok(top):
                    continue
                if not self._sub_answer_ok(a, top):
                    continue
                return self.words[a], self.words[b]
        return None

    def _sub_operands_ok(self, a: int, b: int, recent: list[tuple[str, str]]) -> bool:
        """引き算の 2 語として使えるか（表記＋意味の近さの下限）。"""
        if not self._operands_ok(a, b, recent):
            return False
        return float(self.mat[a] @ self.mat[b]) >= self.sub_min_operand_similarity

    def _sub_answer_ok(self, a: int, top: int) -> bool:
        """引き算の答えとして採用してよいか（表記の条件＋A の家族か）。"""
        if not self._answer_ok(self.words[top]):
            return False
        if self.sub_answer_shares_kanji and not shares_kanji(
            self.words[a], self.words[top]
        ):
            return False
        return True

    def _sub_vector(self, a: int, b: int) -> np.ndarray:
        """引き算の式のベクトル ``正規化((A - B) + c)``（c = 正規化(A + B)）。"""
        va, vb = self.mat[a], self.mat[b]
        common = va + vb
        common_norm = float(np.linalg.norm(common))
        common = common / common_norm if common_norm > 0.0 else np.zeros_like(common)

        vector = (va - vb) + common
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise QuizError("式のベクトルがゼロになりました。もう一度試してね。")
        return vector / norm

    def _sub_scores(self, a: int, b: int) -> np.ndarray:
        """引き算の式のベクトルとのコサイン。"""
        return self.mat @ self._sub_vector(a, b)

    def _neighbours(self, index: int) -> list[int]:
        cached = self._neighbours_cache.get(index)
        if cached is not None:
            return cached
        sims = self.mat @ self.mat[index]
        order = np.argsort(-sims)[1:101]
        neighbours = [
            int(i) for i in order if int(i) < self.common_limit and int(i) != index
        ]
        if len(self._neighbours_cache) > 4096:
            self._neighbours_cache.clear()
        self._neighbours_cache[index] = neighbours
        return neighbours

    def _make_problem(
        self, number: int, terms: tuple[str, str], operator: str = "+"
    ) -> ActiveProblem:
        a = self.word_index[terms[0]]
        b = self.word_index[terms[1]]
        if operator == "-":
            vector = self._sub_vector(a, b)
        else:
            vector = self.mat[a] + self.mat[b]
            norm = float(np.linalg.norm(vector))
            if norm == 0.0:
                raise QuizError("式のベクトルがゼロになりました。もう一度試してね。")
            vector = vector / norm

        sims = self.mat @ vector
        sims[a] = -np.inf
        sims[b] = -np.inf
        top = int(np.argmax(sims))
        top_similarity = float(sims[top])
        if operator == "-":
            # seed のように弱い問題でも、1 位の語だけは正解にする（下限で詰まないように）。
            accept = min(
                top_similarity,
                max(self.sub_min_accept, top_similarity - self.sub_accept_margin),
            )
        else:
            accept = max(self.min_similarity, top_similarity - self.accept_margin)
        return ActiveProblem(
            number=number,
            terms=terms,
            vector=vector,
            top_word=self.words[top],
            top_similarity=top_similarity,
            accept_similarity=accept,
            operator=operator,
        )

    def _scores(self, problem: ActiveProblem) -> np.ndarray:
        """答えの候補ごとのコサイン。"""
        return self.mat @ problem.vector

    def _neighbour_accept(
        self, problem: ActiveProblem, word: str, similarity: float
    ) -> bool:
        """式の向きでは届かないが、A の近傍にある答えを受理する。"""
        if self.alt_neighbour_k <= 0:
            return False
        if similarity < self.alt_min_expression_similarity:
            return False
        if self.alt_requires_shared_kanji and not any(
            kanji_chars(term) & kanji_chars(word) for term in problem.terms
        ):
            return False
        a_index = self.word_index.get(problem.terms[0])
        word_index = self.word_index.get(word)
        if a_index is None or word_index is None or a_index == word_index:
            return False
        sims = self.mat @ self.mat[a_index]
        neighbour_similarity = float(sims[word_index])
        if neighbour_similarity < self.alt_min_neighbour_similarity:
            return False
        rank = int(np.count_nonzero(sims > neighbour_similarity))
        return rank < self.alt_neighbour_k

    # --- 答えの判定 -------------------------------------------------------
    def evaluate(self, guild_id: int, text: str) -> AnswerOutcome:
        with self._lock:
            problem = self._problems.get(guild_id)
            if problem is None:
                raise NoActiveProblemError()
            if problem.solved:
                raise AlreadySolvedError()

            tokens = self._parse_answer(text)
            if set(tokens) <= set(problem.terms):
                raise OperandAnswerError()

            vector = self._answer_vector(tokens)
            similarity = float(vector @ problem.vector)
            problem.attempts += 1
            correct = similarity >= problem.accept_similarity - SIMILARITY_EPSILON
            if not correct and len(tokens) == 1:
                correct = self._neighbour_accept(problem, tokens[0], similarity)
            if correct:
                problem.solved = True
            return AnswerOutcome(
                answer=text.strip(),
                similarity=similarity,
                correct=correct,
                attempts=problem.attempts,
                top_word=problem.top_word,
                top_similarity=problem.top_similarity,
                accept_similarity=problem.accept_similarity,
            )

    def evaluate_choice(
        self, guild_id: int, user_id: int, choice: str
    ) -> AnswerOutcome:
        """4択問題の選択を判定する。外したユーザーはその問題に再挑戦できない。"""
        with self._lock:
            problem = self._problems.get(guild_id)
            if problem is None:
                raise NoActiveProblemError()
            if problem.solved:
                raise AlreadySolvedError()
            if not problem.is_multiple_choice:
                raise QuizError("この問題は4択ではありません。")
            if user_id in problem.failed_user_ids:
                raise AlreadyFailedError()
            if choice not in problem.choices:
                raise QuizError("その選択肢はこの問題にありません。")

            index = self.word_index[choice]
            similarity = float(self.mat[index] @ problem.vector)
            problem.attempts += 1
            correct = choice == problem.top_word
            if correct:
                problem.solved = True
            else:
                problem.failed_user_ids.add(user_id)
            return AnswerOutcome(
                answer=choice,
                similarity=similarity,
                correct=correct,
                attempts=problem.attempts,
                top_word=problem.top_word,
                top_similarity=problem.top_similarity,
                accept_similarity=problem.accept_similarity,
            )

    def _parse_answer(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise AnswerFormatError("答えは文字列で指定してください。")
        stripped = text.strip()
        if not stripped:
            raise AnswerFormatError("答えを入れてね。")
        if len(stripped) > MAX_ANSWER_CHARS:
            raise AnswerFormatError(f"答えは {MAX_ANSWER_CHARS} 文字までだよ。")

        # 辞書に 1 語として載っているなら、それを優先する。
        if stripped in self.word_index:
            return [stripped]

        parts = [p for p in _SEPARATORS.split(stripped) if p]
        if not parts:
            raise AnswerFormatError("答えを入れてね。")
        if len(parts) > MAX_ANSWER_TERMS:
            raise AnswerFormatError(f"答えは {MAX_ANSWER_TERMS} ことばまでだよ。")
        unknown = [p for p in parts if p not in self.word_index]
        if unknown:
            raise UnknownAnswerWordsError(list(dict.fromkeys(unknown)))
        return parts

    def _answer_vector(self, tokens: list[str]) -> np.ndarray:
        if len(tokens) == 1:
            return self.mat[self.word_index[tokens[0]]]
        acc = np.zeros(self.mat.shape[1], dtype=np.float32)
        for token in tokens:
            acc += self.mat[self.word_index[token]]
        norm = float(np.linalg.norm(acc))
        if norm == 0.0:
            raise AnswerFormatError(
                "その組み合わせはゼロベクトルになりました。別のことばで答えてね。"
            )
        return acc / norm
