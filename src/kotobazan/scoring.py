from __future__ import annotations

import math

import numpy as np


def score_from_rank(rank: int, vocab_limit: int) -> float:
    #rank (1 始まり) → 一致率(%)。1 位 = 100%、最下位で 0%
    if rank < 1:
        raise ValueError(f"rank は 1 以上です: {rank}")
    if vocab_limit < 2:
        raise ValueError(f"vocab_limit は 2 以上です: {vocab_limit}")
    if rank == 1:
        return 100.0
    score = 100.0 * (1.0 - math.log(rank) / math.log(vocab_limit))
    return max(0.0, min(100.0, score))


def rank_of_topic(
    mat: np.ndarray,
    query: np.ndarray,
    topic_index: int,
    exclude_indices: set[int] | None = None,
    vocab_limit: int | None = None,
) -> tuple[int, float]:

    if exclude_indices and topic_index in exclude_indices:
        # ここにきたらバグ。
        raise ValueError("お題の単語は順位計算から除外できません。")
    sims = mat @ query
    if exclude_indices:
        sims[np.fromiter(exclude_indices, dtype=np.intp)] = -np.inf
    
    target = float(sims[topic_index])
    rank = 1 + int(np.count_nonzero(sims > target))
    limit = vocab_limit if vocab_limit is not None else int(mat.shape[0])
    return rank, score_from_rank(rank, limit)
