"""お題リストの読み込み。リストはモデルごとに config/topics.txt で差し替える。"""

from __future__ import annotations

from pathlib import Path


def load_topics(path: str | Path) -> list[str]:
    """1 行 1 語のお題リストを読む。# 以降はコメント、空行は無視。重複は先勝ち。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"お題リストが見つかりません: {p}"
            "（config.toml の [game] topics_file で指定します）"
        )
    topics: list[str] = []
    seen: set[str] = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        word = line.split("#", 1)[0].strip()
        if not word or word in seen:
            continue
        seen.add(word)
        topics.append(word)
    if not topics:
        raise ValueError(f"お題リストが空です: {p}")
    return topics
