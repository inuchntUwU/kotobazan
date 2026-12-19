"""設定ファイル (config.toml) と環境変数の読み込み。

モデルのパス・語彙数・お題リスト・正解しきい値はすべてここから供給する。
Bot 本体や演算コードに固有の値を持たせないことで、モデル差し替え時に
触る場所を設定だけに閉じ込める。
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CONFIG_PATH = Path("config/config.toml")


@dataclass(frozen=True)
class ModelConfig:
    """モデルの置き場所。中身は load_model() が解釈する。"""

    dir: Path


@dataclass(frozen=True)
class GameConfig:
    answer_rank_threshold: int
    topics_file: Path
    # 一致率の分母。None ならモデルの語彙数を使う。
    vocab_limit: int | None


@dataclass(frozen=True)
class Config:
    model: ModelConfig
    game: GameConfig
    source: Path


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


def _env_int(name: str, default: int | None) -> int | None:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """config.toml を読み、環境変数で上書きした Config を返す。

    相対パスはカレントディレクトリ基準（プロジェクト直下で起動する想定）。
    """
    source = Path(path) if path else _env_path("KOTOBZAN_CONFIG", DEFAULT_CONFIG_PATH)
    with source.open("rb") as f:
        raw = tomllib.load(f)

    model_raw = raw.get("model", {})
    game_raw = raw.get("game", {})

    model_dir = _env_path("KOTOBZAN_MODEL_DIR", Path(model_raw.get("dir", "data/model")))
    topics_file = _env_path(
        "KOTOBZAN_TOPICS_FILE",
        Path(game_raw.get("topics_file", "config/topics.txt")),
    )
    threshold = _env_int("KOTOBZAN_THRESHOLD", int(game_raw.get("answer_rank_threshold", 3)))
    vocab_limit = _env_int("KOTOBZAN_VOCAB_LIMIT", game_raw.get("vocab_limit"))

    if threshold is None or threshold < 1:
        raise ValueError(f"answer_rank_threshold は 1 以上にしてください: {threshold}")
    if vocab_limit is not None and vocab_limit < 2:
        raise ValueError(f"vocab_limit は 2 以上にしてください: {vocab_limit}")

    return Config(
        model=ModelConfig(dir=model_dir),
        game=GameConfig(
            answer_rank_threshold=threshold,
            topics_file=topics_file,
            vocab_limit=vocab_limit,
        ),
        source=source,
    )
