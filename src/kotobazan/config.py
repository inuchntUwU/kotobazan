"""設定ファイル (config.toml) と環境変数の読み込み。

モデルのパスだけをここから供給する。Bot 本体や演算コードに固有の値を持たせない
ことで、モデル差し替え時に触る場所を設定だけに閉じ込める。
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
class Config:
    model: ModelConfig
    source: Path


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """config.toml を読み、環境変数で上書きした Config を返す。

    相対パスはカレントディレクトリ基準（プロジェクト直下で起動する想定）。
    """
    source = Path(path) if path else _env_path("KOTOBZAN_CONFIG", DEFAULT_CONFIG_PATH)
    with source.open("rb") as f:
        raw = tomllib.load(f)

    model_raw = raw.get("model", {})
    model_dir = _env_path("KOTOBZAN_MODEL_DIR", Path(model_raw.get("dir", "data/model")))

    return Config(model=ModelConfig(dir=model_dir), source=source)
