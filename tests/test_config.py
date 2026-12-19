from pathlib import Path

from kotobazan.config import load_config


def test_default_config(monkeypatch):
    project_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(project_root)
    cfg = load_config()
    assert cfg.model.dir == Path("data/wiki_kanji2")
    assert cfg.source == Path("config/config.toml")


def test_environment_overrides(tmp_path, monkeypatch):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
[model]
dir = "some/model"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("KOTOBZAN_MODEL_DIR", "other/model")

    cfg = load_config(cfg_path)

    assert cfg.model.dir == Path("other/model")
    assert cfg.source == cfg_path


def test_model_dir_can_be_relative_to_config(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("", encoding="utf-8")

    cfg = load_config(cfg_path)

    assert cfg.model.dir == Path("data/model")
