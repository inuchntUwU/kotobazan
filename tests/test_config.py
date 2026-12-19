from pathlib import Path

import pytest

from kotobazan.config import load_config


def test_default_config(monkeypatch):
    project_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(project_root)
    cfg = load_config()
    assert cfg.game.answer_rank_threshold == 3
    assert cfg.game.vocab_limit is None
    assert cfg.game.topics_file == Path("config/topics.txt")
    assert cfg.model.dir == Path("data/wiki_1m_stop2")


def test_environment_overrides(tmp_path, monkeypatch):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
[model]
dir = "some/model"

[game]
answer_rank_threshold = 5
topics_file = "some/topics.txt"
vocab_limit = 40000
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("KOTOBZAN_MODEL_DIR", "other/model")
    monkeypatch.setenv("KOTOBZAN_TOPICS_FILE", "other/topics.txt")
    monkeypatch.setenv("KOTOBZAN_THRESHOLD", "2")
    monkeypatch.setenv("KOTOBZAN_VOCAB_LIMIT", "30000")

    cfg = load_config(cfg_path)
    assert cfg.model.dir == Path("other/model")
    assert cfg.game.topics_file == Path("other/topics.txt")
    assert cfg.game.answer_rank_threshold == 2
    assert cfg.game.vocab_limit == 30000


@pytest.mark.parametrize("threshold", ["0", "-1"])
def test_threshold_must_be_positive(tmp_path, monkeypatch, threshold):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[game]\n", encoding="utf-8")
    monkeypatch.setenv("KOTOBZAN_THRESHOLD", threshold)
    with pytest.raises(ValueError, match="1 以上"):
        load_config(cfg_path)


def test_vocab_limit_must_be_at_least_two(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[game]\nvocab_limit = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="2 以上"):
        load_config(cfg_path)
