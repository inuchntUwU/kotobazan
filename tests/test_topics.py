from pathlib import Path

import pytest

from kotobazan.topics import load_topics


def test_reads_words_ignores_comments_and_blank_lines(tmp_path):
    path = tmp_path / "topics.txt"
    path.write_text(
        "# コメント\n\n幸せ\n猫  # 行末コメント\n\n幸せ\n犬\n",
        encoding="utf-8",
    )
    assert load_topics(path) == ["幸せ", "猫", "犬"]


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="お題リスト"):
        load_topics(tmp_path / "nothing.txt")


def test_empty_file_is_an_error(tmp_path):
    path = tmp_path / "topics.txt"
    path.write_text("# コメントだけ\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="空"):
        load_topics(path)


def test_duplicate_words_keep_first(tmp_path):
    path = Path(tmp_path / "topics.txt")
    path.write_text("猫\n犬\n猫\n", encoding="utf-8")
    assert load_topics(path) == ["猫", "犬"]
