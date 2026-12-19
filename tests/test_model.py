import json

import numpy as np
import pytest

from kotobazan.model import load_model


def test_loads_directory_format(tiny_model, tiny_words, tiny_mat):
    words, mat = load_model(tiny_model)
    assert words == tiny_words
    assert mat.shape == tiny_mat.shape
    assert mat.dtype == np.float32
    assert np.allclose(np.linalg.norm(mat, axis=1), 1.0, atol=1e-6)


def test_unnormalised_rows_are_normalised_on_load(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "words.json").write_text(json.dumps(["a", "b"]), encoding="utf-8")
    np.save(model_dir / "matrix.npy", np.array([[3.0, 4.0], [0.0, 2.0]], dtype=np.float32))

    _, mat = load_model(model_dir)
    assert np.allclose(np.linalg.norm(mat, axis=1), 1.0)
    assert np.allclose(mat[0], [0.6, 0.8])


def test_loads_npz_format(tmp_path):
    path = tmp_path / "model.npz"
    np.savez(
        path,
        words=np.array(["a", "b"]),
        matrix=np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32),
    )
    words, mat = load_model(path)
    assert words == ["a", "b"]
    assert np.allclose(np.linalg.norm(mat, axis=1), 1.0)


def test_duplicate_words_keep_first_and_warn(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "words.json").write_text(
        json.dumps(["a", "a", "b"]), encoding="utf-8"
    )
    np.save(
        model_dir / "matrix.npy",
        np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32),
    )
    with pytest.warns(UserWarning, match="重複"):
        words, mat = load_model(model_dir)
    assert words == ["a", "b"]
    assert mat.shape[0] == 2


def test_row_and_word_count_must_match(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "words.json").write_text(json.dumps(["a", "b"]), encoding="utf-8")
    np.save(model_dir / "matrix.npy", np.array([[1.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="行数"):
        load_model(model_dir)


def test_zero_vector_is_rejected(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "words.json").write_text(json.dumps(["a", "b"]), encoding="utf-8")
    np.save(
        model_dir / "matrix.npy",
        np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="長さ 0"):
        load_model(model_dir)


def test_missing_files_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="words.json"):
        load_model(tmp_path / "nothing")
