import random

import numpy as np
import pytest

from kotobazan.game import KotobazanGame


def normalise(vectors) -> np.ndarray:
    mat = np.asarray(vectors, dtype=np.float32)
    mat = mat / np.linalg.norm(mat, axis=1, keepdims=True)
    return mat


@pytest.fixture
def tiny_words() -> list[str]:
    return ["topic", "syn", "other", "x", "y"]


@pytest.fixture
def tiny_mat(tiny_words) -> np.ndarray:
    # topic と syn が近い / other と y が近い / x は中間
    return normalise(
        [
            [1.0, 0.0, 0.0],    # topic
            [0.99, 0.141, 0.0],  # syn
            [0.0, 1.0, 0.0],    # other
            [0.5, 0.5, 0.0],    # x
            [0.0, 0.0, 1.0],    # y
        ]
    )


@pytest.fixture
def tiny_game(tiny_words, tiny_mat) -> KotobazanGame:
    return KotobazanGame(
        tiny_words, tiny_mat, ["topic", "other"], threshold=3, rng=random.Random(0)
    )


@pytest.fixture
def tiny_model(tmp_path, tiny_words, tiny_mat):
    """load_model が読む形式（words.json + matrix.npy）を一時ディレクトリに作る。"""
    import json

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "words.json").write_text(
        json.dumps(tiny_words, ensure_ascii=False), encoding="utf-8"
    )
    np.save(model_dir / "matrix.npy", tiny_mat)
    return model_dir
