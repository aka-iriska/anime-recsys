import numpy as np
import pandas as pd

from training.interactions.matrix import build_matrix
from training.retrieval import item_knn as knn

ITEM_IDS = np.array([10, 20, 30, 40])


def small_matrix():
    """Матрица 4 пользователя × 4 аниме; пара (1, 10) повторена, аниме 40 никто не смотрел."""
    rows = pd.DataFrame({
        "user_id": [1, 1, 1, 2, 2, 3, 4, 4],
        "anime_id": [10, 10, 20, 10, 30, 20, 20, 30],
    })
    matrix, user_ids = build_matrix(rows, ITEM_IDS)
    return matrix, user_ids


def test_build_matrix_is_binary():
    """Повтор пары даёт 1, а не 2; строки - отсортированные пользователи."""
    matrix, user_ids = small_matrix()
    dense = matrix.toarray()

    assert list(user_ids) == [1, 2, 3, 4]
    assert dense.shape == (4, 4)
    assert dense[0, 0] == 1.0
    assert set(np.unique(dense)) == {0.0, 1.0}


def test_similarity_properties():
    """Сходство квадратное, симметричное, конечное, в [0, 1], с нулевой диагональю."""
    matrix, _ = small_matrix()

    for form in (0, 1, 2):
        weights = knn.user_weights(matrix, form=form)
        similarity = knn.item_similarity(matrix, weights)

        assert similarity.shape == (4, 4)
        assert np.isfinite(similarity).all()
        assert np.allclose(similarity, similarity.T, atol=1e-5)
        assert np.allclose(np.diag(similarity), 0.0)
        assert similarity.min() >= -1e-6
        assert similarity.max() <= 1 + 1e-5


def test_unwatched_item_has_zero_similarity():
    """Аниме без зрителей ни на что не похоже (а не NaN от деления на 0)."""
    matrix, _ = small_matrix()
    weights = knn.user_weights(matrix)
    similarity = knn.item_similarity(matrix, weights)

    assert np.allclose(similarity[3], 0.0)


def test_score_candidates_empty_history():
    """Пустая история даёт нулевые баллы."""
    similarity = np.eye(3, dtype=np.float32)
    history = np.array([], dtype=int)

    scores = knn.score_candidates(similarity, history)

    assert np.allclose(scores, 0.0)
    assert scores.shape == (3,)
