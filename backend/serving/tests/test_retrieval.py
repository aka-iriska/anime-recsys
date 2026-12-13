import numpy as np
import pandas as pd

from serving.retrieval import AlsParams, AlsRetrieval, EaseParams, EaseRetrieval, load_retrieval, save_retrieval

WEIGHTS = np.array([
    [0.0, 0.8, 0.1, 0.0],
    [0.7, 0.0, 0.0, 0.3],
    [0.1, 0.0, 0.0, 0.9],
    [0.0, 0.2, 0.6, 0.0],
], dtype=np.float32)


def test_ease_scores_pull_liked_and_push_below_mean():
    """Балл EASE: позитив ниже средней не притягивает, а отталкивает с весом negative_weight."""
    retrieval = EaseRetrieval(WEIGHTS, EaseParams(negative_weight=0.5))
    scores = retrieval.scores([0, 1, 2], [2])
    expected = WEIGHTS[0] + WEIGHTS[1] - 0.5 * WEIGHTS[2]
    assert np.allclose(scores, expected)


def test_ease_reason_is_largest_contribution():
    """Причина «похоже на» у EASE - аниме истории с наибольшим весом к кандидату."""
    retrieval = EaseRetrieval(WEIGHTS, EaseParams(negative_weight=0.5))
    assert retrieval.closest_source([0, 2], 3) == 1
    assert retrieval.closest_source([0, 2], 1) == 0


def test_similarity_is_cosine():
    """Близость аниме с собой равна 1 у обеих моделей."""
    ease = EaseRetrieval(WEIGHTS, EaseParams(negative_weight=0.5))
    factors = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 2.0], [-1.0, 0.0]])
    als = AlsRetrieval(factors, AlsParams(alpha=10.0, regularization=0.1, factors=2))
    for retrieval in (ease, als):
        similarity = retrieval.similarity([0, 1, 2, 3], [0, 1, 2, 3])
        assert np.allclose(np.diag(similarity), 1.0, atol=1e-6)
        assert similarity.max() <= 1.0 + 1e-6


def test_save_and_load_round_trip(tmp_path):
    """Сохранённый EASE читается той же моделью с теми же весами и параметрами."""
    retrieval = EaseRetrieval(WEIGHTS, EaseParams(negative_weight=0.5))
    item_ids = np.array([1, 5, 30, 47])
    anime = pd.DataFrame({"anime_id": item_ids, "name": ["a", "b", "c", "d"]})
    save_retrieval(tmp_path, retrieval, item_ids, anime, {"note": "test"})

    loaded, loaded_ids, loaded_anime = load_retrieval(tmp_path)
    assert isinstance(loaded, EaseRetrieval)
    assert np.array_equal(loaded.weights, WEIGHTS)
    assert loaded.params == retrieval.params
    assert loaded_ids.tolist() == item_ids.tolist()
    assert loaded_anime["name"].tolist() == ["a", "b", "c", "d"]
