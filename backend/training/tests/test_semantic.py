from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from training.s3_ranker.timeline import semantic


def test_positive_negative_and_recent_cosines() -> None:
    """Максимумы учитывают всю историю, а недавний профиль ограничен 90 днями."""
    # Первые два позитива входят в профиль, третий слишком старый.
    candidates = np.array([[0.6, 0.8], [0, 0]])
    history = np.array([[1, 0], [0, 1], [0.6, 0.8], [-1, 0], [0, 0], [0.6, 0.8]])
    labels = np.array([3, 1, 2, -1, -1, 0])
    days = np.array([90, 2, 91, 4, 5, 6])

    # Нулевой вектор негатива не должен вытеснить отрицательное сходство.
    actual = semantic.profile_features(candidates, history, labels, days)
    expected = [1, -0.6, 1.4 / np.sqrt(2)]
    np.testing.assert_allclose(actual[0], expected)
    assert np.isnan(actual[1]).all()


def test_missing_profile_is_not_zero_similarity() -> None:
    """Ортогональный позитив даёт ноль, отсутствие даты или негатива даёт NaN."""
    candidates = np.array([[1, 0]])
    history = np.array([[0, 1]])
    labels = np.array([2])
    days = np.array([np.nan])

    actual = semantic.profile_features(candidates, history, labels, days)
    assert actual[0, 0] == 0
    assert np.isnan(actual[0, 1:]).all()


def test_row_order_and_cutoff_guard() -> None:
    """Сохраняются позиции пользователей и запрещено использование ответов."""
    rows = pd.DataFrame({"user_id": [2, 1], "anime_id": [3, 3]}, index=[9, 4])
    history = pd.DataFrame({
        "user_id": [1, 2], "anime_id": [1, 2], "r": [1, 2], "days": [1, 2], "part": "history",
    })
    vectors = pd.DataFrame([[1, 0], [0, 1], [1, 0]], index=[1, 2, 3])

    # Кандидат совпадает только с историей первого пользователя.
    actual = semantic.add_features(rows, history, vectors)
    assert actual.positive_max.tolist() == [0, 1]
    assert actual.index.tolist() == [9, 4]

    # Любая строка из будущего должна остановить расчёт.
    history.loc[0, "part"] = "target"
    with pytest.raises(ValueError):
        semantic.add_features(rows, history, vectors)


def test_align_by_id_and_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """При изменении каталога переиспользуются только совпадающие ID и тексты."""
    # Старые эмбеддинги лежат в обратном порядке, один текст изменился.
    folder = tmp_path / "e28_1"
    folder.mkdir()
    monkeypatch.setattr(semantic.config, "PROCESSED", tmp_path)
    monkeypatch.setattr(semantic.config, "SOURCE", tmp_path)
    catalog = tmp_path / "anime.csv"
    catalog.write_text("anime_id,description\n1,a\n2,b\n3,\n", encoding="utf-8")
    vectors = np.zeros((2, 384))
    vectors[:, 0] = [2, 1]
    np.savez(folder / "vectors.npz", items=[2, 1], texts=["old", "a"],
             vectors=vectors, revision=semantic.SBERT_REVISION)

    def fake_encode(texts: pd.Series) -> np.ndarray:
        """Кодирует только изменившийся текст без загрузки модели."""
        assert texts.tolist() == ["b"]
        return np.ones((1, 384))

    # Пустые описания остаются нулевыми.
    monkeypatch.setattr(semantic.embeddings, "encode", fake_encode)
    items = np.array([1, 2, 3])
    aligned = semantic.aligned_vectors(items)
    assert aligned.index.tolist() == [1, 2, 3]
    assert aligned.sum(axis=1).tolist() == [1, 384, 0]


def test_empty_cache_has_no_matches() -> None:
    """Для пустого кеша ни один тайтл не должен обращаться к позиции -1."""
    items = np.array([1, 2])
    texts = pd.Series(["описание", ""])
    cached_ids = pd.Index([], dtype=int)
    cached_texts = np.array([], dtype=str)

    current, previous = semantic.matching_positions(items, texts, cached_ids, cached_texts)
    assert current.size == 0
    assert previous.size == 0
