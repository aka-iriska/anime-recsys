import numpy as np
import pandas as pd

from training.s2_candidates.text import content, embeddings


def test_pool_tokens_excludes_padding() -> None:
    """Заполнение не влияет на направление вектора, пустая строка остаётся нулевой."""
    hidden = np.array([[[3, 0], [0, 4], [99, 99]], [[1, 2], [3, 4], [5, 6]]], dtype=np.float32)
    mask = np.array([[1, 1, 0], [0, 0, 0]])

    # Сумма реальных векторов равна (3, 4), её длина равна пяти.
    actual = embeddings.pool_tokens(hidden, mask)
    np.testing.assert_allclose(actual, [[0.6, 0.8], [0.0, 0.0]])


def test_sbert_excludes_history_and_empty_descriptions() -> None:
    """Пустое описание не вытесняет отрицательное сходство, планы исключаются."""
    items = np.arange(5)
    profile = pd.DataFrame({"anime_id": [0, 1], "r": [2, None]})
    tags = pd.DataFrame({"anime_id": items, "tag": "a"})
    binary = content.binary_tags(items, tags)
    vectors = content.tfidf_vectors(binary)
    weights = np.zeros((5, 5))
    semantic = np.array([[1, 0], [1, 0], [0, 0], [-1, 0], [0, 1]], dtype=float)

    # Гибрид добирает недостающие позиции из списка EASE.
    lists = content.candidate_lists(profile, items, weights, binary, vectors, semantic)
    assert lists["sbert"] == [4, 3]
    assert lists["hybrid_sbert"] == [4, 3, 2]


def test_descriptions_follow_catalog(tmp_path, monkeypatch) -> None:
    """При очистке сохраняется видимый текст ссылки и порядок ID каталога."""
    monkeypatch.setattr(embeddings.config, "SOURCE", tmp_path)
    source = tmp_path / "anime.csv"
    source.write_text("anime_id,description\n1,[anime=99]Текст[/anime] <b>здесь</b>\n2,\n", encoding="utf-8")

    # Проверяем пропуски и перестановку строк.
    items = np.array([2, 1, 3])
    texts = embeddings.descriptions(items)
    assert texts.tolist() == ["", "Текст здесь", ""]
