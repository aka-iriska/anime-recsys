import numpy as np
import pandas as pd

from training.s2_candidates.text import content


def test_idf_counts_catalog_titles_once() -> None:
    """Повторы тегов и тайтлы вне каталога не влияют на IDF."""
    tags = pd.DataFrame({"anime_id": [1, 1, 1, 2, 4], "tag": ["a", "a", "b", "a", "b"]})
    items = np.array([1, 2, 3])
    binary = content.binary_tags(items, tags)
    vectors = content.tfidf_vectors(binary)

    # У первого тайтла два разных тега, у третьего нет тегов.
    expected = 1 + np.log(4 / np.array([3, 2]))
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(vectors.toarray(), [expected, [1, 0], [0, 0]])

    # Пустой профиль не создаёт произвольный список рекомендаций.
    liked = np.array([0])
    scores = content.cosine_scores(vectors, liked)
    np.testing.assert_allclose(scores, [1, expected[0], 0])
    empty = np.array([2])
    missing = content.cosine_scores(vectors, empty)
    assert np.isneginf(missing).all()


def test_jaccard_averages_pairwise_similarity() -> None:
    """Непересекающийся позитив входит в среднее, тайтл без тегов пропускается."""
    items = np.arange(4)
    tags = pd.DataFrame({"anime_id": [0, 0, 1, 2, 2], "tag": ["a", "b", "c", "a", "d"]})
    binary = content.binary_tags(items, tags)

    # У кандидата 2 с первым позитивом один общий тег из трёх, со вторым ни одного.
    liked = np.array([0, 1, 3])
    scores = content.jaccard_scores(binary, liked)
    np.testing.assert_allclose(scores, [0.5, 0.5, 1 / 6, 0])

    # Если у всех позитивов отсутствуют теги, сходство неизвестно.
    empty = np.array([3])
    missing = content.jaccard_scores(binary, empty)
    assert np.isneginf(missing).all()


def test_hybrid_deduplicates_and_backfills() -> None:
    """Повтор в первых позициях не занимает место, при нехватке возвращается хвост EASE."""
    base = np.array([1, 2, 3, 4])
    similar = np.array([1, 5, 6])
    assert content.hybrid(base, similar, 2) == [1, 2, 5, 6]
    assert content.hybrid(base, similar[:2], 2) == [1, 2, 5, 3]


def test_evaluate_excludes_planned_and_counts_swaps() -> None:
    """Оба генератора исключают планы, а гибрид учитывает потерю и новое попадание."""
    items = np.arange(103)
    values = np.where(items % 102 == 0, "a", "b")
    tags = pd.DataFrame({"anime_id": items, "tag": values})
    history = pd.DataFrame({"user_id": [7, 7], "anime_id": [0, 1], "r": [3, None]})
    targets = pd.DataFrame({"user_id": [7, 7], "anime_id": [101, 102]})

    # При равенстве баллов EASE порядок определяется ID.
    binary = content.binary_tags(items, tags)
    weights = np.zeros((103, 103))
    result = content.evaluate(history, targets, items, weights, binary)
    for top in result.candidates:
        assert len(set(top)) == 100
        assert not {0, 1}.intersection(top)

    # Оба гибрида меняют один позитив на другой.
    results = result.set_index("model")
    for model in ["hybrid", "hybrid_jaccard"]:
        mixed = results.loc[model]
        assert mixed.added == mixed.lost == 1
        assert mixed.recall == 0.5
