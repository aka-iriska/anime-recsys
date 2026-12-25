import numpy as np
import pandas as pd

from training.s1_protocol.timeline import report, temporal
from training.s2_candidates.temporal_eval import (
    evaluate,
    positive_values,
    profile_scores,
    validation_groups,
    weighted_matrix,
)


def test_weighted_matrix_preserves_pairs():
    """Метки относятся к своим парам даже после сортировки строк и столбцов CSR."""
    data = pd.DataFrame({"user_id": [2, 1, 1], "anime_id": [3, 3, 1], "r": [2, 3, 1]})
    items = np.array([1, 2, 3])
    linear = weighted_matrix(data, items, "linear").toarray()
    root = weighted_matrix(data, items, "sqrt").toarray()
    np.testing.assert_array_equal(linear, [[2, 0, 4], [0, 0, 3]])
    np.testing.assert_allclose(root ** 2, linear)
    np.testing.assert_array_equal(positive_values(data.r, "linear", 0), np.ones(3))


def test_penalty_ignores_unknowns():
    """Негатив вычитает половину строки, неизвестное не даёт вклада."""
    weights = np.eye(4, dtype=np.float32)
    labels = np.array([3, -1, 0, 1])
    scores = profile_scores(weights, np.arange(4), labels, "sqrt", 0.5)
    np.testing.assert_allclose(scores, [2, -0.5, 0, np.sqrt(2)])


def test_catalog_and_answers_use_distinct_cutoffs():
    """Пятый досмотр в начале окна не расширяет каталог, планы исключаются."""
    start = pd.Timestamp("2026-03-01", tz="UTC")
    end = pd.Timestamp("2026-06-01", tz="UTC")
    before = start - pd.Timedelta(days=1)
    anime = pd.DataFrame({"anime_id": [1, 2, 3], "episodes": 12, "kind": "tv"})
    rates = pd.DataFrame({
        "user_id": [1, 2, 3, 4], "anime_id": 1, "score": 0, "episodes": 12,
        "status": "completed", "updated_at": before,
    })
    history = pd.DataFrame({
        "user_id": 5, "anime_id": [1, 2, 2, 3], "event_at": [start, before, start, end],
        "description": ["Просмотрено", "Запланировано", "Просмотрено", "Просмотрено"],
    })
    indexes = report.build_indexes(rates, history, anime)
    table = temporal.build_window(indexes, anime, start, end)
    assert not table.eligible.any()
    answers = table[table.part == "target"]
    assert answers.anime_id.tolist() == [1]
    assert answers.r.tolist() == [2]
    assert table.loc[table.anime_id == 2, "status"].tolist() == ["planned"]


def test_recall_includes_misses_and_masks_known_items():
    """Знакомый лидер исключается, а пользователь с промахом остаётся в среднем."""
    items = np.arange(102)
    history = pd.DataFrame({"user_id": [1, 2], "anime_id": [0, 0]})
    targets = pd.DataFrame({"user_id": [1, 2], "anime_id": [100, 101]})
    result = evaluate(history, targets, items, -items.astype(float))
    assert result["recall@100"] == 0.5
    assert result["users_hit"] == 1
    assert result["coverage@100"] == 100 / 102


def test_warm_users_need_five_catalog_positives():
    """Негатив и неизвестное не входят в пять позитивов, новичков считаем отдельно."""
    table = pd.DataFrame({
        "user_id": [1] * 6 + [2] * 7,
        "anime_id": list(range(6)) + list(range(7)),
        "eligible": True,
        "part": ["history"] * 5 + ["target"] + ["history"] * 6 + ["target"],
        "r": [1, 2, 3, 2, 1, 3, 1, 2, 3, 1, -1, None, 2],
    })
    _, positives, targets, cold = validation_groups(table)
    assert len(positives) == 9
    assert targets.user_id.tolist() == [1]
    assert cold == 1
