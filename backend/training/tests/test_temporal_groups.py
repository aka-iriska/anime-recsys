import numpy as np
import pandas as pd
import pytest

from training.s1_protocol.metrics import graded_ndcg_at_k
from training.s2_candidates import ease
from training.s2_candidates.config import EASE
from training.s3_ranker.timeline.temporal_groups import (
    label_candidates,
    retrieve,
    score_groups,
    training_rows,
    window_candidates,
)


def test_graded_ndcg_uses_all_catalog_answers():
    """Пропущенная двойка влияет на идеал, а тройка на третьем месте даёт 3,5."""
    answers = {10: 1, 20: -1, 30: 3, 40: 2}
    ideal = 7 + 3 / np.log2(3) + 0.5
    assert graded_ndcg_at_k([10, 20, 30], answers, 3) == pytest.approx(4.5 / ideal)
    assert graded_ndcg_at_k([30, 40, 10], answers, 3) == pytest.approx(1)
    assert graded_ndcg_at_k([30], answers, 1) == 1
    assert graded_ndcg_at_k([], answers, 3) == 0
    assert graded_ndcg_at_k([10], {}, 3) == 0
    with pytest.raises(ValueError):
        graded_ndcg_at_k([30, 30], answers, 2)


def test_retrieve_masks_planned_and_breaks_ties():
    """Запланированный лидер исключается, при равном балле выигрывает меньший ID."""
    history = pd.DataFrame({"user_id": [7, 7], "anime_id": [1, 3], "r": [2, None]})
    weights = np.zeros((4, 4))
    weights[0] = [0, 1, 2, 1]
    rows = retrieve(history, [7], np.arange(1, 5), weights)
    assert rows.anime_id.tolist() == [2, 4]
    assert rows.retrieval_rank.tolist() == [1, 2]


def test_window_candidates_keep_catalog_order(monkeypatch):
    """Каталог включает планы, а матрица EASE учитывает только позитивы."""
    history = pd.DataFrame({"user_id": [7, 7, 8], "anime_id": [30, 10, 20], "r": [2, None, 1]})
    positives = history[history.r > 0]

    # Подменяем обучение и проверяем координаты матрицы на входе модели.
    def fixed_weights(gram, regularization):
        """Возвращает фиксированные веса для отсортированного каталога."""
        assert regularization == EASE.regularization
        assert gram.diagonal().tolist() == [0, 1, 1]
        weights = np.zeros((3, 3))
        weights[2, 1] = 0.5
        return weights

    monkeypatch.setattr(ease, "fit_ease", fixed_weights)
    items, rows = window_candidates(history, positives, [7], "B")

    # План и позитив исключены из выдачи, ответов окна в признаках ещё нет.
    assert items.tolist() == [10, 20, 30]
    assert rows.anime_id.tolist() == [20]
    assert rows.retrieval_score.tolist() == [0.5]
    assert rows.group.tolist() == ["B"]
    assert "label" not in rows


def test_missing_hits_are_removed_only_from_training():
    """Пропуски не добавляются в пул и сохраняют нулевой вклад в сквозные метрики."""
    candidates = pd.DataFrame({
        "user_id": [1, 1, 1, 2], "anime_id": [1, 2, 3, 1], "retrieval_rank": [1, 2, 3, 1],
    })
    table = pd.DataFrame({
        "user_id": [1, 1, 1, 2], "anime_id": [1, 2, 4, 4], "part": "target", "r": [-1, 2, 3, 1],
    })
    rows = label_candidates(candidates, table)
    train = training_rows(rows)
    assert train.anime_id.tolist() == [1, 2, 3]
    assert train.label.tolist() == [0, 2, 0]
    assert train.r.iloc[0] == -1 and pd.isna(train.r.iloc[2])
    results = score_groups(rows, table[table.r > 0])
    assert 0 < results["ndcg@10"][0] < results["ceiling@10"][0] < 1
    assert results["ndcg@10"][1] == results["ceiling@10"][1] == 0
