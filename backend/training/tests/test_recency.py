import numpy as np
import pandas as pd
import pytest

from training.s3_ranker.timeline import recency


def test_ages_drop_import_and_future():
    """Массовый импорт и события начиная с границы не меняют давность."""
    start = pd.Timestamp("2026-03-16 12:00", tz="UTC")
    events = pd.DataFrame({
        "user_id": 1, "anime_id": 7,
        "event_at": [start - pd.Timedelta(days=5)] + [start - pd.Timedelta(days=1)] * 51
        + [start, start + pd.Timedelta(days=1)],
    })
    assert recency.event_ages(events, start).loc[1, 7] == 5


def test_recent_positives_and_unknown_dates():
    """Только недавние позитивы формируют профиль, отсутствие даты сохраняется."""
    rows = pd.DataFrame({"user_id": [1, 1], "anime_id": [3, 4]})
    history = pd.DataFrame({"user_id": [1, 1, 1, 2], "anime_id": [1, 2, 5, 3], "r": [2, 3, -1, 3]})
    ages = history.set_index(recency.KEYS).assign(days=[90, 91, 1, 10]).days
    genres = pd.DataFrame({"anime_id": [1, 2, 3, 4, 5], "genre_id": [1, 2, 1, 2, 2]})
    result = recency.add_recency(rows, history, ages, genres)
    assert result.user_days.tolist() == [1, 1]
    assert result.recent_genre_match.tolist() == [1, 0]
    assert result.recent_positive_users.tolist() == [1, 0]
    assert result.item_days.iloc[0] == 10 and pd.isna(result.item_days.iloc[1])


def test_novel_metric_preserves_position_and_omits_users_without_novel_answers():
    """Знакомый тайтл остаётся на первой позиции, новый получает скидку за вторую."""
    rows = pd.DataFrame({
        "user_id": [1, 1, 2], "anime_id": [1, 2, 1], "label": [3, 1, 2],
        "order": [0, 1, 0], "prequel_completed": [1, 0, 1],
    })
    names = pd.Series({1: "a", 2: "b"}, name="franchise")
    known = pd.MultiIndex.from_tuples([(1, "a"), (2, "a")])
    rows = recency.mark_familiar(rows, known, names)
    targets = rows.rename(columns={"label": "r"})
    scores = recency.measure(rows, targets, targets[~targets.familiar])
    assert scores.loc[1, "outside"] == pytest.approx(1 / np.log2(3))
    assert pd.isna(scores.loc[2, "outside"])
    assert scores.loc[1, "sequel"] == 0.5
