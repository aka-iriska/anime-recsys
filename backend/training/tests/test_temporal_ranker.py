import numpy as np
import pandas as pd
import pytest

from training.s3_ranker.timeline import temporal_ranker as ranker


def test_aggregates_ignore_zero_ratings_and_reject_future_rows():
    """Нули не портят среднюю, а передача ответов вместо истории запрещена."""
    history = pd.DataFrame({
        "part": "history", "user_id": [1, 1, 2, 3], "anime_id": [1, 2, 3, 3],
        "r": [3, -1, 2, 3], "score": [9, 0, 0, 7],
        "status": ["completed", "dropped", "completed", "completed"],
    })
    rows = pd.DataFrame({"user_id": [1], "anime_id": [3]})
    row = ranker.aggregates(rows, history).iloc[0]
    assert row.user_mean == 9 and row.item_mean == 7
    assert row.history_size == 2 and row.drop_share == 0.5
    assert row.mean_gap == -2 and row.popularity == pytest.approx(np.log(3))
    history.loc[0, "part"] = "target"
    with pytest.raises(ValueError):
        ranker.aggregates(rows, history)


def test_matches_separate_themes_and_studios(tmp_path, monkeypatch):
    """Совпадение студии, темы и жанра считается отдельно и сохраняет порядок кандидатов."""
    monkeypatch.setattr(ranker.config, "SOURCE", tmp_path)
    (tmp_path / "genres.csv").write_text("genre_id,kind\n1,genre\n2,theme\n3,theme\n")
    (tmp_path / "anime_genres.csv").write_text("anime_id,genre_id\n1,1\n1,2\n2,1\n3,1\n3,3\n")
    (tmp_path / "anime_studios.csv").write_text("anime_id,studio_id\n1,5\n3,5\n")
    history = pd.DataFrame({"user_id": [7, 7], "anime_id": [1, 2]})
    rows = pd.DataFrame({"user_id": [7, 7], "anime_id": [3, 4]})
    result = ranker.add_matches(rows, history)
    assert result.loc[0, "genre_match"] == 1
    assert result.loc[0, "theme_match"] == 0
    assert result.loc[0, "studio_match"] == 0.5
    assert pd.isna(result.loc[1, "studio_match"])
    assert not set(ranker.FULL).intersection({"label", "r", "user_id", "anime_id", "order"})
