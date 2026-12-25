import pandas as pd

from training.s1_protocol.timeline import report, windows


def test_window_label_report_end_to_end_on_small_synthetic_data():
    """Полный конвейер report.py на маленьком синтетическом примере даёт ожидаемые метки."""
    anime = pd.DataFrame({"anime_id": [1, 2, 3], "episodes": [12, 24, None]})

    # пользователь 1: до окна смотрел anime 10 (знает его), в окне - новые 1 (оценит выше
    # обычного), 2 (досмотрит без оценки), 3 (начнёт смотреть)
    rates = pd.DataFrame({
        "user_id": [1, 1, 1, 1],
        "anime_id": [10, 1, 2, 3],
        "score": [7, 9, 0, 0],
        "status": ["completed", "completed", "rewatching", "watching"],
        "episodes": [12, 12, 24, 5],
        "updated_at": pd.to_datetime(
            ["2025-01-01T00:00:00Z", "2026-02-01T00:00:00Z", "2026-02-01T00:00:00Z", "2026-02-01T00:00:00Z"],
            utc=True,
        ),
    })
    history = pd.DataFrame({
        "user_id": [1, 1, 1, 1, 1, 1],
        "anime_id": [10, 1, 1, 2, 3, 3],
        "event_at": pd.to_datetime([
            "2025-01-01T00:00:00Z",
            "2026-01-20T00:00:00Z", "2026-01-20T00:00:01Z",
            "2026-01-20T00:00:00Z",
            "2026-01-20T00:00:00Z", "2026-01-20T00:00:01Z",
        ], utc=True),
        "description": [
            "Просмотрено",
            "Смотрю", "Просмотрено и оценено на <b>9</b>",
            "Пересматриваю",
            "Смотрю", "Просмотрен 5-й эпизод",
        ],
    })

    indexes = report.build_indexes(rates, history, anime)
    bounds = {"A": (pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-03-01", tz="UTC"))}

    reports = report.window_label_report(bounds, indexes)

    counts = reports["A"]
    assert counts[3] == 1
    assert counts[2] == 1
    assert counts[1] == 1
    assert sum(counts.values()) == 3


def test_window_label_report_excludes_import_day_events():
    """Событие в день импорта не делает аниме ответом окна."""
    indexes = report.Indexes(
        rates_by_pair={},
        history_by_pair={(1, 1): [(pd.Timestamp("2026-01-15", tz="UTC"), "Смотрю")]},
        history_by_user={1: [(1, pd.Timestamp("2026-01-15", tz="UTC"), "Смотрю")]},
        pairs_by_user={1: {1}},
        anime_episodes={1: 12},
        import_days={(1, pd.Timestamp("2026-01-15", tz="UTC").date())},
    )
    bounds = {"A": (pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-02-01", tz="UTC"))}

    reports = report.window_label_report(bounds, indexes)

    assert sum(reports["A"].values()) == 0


def test_window_label_report_excludes_already_known_anime():
    """Аниме, уже известное пользователю на начало окна, не становится новым ответом."""
    indexes = report.Indexes(
        rates_by_pair={(1, 1): (pd.Timestamp("2025-01-01", tz="UTC"), "watching", 3, 0)},
        history_by_pair={(1, 1): [(pd.Timestamp("2026-01-15", tz="UTC"), "Просмотрен 6-й эпизод")]},
        history_by_user={1: [(1, pd.Timestamp("2026-01-15", tz="UTC"), "Просмотрен 6-й эпизод")]},
        pairs_by_user={1: {1}},
        anime_episodes={1: 12},
        import_days=set(),
    )
    bounds = {"A": (pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-02-01", tz="UTC"))}

    reports = report.window_label_report(bounds, indexes)

    assert sum(reports["A"].values()) == 0


def test_user_mean_score_requires_minimum_explicit_ratings():
    """Средняя оценка - None, пока явных оценок меньше windows.LABELS.min_explicit_for_mean."""
    few = [8] * (windows.LABELS.min_explicit_for_mean - 1)
    enough = [8] * windows.LABELS.min_explicit_for_mean
    assert report.user_mean_score(few) is None
    assert report.user_mean_score(enough) == 8.0
