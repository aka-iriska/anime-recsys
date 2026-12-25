import pandas as pd

from core.labels import (
    STATUSES,
    ListEntry,
    below_mean_mask,
    disliked_mask,
    is_negative,
    is_positive,
    liked_mask,
    split_entries,
)


def test_policy_splits_positive_negative_and_neutral():
    """Досмотрено без низкой оценки - позитив, брошено и оценка 1-4 - негатив, остальное нейтрально."""
    entries = [
        ListEntry(1, "completed", 0),
        ListEntry(2, "completed", 9, favourite=True),
        ListEntry(3, "completed", 3),
        ListEntry(4, "dropped", 0),
        ListEntry(5, "watching", 0),
        ListEntry(6, "planned", 2),
        ListEntry(7, "rewatching", 5),
    ]
    signals = split_entries(entries)
    assert signals.positives == [1, 2, 7]
    assert signals.negatives == [3, 4, 6]
    assert signals.favourites == [2]
    assert signals.seen == {1, 2, 3, 4, 5, 6, 7}


def test_last_entry_wins():
    """Если аниме записано дважды, действует последняя запись."""
    entries = [
        ListEntry(1, "completed", 8, favourite=True),
        ListEntry(2, "completed", 9),
        ListEntry(1, "dropped", 0),
    ]
    signals = split_entries(entries)
    assert signals.positives == [2]
    assert signals.negatives == [1]
    assert signals.favourites == []


def test_masks_match_entry_rules():
    """Маски для таблиц обучения дают то же, что правила для одной записи в выдаче."""
    # Проверяем каждое сочетание статуса и допустимой оценки.
    entries = [ListEntry(1, status, score) for status in STATUSES for score in range(11)]
    status = pd.Series([entry.status for entry in entries])
    score = pd.Series([entry.score for entry in entries])

    liked = liked_mask(status, score).tolist()
    disliked = disliked_mask(status, score).tolist()
    assert liked == [is_positive(entry) for entry in entries]
    assert disliked == [is_negative(entry) for entry in entries]


def test_below_mean_uses_user_scale():
    """Оценка 7 - негатив у того, кто в среднем ставит 9, и не негатив у того, кто ставит 6."""
    user_id = pd.Series([1] * 5 + [2] * 5 + [3, 3])
    score = pd.Series([9, 9, 10, 10, 7, 6, 6, 5, 6, 7, 3, 8])
    mask = below_mean_mask(user_id, score).tolist()

    # пользователь 1: средняя 9, 7 ниже; пользователь 2: средняя 6, ниже только 5
    assert mask[:5] == [False, False, False, False, True]
    assert mask[5:10] == [False, False, True, False, False]

    # пользователь 3: две оценки, шкала неизвестна - негатив только оценка 1-4
    assert mask[10:] == [True, False]


def test_split_entries_marks_below_user_mean():
    """В сигналах отдельно лежат оценки ниже средней пользователя: при известной шкале это и 6 из 10."""
    scores = [10, 10, 9, 9, 6, 0]
    entries = [ListEntry(anime_id, "completed", score) for anime_id, score in enumerate(scores, start=1)]
    signals = split_entries(entries)
    assert signals.below_mean == [5]
    assert 5 in signals.positives
