from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

import pandas as pd

from core.settings import FEEDBACK

# статусы записи списка на Shikimori
WATCHING = "watching"
PLANNED = "planned"
COMPLETED = "completed"
ON_HOLD = "on_hold"
DROPPED = "dropped"
REWATCHING = "rewatching"
STATUSES = (WATCHING, PLANNED, COMPLETED, ON_HOLD, DROPPED, REWATCHING)

# досмотренное: пересматриваемое пользователь тоже уже досмотрел
FINISHED = (COMPLETED, REWATCHING)


@dataclass(frozen=True)
class ListEntry:
    """Одна запись списка пользователя.

    :cvar anime_id: Аниме.
    :cvar status: Один из STATUSES.
    :cvar score: Оценка 1-10; 0 - оценки нет (не «не понравилось»).
    :cvar favourite: Аниме в избранном.
    """

    anime_id: int
    status: str
    score: int = 0
    favourite: bool = False


@dataclass(frozen=True)
class UserSignals:
    """Список пользователя, разложенный по политике меток.

    :cvar positives: anime_id позитивов по порядку записей: по ним строятся вектор и признаки.
    :cvar negatives: anime_id явных негативов: похожее на них лента понижает.
    :cvar seen: anime_id всех записей: их лента не показывает.
    :cvar favourites: anime_id избранного.
    :cvar below_mean: anime_id с оценкой ниже средней оценки пользователя (правило E12): retrieval
        EASE отталкивает похожее на них и не считает их позитивами.
    """

    positives: list[int]
    negatives: list[int]
    seen: set[int]
    favourites: list[int]
    below_mean: list[int] = field(default_factory=list)


def is_low_score(score: int) -> bool:
    """Оценка низкая: поставлена и не выше FEEDBACK.low_score.

    :param score: Оценка 0-10.
    :returns: True для 1..FEEDBACK.low_score.
    """
    return 0 < score <= FEEDBACK.low_score


def is_negative(entry: ListEntry) -> bool:
    """Явный негатив: брошено или низкая оценка при любом статусе.

    :param entry: Запись списка.
    :returns: True, если запись говорит «не понравилось».
    """
    return entry.status == DROPPED or is_low_score(entry.score)


def is_positive(entry: ListEntry) -> bool:
    """Позитив: досмотрено без низкой оценки (0 или выше FEEDBACK.low_score).

    :param entry: Запись списка.
    :returns: True, если запись говорит «понравилось».
    """
    return entry.status in FINISHED and not is_low_score(entry.score)


def _low_score_mask(score: pd.Series) -> pd.Series:
    """Отмечает низкие явные оценки, исключая нулевые значения."""
    return (score > 0) & (score <= FEEDBACK.low_score)


def liked_mask(status: pd.Series, score: pd.Series) -> pd.Series:
    """Позитив для каждой строки таблицы - то же правило, что is_positive, для обучения.

    :param status: Статус каждой строки.
    :param score: Оценка 0-10 каждой строки.
    :returns: Булева маска той же длины.
    """
    finished = status.isin(FINISHED)
    low = _low_score_mask(score)
    return finished & ~low


def disliked_mask(status: pd.Series, score: pd.Series) -> pd.Series:
    """Явный негатив для каждой строки таблицы - то же правило, что is_negative.

    :param status: Статус каждой строки.
    :param score: Оценка 0-10 каждой строки.
    :returns: Булева маска той же длины.
    """
    dropped = status.eq(DROPPED)
    low = _low_score_mask(score)
    return dropped | low


def below_mean_mask(user_id: pd.Series, score: pd.Series, margin: float = 0.0) -> pd.Series:
    """Негатив по шкале пользователя: оценка ниже его средней оценки больше чем на margin.

    Средняя считается по явным оценкам (не 0) переданных строк, поэтому передавать нужно только
    строки, известные модели. Если явных оценок меньше FEEDBACK.min_explicit_for_mean, шкала
    неизвестна, и негатив - оценка от 1 до FEEDBACK.low_score.

    :param user_id: Пользователь каждой строки.
    :param score: Оценка 0-10 каждой строки.
    :param margin: Насколько ниже средней должна быть оценка.
    :returns: Булева маска той же длины.
    """
    # средняя и число явных оценок пользователя
    explicit = score.where(score > 0)
    by_user = explicit.groupby(user_id)
    user_mean = by_user.transform("mean")
    user_n = by_user.transform("count")
    known_scale = user_n >= FEEDBACK.min_explicit_for_mean

    # шкала известна - сравниваем со средней, иначе - с абсолютным порогом
    relative = explicit < user_mean - margin
    absolute = _low_score_mask(score)
    return (known_scale & relative) | (~known_scale & absolute)


def below_mean_entries(entries: Collection[ListEntry]) -> list[int]:
    """Аниме списка с оценкой ниже средней оценки пользователя - то же правило, что below_mean_mask.

    :param entries: Записи списка одного пользователя (без повторов).
    :returns: anime_id в порядке записей.
    """
    if not entries:
        return []
    values = [entry.score for entry in entries]
    scores = pd.Series(values)
    user = pd.Series(0, index=scores.index)
    below = below_mean_mask(user, scores)
    return [e.anime_id for e, is_below in zip(entries, below) if is_below]


def _latest_entries(entries: Iterable[ListEntry]) -> dict[int, ListEntry]:
    """Оставляет последнюю запись каждого аниме в порядке последних упоминаний."""
    latest = {}
    for entry in entries:
        # Повторный ключ должен переместиться в конец словаря.
        latest.pop(entry.anime_id, None)
        latest[entry.anime_id] = entry
    return latest


def split_entries(entries: Iterable[ListEntry]) -> UserSignals:
    """Раскладывает список на позитивы, негативы, просмотренное и избранное.

    Статусы «смотрю», «в планах» и «отложено» нейтральны при отсутствии низкой оценки.
    Если аниме встречается дважды, действует последняя запись.

    :param entries: Записи списка.
    :returns: UserSignals.
    """
    # Учитываем изменения статуса, оценки и избранного до расчёта средней.
    latest = _latest_entries(entries)
    unique = latest.values()

    # раскладываем по политике меток
    positives = [e.anime_id for e in unique if is_positive(e)]
    negatives = [e.anime_id for e in unique if is_negative(e)]
    favourites = [e.anime_id for e in unique if e.favourite]
    seen = set(latest)
    below_mean = below_mean_entries(unique)
    return UserSignals(
        positives=positives,
        negatives=negatives,
        seen=seen,
        favourites=favourites,
        below_mean=below_mean,
    )
