from __future__ import annotations

import logging

import pandas as pd

from core import logs
from core.catalog import anime, franchise, history

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)

PAIR_KEYS = ["user_id", "anime_id"]

# Из одной схемы получаем имена и порядок признаков избранного.
FAVOURITE_BASE = [*franchise.FEATURES, *history.GENRE_FEATURES]
FAVOURITE_NAMES = {column: f"fav_{column}" for column in FAVOURITE_BASE}
FAVOURITE_FEATURES = [*FAVOURITE_NAMES.values()]

# группы признаков ранжирования; порядок колонок модели - порядок групп и колонок внутри них
FEATURE_GROUPS: dict[str, list[str]] = {
    "retrieval": ["retrieval_score", "retrieval_rank"],
    "popularity": ["popularity"],
    "anime": ["year", "episodes", "duration", "total_minutes", *anime.CATEGORICAL_FEATURES],
    "franchise": franchise.FEATURES,
    "genres": history.GENRE_FEATURES,
    "profile": history.PROFILE_FEATURES,
    "favourites": FAVOURITE_FEATURES,
}


def group_columns(groups: list[str]) -> list[str]:
    """Колонки-признаки нескольких групп из FEATURE_GROUPS.

    :param groups: Названия групп.
    :returns: Список колонок в порядке групп.
    """
    return [column for name in groups for column in FEATURE_GROUPS[name]]


def favourite_history(history_rows: pd.DataFrame, favourites: pd.DataFrame) -> pd.DataFrame:
    """Избранные аниме пользователя, которые есть в его истории.

    В датасете избранное - итоговое состояние профиля и может содержать спрятанные ответы,
    поэтому берём только то, что пользователь и так досмотрел в известной модели истории.

    :param history_rows: История (user_id, anime_id): для датасета - input, в продукте - вся.
    :param favourites: Избранные аниме (user_id, anime_id).
    :returns: DataFrame с колонками user_id, anime_id: подмножество истории.
    """
    # только избранное, которое есть в истории
    known = history_rows[PAIR_KEYS]
    selected = favourites[PAIR_KEYS].merge(known, on=PAIR_KEYS)
    result = selected.drop_duplicates()
    logs.table(logger, "избранное из истории", result)
    return result


def _history_matches(
    candidates: pd.DataFrame,
    watched: pd.DataFrame,
    links: pd.DataFrame,
    genres: pd.DataFrame,
) -> pd.DataFrame:
    """Сравнивает кандидатов с заданной частью истории по франшизам и жанрам.

    :param candidates: Уникальные пары пользователя и кандидата.
    :param watched: Вся доступная история или только известное избранное.
    :param links: Связи между тайтлами.
    :param genres: Жанры тайтлов.
    :returns: По одной строке с признаками совпадения на каждую пару.
    """
    by_franchise = franchise.franchise_features(candidates, watched, links)
    by_genres = history.genre_features(candidates, watched, genres)
    return by_franchise.merge(by_genres, on=PAIR_KEYS)


def pair_features(
    pairs: pd.DataFrame,
    history_rows: pd.DataFrame,
    favourites: pd.DataFrame,
    item_features: pd.DataFrame,
    links: pd.DataFrame,
    genres: pd.DataFrame,
) -> pd.DataFrame:
    """Признаки пары «пользователь - кандидат»: франшиза, жанры, профиль, избранное.

    Один и тот же код для обучения и для выдачи: в датасете history_rows - input-история
    (без спрятанных ответов), в продукте - вся история пользователя.

    :param pairs: Пары (user_id, anime_id): кандидаты.
    :param history_rows: Что пользователь досмотрел и модель «знает» (user_id, anime_id).
    :param favourites: Избранные аниме пользователей (user_id, anime_id).
    :param item_features: Результат anime.anime_features.
    :param links: Результат franchise.load_anime_links.
    :param genres: Результат history.load_anime_genres.
    :returns: DataFrame с колонками user_id, anime_id и признаками групп franchise, genres,
        profile, favourites; по строке на пару без повторов.
    """
    # Сравниваем каждого кандидата с доступной историей один раз.
    candidates = pairs[PAIR_KEYS].drop_duplicates()
    matches = _history_matches(candidates, history_rows, links, genres)
    profile = history.profile_features(candidates, history_rows, item_features)

    # Оставляем в избранном только тайтлы, известные на момент рекомендации.
    known = favourite_history(history_rows, favourites)
    favourites_match = _history_matches(candidates, known, links, genres)
    favourites_match = favourites_match.rename(columns=FAVOURITE_NAMES)

    # Порядок групп совпадает с FEATURE_GROUPS.
    out = matches.merge(profile, on=PAIR_KEYS)
    out = out.merge(favourites_match, on=PAIR_KEYS)
    logs.table(logger, "признаки пары: франшиза, жанры, профиль, избранное", out)
    return out
