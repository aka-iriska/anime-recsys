from __future__ import annotations

import logging

import pandas as pd

from core import config, logs

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


def load_anime_genres() -> pd.DataFrame:
    """Жанры, темы и демография каждого аниме (по строке на пару).

    :returns: DataFrame с колонками anime_id, genre_id.
    """
    return pd.read_csv(config.SOURCE / "anime_genres.csv")


def _history_shares(watched: pd.DataFrame, attribute: str, sizes: pd.Series) -> pd.DataFrame:
    """Считает долю истории пользователя с каждым значением признака.

    :param watched: Просмотры с жанрами или типами тайтлов.
    :param attribute: Колонка признака, например genre_id или kind.
    :param sizes: Число тайтлов до раскрытия жанров, индекс user_id.
    :returns: Доля share для каждой пары пользователя и значения признака.
    """
    # Один тайтл может входить сразу в несколько жанров.
    keys = ["user_id", attribute]
    grouped = watched.groupby(keys)
    counts = grouped.size()
    frequencies = counts.reset_index(name="n")

    # Делим на число тайтлов, включая тайтлы без жанров.
    totals = frequencies["user_id"].map(sizes)
    frequencies["share"] = frequencies["n"] / totals
    return frequencies[[*keys, "share"]]


def _genre_matches(pairs: pd.DataFrame, genres: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    """Сводит доли жанров кандидата к среднему и максимуму для каждой уникальной пары.

    :param pairs: Пользователи и кандидаты.
    :param genres: Связи anime_id и genre_id.
    :param shares: Доля каждого жанра в истории пользователя.
    :returns: Таблица с индексом по пользователю и кандидату.
    """
    # Учитываем и жанры, которые пользователь ещё не смотрел.
    unique = pairs.drop_duplicates()
    candidate = unique.merge(genres, on="anime_id")
    candidate = candidate.merge(shares, on=["user_id", "genre_id"], how="left")
    candidate["share"] = candidate["share"].fillna(0.0)
    logs.table(logger, "жанры: каждый жанр кандидата и его доля в истории", candidate)

    # Жанры одного кандидата получают одинаковый вес.
    grouped = candidate.groupby(["user_id", "anime_id"])["share"]
    return grouped.agg(genre_match="mean", genre_max="max")


def genre_features(pairs: pd.DataFrame, history: pd.DataFrame, genres: pd.DataFrame) -> pd.DataFrame:
    """Насколько жанры кандидата типичны для истории пользователя.

    Для каждого жанра пользователя считается доля его истории с этим жанром. Признаки
    кандидата - средняя и наибольшая такая доля по жанрам кандидата.

    :param pairs: Пары (user_id, anime_id): кандидаты.
    :param history: Что пользователь досмотрел и модель «знает» (user_id, anime_id).
    :param genres: Результат load_anime_genres.
    :returns: DataFrame с колонками user_id, anime_id, genre_match, genre_max; строки в том же
        порядке, что pairs; у кандидата без жанров или пользователя без истории - NaN.
    """
    # При пустой истории предпочтения неизвестны для всех кандидатов.
    keys = ["user_id", "anime_id"]
    candidates = pairs[keys]
    if history.empty:
        out = candidates.copy()
        out[GENRE_FEATURES] = float("nan")
        return out

    # Строим жанровый профиль только по известным просмотрам.
    sizes = history.groupby("user_id").size()
    watched = history.merge(genres, on="anime_id")
    shares = _history_shares(watched, "genre_id", sizes)
    logs.table(logger, "жанры: доля истории пользователя с каждым жанром", shares)

    # Возвращаем признаки в исходном порядке, включая повторные пары.
    match = _genre_matches(candidates, genres, shares)
    out = candidates.merge(match, left_on=keys, right_index=True, how="left")

    # пользователь без истории: вкус неизвестен - NaN, а не 0 («жанры не совпали»)
    no_history = ~out["user_id"].isin(history["user_id"])
    out.loc[no_history, GENRE_FEATURES] = float("nan")
    logs.table(logger, "итог: жанровые признаки для каждой пары", out)
    return out


def profile_features(pairs: pd.DataFrame, history: pd.DataFrame, item_features: pd.DataFrame) -> pd.DataFrame:
    """Признаки пользователя по его истории и их сравнение с кандидатом.

    :param pairs: Пары (user_id, anime_id): кандидаты.
    :param history: Что пользователь досмотрел и модель «знает» (user_id, anime_id).
    :param item_features: Результат anime.anime_features (нужны year и kind), индекс anime_id.
    :returns: DataFrame с колонками user_id, anime_id, history_size, mean_year, year_gap,
        kind_share; строки в том же порядке, что pairs.
    """
    # Считаем размер и средний год по тайтлам, найденным в справочнике.
    attributes = item_features[["year", "kind"]]
    watched = history.merge(attributes, left_on="anime_id", right_index=True)
    by_user = watched.groupby("user_id")
    user = by_user.agg(history_size=("anime_id", "size"), mean_year=("year", "mean"))
    logs.table(logger, "профиль: размер истории и средний год у каждого пользователя", user)

    # Считаем долю каждого типа тайтлов в профиле.
    shares = _history_shares(watched, "kind", user["history_size"])
    kinds = shares.rename(columns={"share": "kind_share"})
    logs.table(logger, "профиль: доля каждого типа в истории", kinds)

    # Получаем тип и год кандидата, сохраняя пары без метаданных.
    candidates = pairs[["user_id", "anime_id"]]
    out = candidates.merge(attributes, left_on="anime_id", right_index=True, how="left")

    # признаки пользователя и разница года кандидата со средним годом истории
    out = out.merge(user, left_on="user_id", right_index=True, how="left")
    out["year_gap"] = out["year"] - out["mean_year"]

    # доля типа кандидата в истории; такого типа в истории нет - 0
    out = out.merge(kinds, on=["user_id", "kind"], how="left")
    out["kind_share"] = out["kind_share"].fillna(0.0)
    out = out[["user_id", "anime_id", *PROFILE_FEATURES]]
    logs.table(logger, "итог: признаки профиля для каждой пары", out)
    return out


GENRE_FEATURES: list[str] = ["genre_match", "genre_max"]
PROFILE_FEATURES: list[str] = ["history_size", "mean_year", "year_gap", "kind_share"]
