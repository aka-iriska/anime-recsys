from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from core import config, logs

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


def load_anime() -> pd.DataFrame:
    """Сырые поля аниме, из которых строятся признаки (по одной строке на anime_id).

    Сознательно не загружаем score, status, episodes_aired: это текущее состояние сайта,
    на момент рекомендации его не было (утечка из будущего).

    :returns: DataFrame с колонками anime_id, kind, rating, origin, episodes, duration,
        aired_on, studio_id (первая студия аниме; у части аниме студии нет - NaN).
    """
    anime = pd.read_csv(
        config.SOURCE / "anime.csv",
        usecols=["anime_id", "kind", "rating", "origin", "episodes", "duration", "aired_on"],
    )

    # первая студия каждого аниме
    anime_studios = pd.read_csv(config.SOURCE / "anime_studios.csv")
    first_studio = anime_studios.groupby("anime_id")["studio_id"].first()
    first_studio = first_studio.rename("studio_id")
    return anime.merge(first_studio, left_on="anime_id", right_index=True, how="left")


def anime_features(anime: pd.DataFrame) -> pd.DataFrame:
    """Признаки аниме для ранжирования: одинаковы для всех пользователей.

    Числовые: год выхода, число серий, длительность серии и общая длительность в минутах
    (0 в исходных полях означает «нет данных», поэтому заменяется на NaN). Категориальные
    (строки, пропуск - "unknown"): тип, возрастной рейтинг, первоисточник, первая студия.

    :param anime: Результат load_anime (anime_id, kind, rating, origin, episodes, duration,
        aired_on, studio_id).
    :returns: DataFrame с индексом anime_id: year, episodes, duration, total_minutes, kind,
        rating, origin, studio.
    """
    # Привязываем строки к идентификаторам независимо от исходного индекса.
    anime_ids = anime["anime_id"].to_numpy()
    index = pd.Index(anime_ids, name="anime_id")
    features = pd.DataFrame(index=index)

    # год выхода - первые 4 символа даты начала показа
    year_text = anime["aired_on"].str[:4]
    year = pd.to_numeric(year_text, errors="coerce")
    features["year"] = year.to_numpy()

    # 0 серий или 0 минут - это пропуск данных, а не настоящий ноль
    episode_counts = anime["episodes"].replace(0, np.nan)
    durations = anime["duration"].replace(0, np.nan)
    episodes = episode_counts.to_numpy(dtype=float)
    duration = durations.to_numpy(dtype=float)
    features["episodes"] = episodes
    features["duration"] = duration

    # сколько минут займёт просмотр целиком
    features["total_minutes"] = episodes * duration

    # категориальные признаки CatBoost закодирует сам; ему нужны строки без пропусков
    for column in ("kind", "rating", "origin"):
        values = anime[column].fillna("unknown")
        text = values.astype(str)
        features[column] = text.to_numpy()
    studio = anime["studio_id"].map(studio_name)
    features["studio"] = studio.to_numpy()
    logs.table(logger, "признаки аниме (одинаковы для всех пользователей)", features)
    return features


def studio_name(studio_id: float) -> str:
    """Студия как категория для CatBoost: id строкой, пропуск - "unknown".

    :param studio_id: id студии (NaN, если студии нет).
    :returns: Строка.
    """
    if pd.isna(studio_id):
        return "unknown"
    identifier = int(studio_id)
    return str(identifier)


CATEGORICAL_FEATURES: list[str] = ["kind", "rating", "origin", "studio"]

# темы Shikimori, которые на деле не тема сюжета: ярлык качества не надоедает, как 105-й исэкай
NOT_THEMES: tuple[str, ...] = ("Award Winning",)


def load_anime_themes() -> pd.DataFrame:
    """Темы Shikimori каждого аниме (исэкай, школа, меха, гарем...) без жанров и демографии.

    Жанры и темы лежат в одной таблице anime_genres, различает их genres.kind. Ярлыки из
    NOT_THEMES темой не считаются.

    :returns: DataFrame с колонками anime_id, theme_id (у аниме может быть несколько тем или ни одной).
    """
    genres = pd.read_csv(config.SOURCE / "genres.csv")
    anime_genres = pd.read_csv(config.SOURCE / "anime_genres.csv")

    # id тем без ярлыков
    is_theme = (genres["kind"] == "theme") & ~genres["name"].isin(NOT_THEMES)
    theme_ids = genres.loc[is_theme, "genre_id"]

    # пары «аниме, его тема»
    themes = anime_genres[anime_genres["genre_id"].isin(theme_ids)]
    themes = themes.rename(columns={"genre_id": "theme_id"})
    return themes.reset_index(drop=True)


def categorical_as_text(features: pd.DataFrame) -> pd.DataFrame:
    """Категориальные колонки - обычные строки, пропуск - "unknown".

    CatBoost не принимает NaN в категориальных признаках. Одна функция для обучения и выдачи:
    так модель в сервисе получает категории в том же виде, что при обучении.

    :param features: Таблица признаков.
    :returns: Копия таблицы, где колонки из CATEGORICAL_FEATURES приведены к строкам.
    """
    features = features.copy()
    categorical = features.columns.intersection(CATEGORICAL_FEATURES)
    for column in categorical:
        # pandas хранит пропуски в строковых колонках особым значением: превращаем их в "unknown"
        values = features[column].astype("object")
        is_present = values.notna()
        values = values.where(is_present, "unknown")
        text = values.astype(str)
        features[column] = text.to_numpy(dtype=object)
    return features
