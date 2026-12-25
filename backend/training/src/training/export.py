from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from core import config, logs
from core.catalog import anime, franchise, history
from core.settings import PROTOCOL, RERANK, RETRIEVAL, as_manifest
from serving.domain.models import RankerArtifacts
from serving.infrastructure.artifacts import (
    RANKER_ARTIFACTS,
    RERANK_ARTIFACTS,
    RETRIEVAL_ARTIFACTS,
    save_ranker,
    save_rerank,
)
from serving.infrastructure.retrieval import save_retrieval
from training.s1_protocol.holdout import store
from training.s2_candidates.config import EASE
from training.s2_candidates.fit import fit_retrieval
from training.s2_candidates.popularity import item_popularity
from training.s3_ranker import model as rk
from training.s3_ranker.config import RANKING

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


def load_posters(item_ids: np.ndarray) -> pd.DataFrame:
    """Ссылки на постеры аниме каталога из config.POSTERS (если файл скачан).

    Файл собирает examples/parse_posters.py в репозитории shikimori-parse. Без него лента
    работает, просто без картинок.

    :param item_ids: anime_id каталога.
    :returns: DataFrame с колонками anime_id, poster_url (превью для ленты), poster_main_url
        (крупнее, для карточки); пустой, если файла нет.
    """
    columns = ["anime_id", "poster_url", "poster_main_url"]
    if not config.POSTERS.exists():
        logger.warning("нет %s: лента будет без постеров (см. shikimori-parse, parse_posters.py)", config.POSTERS)
        return pd.DataFrame(columns=columns)
    posters = pd.read_csv(config.POSTERS, usecols=["anime_id", "preview_url", "main_url"])
    posters = posters.rename(columns={"preview_url": "poster_url", "main_url": "poster_main_url"})
    posters = posters[posters["anime_id"].isin(item_ids)]
    poster_count = posters["poster_url"].count()
    n_with = logs.num(poster_count)
    total = logs.num(item_ids.size)
    logger.info("постеры: %s из %s аниме каталога", n_with, total)
    return posters[columns]


def genre_names(item_ids: np.ndarray) -> pd.Series:
    """Жанры каждого аниме каталога одной строкой для карточки: «Сёнен, Экшен, ...».

    :param item_ids: anime_id каталога.
    :returns: Series с индексом anime_id и строкой русских названий жанров.
    """
    anime_genres = history.load_anime_genres()
    anime_genres = anime_genres[anime_genres["anime_id"].isin(item_ids)]
    names = pd.read_csv(config.SOURCE / "genres.csv", usecols=["genre_id", "russian"])
    named = anime_genres.merge(names, on="genre_id")
    grouped = named.groupby("anime_id")["russian"]
    genres = grouped.agg(", ".join)
    return genres.rename("genres")


def anime_directory(item_ids: np.ndarray) -> pd.DataFrame:
    """Справочник аниме каталога для ленты, карточки и поиска.

    :param item_ids: anime_id каталога.
    :returns: DataFrame с колонками anime_id, name, russian, kind, aired_on, episodes, genres,
        poster_url, poster_main_url; строки по возрастанию anime_id.
    """
    source = pd.read_csv(config.SOURCE / "anime.csv",
                         usecols=["anime_id", "name", "russian", "kind", "aired_on", "episodes"])
    directory = source[source["anime_id"].isin(item_ids)].sort_values("anime_id")

    # жанры одной строкой и ссылки на постеры
    genres = genre_names(item_ids)
    directory = directory.merge(genres, left_on="anime_id", right_index=True, how="left")
    posters = load_posters(item_ids)
    directory = directory.merge(posters, on="anime_id", how="left")
    logs.table(logger, "справочник аниме для выдачи", directory)
    return directory


def export_retrieval(table: pd.DataFrame, catalog: np.ndarray, manifest: dict) -> np.ndarray:
    """Обучает итоговый retrieval (RETRIEVAL.model) на всех пользователях и сохраняет models/retrieval_v0.

    Для оценки так делать нельзя (модель увидит спрятанные ответы), но итоговая модель для выдачи
    должна учиться на всех данных. Поэтому её качество меряем не на ней, а по протоколу (E05, E16).

    :param table: Таблица взаимодействий из config.INTERACTIONS.
    :param catalog: Массив anime_id каталога.
    :param manifest: Общая сводка сборки (дата, данные, seed).
    :returns: anime_id каталога по возрастанию - порядок номеров аниме retrieval.
    """
    # 1. обучение на всех пользователях с параметрами, выбранными в E05 (iALS) или E15 (EASE)
    retrieval, item_ids = fit_retrieval(table, catalog, everyone=True)

    # 2. сохранение того, что нужно выдаче (без кода обучения и данных пользователей)
    settings = as_manifest(retrieval=RETRIEVAL, ease=EASE)
    retrieval_manifest = {**manifest, "model": retrieval.name, "items": len(item_ids), "settings": settings}
    directory = anime_directory(item_ids)
    save_retrieval(RETRIEVAL_ARTIFACTS, retrieval, item_ids, directory, retrieval_manifest)
    count = logs.num(item_ids.size)
    logger.info("retrieval %s: аниме %s, сохранено в %s", retrieval.name, count, RETRIEVAL_ARTIFACTS)
    return item_ids


def export_ranker(table: pd.DataFrame, item_ids: np.ndarray, manifest: dict) -> None:
    """Обучает CatBoost так же, как при оценке на val и test, и сохраняет models/ranker_v0.

    Модель учится на кандидатах train-пользователей из config.RANKING_DATA (out-of-fold retrieval) -
    это ровно та модель, которую мерили в E07-E09. Вместе с ней сохраняются порядок признаков
    и данные каталога, по которым выдача считает признаки пары для нового пользователя.

    :param table: Таблица взаимодействий из config.INTERACTIONS.
    :param item_ids: anime_id каталога по возрастанию.
    :param manifest: Общая сводка сборки.
    """
    # 1. модель: все train-кандидаты, все признаки (как в final_test)
    data, columns = rk.prepare()
    train = data[data["group"] == "train"]
    train_pool = rk.make_pool(train, columns)
    model = rk.train_ranker(train_pool)

    # 2. признак популярности в том же масштабе, что при обучении: по train-пользователям сайта ленты
    is_train_completed = (table["split"] == "train") & (table["status"] == "completed")
    train_completed = store.feed_rows(table[is_train_completed])
    popularity = item_popularity(train_completed)
    popularity = popularity.reindex(item_ids, fill_value=0.0)

    # 3. данные каталога для признаков пары: только аниме каталога (история и кандидаты - из него)
    raw_anime = anime.load_anime()
    item_features = anime.anime_features(raw_anime)
    item_features = item_features[item_features.index.isin(item_ids)]
    links = franchise.load_anime_links()
    in_catalog = links["source"].isin(item_ids) & links["anime_id"].isin(item_ids)
    links = links[in_catalog]
    genres = history.load_anime_genres()
    genres = genres[genres["anime_id"].isin(item_ids)]

    ranker = RankerArtifacts(model=model, columns=columns, item_features=item_features,
                             popularity=popularity, links=links, genres=genres)
    # Фиксируем объём обучающей выборки и настройки модели.
    train_users = train["user_id"].nunique()
    settings = as_manifest(ranking=RANKING)
    ranker_manifest = {
        **manifest,
        "train_lists": int(train_users),
        "train_rows": len(train),
        "ranking_data": config.RANKING_DATA.name,
        "settings": settings,
    }
    save_ranker(RANKER_ARTIFACTS, ranker, ranker_manifest)
    link_count = logs.num(links.shape[0])
    logger.info("CatBoost: %d признаков, связей %s, сохранено в %s", len(columns), link_count, RANKER_ARTIFACTS)


def export_rerank(table: pd.DataFrame, item_ids: np.ndarray, manifest: dict) -> None:
    """Сохраняет данные и настройки правил ленты: приквелы, франшизы, популярность, темы (models/rerank_v0).

    :param table: Таблица взаимодействий из config.INTERACTIONS.
    :param item_ids: anime_id каталога по возрастанию.
    :param manifest: Общая сводка сборки.
    """
    ids = item_ids.tolist()
    catalog_ids = set(ids)
    prequels = franchise.load_prequels(catalog_ids)
    franchise_of = franchise.load_franchise_names()
    franchise_of = franchise_of[franchise_of.index.isin(item_ids)]

    # популярность для штрафа - по всем пользователям сайта ленты (штраф стандартизуется, масштаб не важен)
    completed = store.feed_rows(table[table["status"] == "completed"])
    popularity = item_popularity(completed)
    popularity = popularity.reindex(item_ids, fill_value=0.0)

    # темы Shikimori аниме каталога - для лимита одной темы на странице
    themes = anime.load_anime_themes()
    themes = themes[themes["anime_id"].isin(item_ids)]
    save_rerank(RERANK_ARTIFACTS, prequels, franchise_of, popularity, themes, RERANK, manifest)
    with_prequels = len(prequels)
    count = logs.num(with_prequels)
    logger.info("правила ленты: приквелы у %s аниме, сохранено в %s", count, RERANK_ARTIFACTS)


def export_all() -> None:
    """Собирает все артефакты выдачи: models/retrieval_v0, models/ranker_v0 и models/rerank_v0."""
    table, catalog = store.load_interactions()
    built_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # общая сводка: когда и из каких данных собрано
    manifest = {"built_at_utc": built_at, "interactions": config.INTERACTIONS.name,
                "source": config.SOURCE.name, "seed": PROTOCOL.seed}
    item_ids = export_retrieval(table, catalog, manifest)
    export_ranker(table, item_ids, manifest)
    export_rerank(table, item_ids, manifest)
    print(f"Saved {RETRIEVAL_ARTIFACTS}, {RANKER_ARTIFACTS} and {RERANK_ARTIFACTS}")
