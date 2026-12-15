from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from core import config, logs
from core.catalog import anime, franchise, history
from core.settings import EASE, PROTOCOL, RANKING, RERANK, RETRIEVAL, as_manifest
from serving.artifacts import (
    RANKER_ARTIFACTS,
    RERANK_ARTIFACTS,
    RETRIEVAL_ARTIFACTS,
    RankerArtifacts,
    save_ranker,
    save_rerank,
)
from serving.retrieval import save_retrieval
from training.interactions import store
from training.ranking import model as rk
from training.retrieval.final import fit_retrieval
from training.retrieval.popularity import item_popularity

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
    n_with = logs.num(int(posters["poster_url"].notna().sum()))
    logger.info("постеры: %s из %s аниме каталога", n_with, logs.num(len(item_ids)))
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
    return named.groupby("anime_id")["russian"].agg(", ".join).rename("genres")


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
    logger.info("retrieval %s: аниме %s, сохранено в %s", retrieval.name, logs.num(len(item_ids)), RETRIEVAL_ARTIFACTS)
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
    ranker_manifest = {**manifest, "train_lists": int(train["user_id"].nunique()), "train_rows": len(train),
                       "ranking_data": config.RANKING_DATA.name, "settings": as_manifest(ranking=RANKING)}
    save_ranker(RANKER_ARTIFACTS, ranker, ranker_manifest)
    logger.info("CatBoost: %d признаков, связей %s, сохранено в %s", len(columns), logs.num(len(links)), RANKER_ARTIFACTS)


def export_rerank(table: pd.DataFrame, item_ids: np.ndarray, manifest: dict) -> None:
    """Сохраняет данные и настройки правил ленты: приквелы, франшизы, популярность, темы (models/rerank_v0).

    :param table: Таблица взаимодействий из config.INTERACTIONS.
    :param item_ids: anime_id каталога по возрастанию.
    :param manifest: Общая сводка сборки.
    """
    catalog_ids = set(item_ids.tolist())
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
    logger.info("правила ленты: приквелы у %s аниме, сохранено в %s", logs.num(len(prequels)), RERANK_ARTIFACTS)


def main() -> None:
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


if __name__ == "__main__":
    # подробные логи по шагам; уровень - переменная окружения RECSYS_LOG_LEVEL (по умолчанию INFO, таблицы - DEBUG)
    logs.enable()
    main()
