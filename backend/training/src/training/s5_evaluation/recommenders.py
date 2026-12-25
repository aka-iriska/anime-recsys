from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from serving.domain.recommender import Recommender
from serving.infrastructure.artifacts import (
    RANKER_ARTIFACTS,
    RERANK_ARTIFACTS,
    RETRIEVAL_ARTIFACTS,
    load_ranker,
    load_rerank,
)
from serving.infrastructure.retrieval import load_retrieval
from training.s1_protocol.holdout import store
from training.s2_candidates.fit import fit_retrieval
from training.s5_evaluation.config import REFERENCE_DATE


def train_only_recommender(table: pd.DataFrame, catalog: np.ndarray) -> tuple[Recommender, pd.Series]:
    """Сервис выдачи без утечки: те же классы, что в продукте, но модели не видели пользователей группы.

    Итоговый retrieval из models/retrieval_v0 обучен на всех пользователях (в том числе на спрятанных
    ответах test), поэтому здесь он переобучается на train-пользователях, как в E09.
    CatBoost из models/ranker_v0 и так обучен только на train-кандидатах. Популярность в
    правилах ленты - тоже по train-пользователям.

    :param table: Таблица взаимодействий из config.INTERACTIONS.
    :param catalog: Массив anime_id каталога.
    :returns: (Recommender, число train-зрителей каждого аниме каталога).
    """
    # retrieval по train-пользователям
    retrieval, item_ids = fit_retrieval(table, catalog, everyone=False)

    # справочник, CatBoost, правила - из артефактов выдачи
    _, exported_ids, anime = load_retrieval(RETRIEVAL_ARTIFACTS)
    if not np.array_equal(exported_ids, item_ids):
        raise ValueError("Каталог артефактов не совпадает с каталогом протокола: пересоберите export_models")
    ranker = load_ranker(RANKER_ARTIFACTS)
    rules = load_rerank(RERANK_ARTIFACTS)

    # популярность - число train-зрителей (как признак CatBoost), а не всех пользователей
    is_train_completed = (table["split"] == "train") & (table["status"] == "completed")
    viewers = table[is_train_completed].groupby("anime_id")["user_id"].nunique()
    viewers = viewers.reindex(item_ids, fill_value=0)
    log_counts = np.log1p(viewers)
    popularity = log_counts.astype(float)
    rules = replace(rules, popularity=popularity)
    recommender = Recommender(retrieval, item_ids, anime, ranker, rules)
    return recommender, viewers


def evaluation_recommender() -> tuple[Recommender, pd.DataFrame]:
    """Выдача для офлайн-оценки: retrieval по train (train_only_recommender), «сегодня» - дата сбора списков.

    :returns: (Recommender, таблица взаимодействий).
    """
    table, catalog = store.load_interactions()
    recommender, _ = train_only_recommender(table, catalog)
    recommender.today = REFERENCE_DATE
    return recommender, table
