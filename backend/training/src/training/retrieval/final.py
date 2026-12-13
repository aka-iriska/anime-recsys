from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from core import logs
from core.settings import EASE, RETRIEVAL
from serving.retrieval import ALS, AlsParams, AlsRetrieval, EaseParams, EaseRetrieval, Retrieval
from training.interactions import store
from training.interactions.matrix import build_matrix
from training.retrieval import als, ease_mal

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


def fit_als_retrieval(rows: pd.DataFrame, item_ids: np.ndarray) -> AlsRetrieval:
    """iALS по позитивам переданных строк в виде, который понимает выдача.

    :param rows: Строки пользователей, на которых учимся (любой статус).
    :param item_ids: Отсортированные anime_id каталога.
    :returns: AlsRetrieval.
    """
    positives = rows[rows["is_positive"]]
    matrix, _ = build_matrix(positives, item_ids)
    confidence = als.build_confidence_matrix(matrix)
    model = als.fit_als(confidence, RETRIEVAL.factors)
    params = AlsParams(alpha=RETRIEVAL.alpha, regularization=RETRIEVAL.regularization, factors=RETRIEVAL.factors)
    logger.info("iALS: пользователей %s", logs.num(matrix.shape[0]))
    return AlsRetrieval(model.item_factors, params)


def fit_ease_retrieval(table: pd.DataFrame, rows: pd.DataFrame, item_ids: np.ndarray) -> EaseRetrieval:
    """EASE с априором MAL (E15) по строкам сайта ленты в виде, который понимает выдача.

    :param table: Таблица взаимодействий (из неё берутся train-пользователи MAL для априора).
    :param rows: Строки пользователей сайта ленты, на которых учимся.
    :param item_ids: Отсортированные anime_id каталога.
    :returns: EaseRetrieval.
    """
    prior = ease_mal.fit_mal_prior(table, item_ids)
    weights = ease_mal.fit(rows, item_ids, prior)
    params = EaseParams(negative_weight=EASE.negative_weight)
    logger.info("EASE: пользователей сайта ленты %s", logs.num(rows["user_id"].nunique()))
    return EaseRetrieval(weights, params)


def fit_retrieval(table: pd.DataFrame, catalog: np.ndarray, everyone: bool) -> tuple[Retrieval, np.ndarray]:
    """Итоговый retrieval (RETRIEVAL.model) для выдачи или симуляции.

    :param table: Таблица взаимодействий из config.INTERACTIONS.
    :param catalog: anime_id каталога.
    :param everyone: True - учиться на всех пользователях (выдача), False - только на train (симуляция,
        финальная проверка: модель не должна видеть спрятанные ответы).
    :returns: (retrieval, отсортированные anime_id каталога).
    """
    item_ids = np.sort(catalog)
    rows = table if everyone else table[table["split"] == "train"]

    # iALS учится на всех пользователях, включая MAL
    if RETRIEVAL.model == ALS:
        retrieval = fit_als_retrieval(rows, item_ids)
        return retrieval, item_ids

    # EASE: пользователи сайта ленты, MAL - только через априор
    feed_rows = store.feed_rows(rows)
    retrieval = fit_ease_retrieval(table, feed_rows, item_ids)
    return retrieval, item_ids
