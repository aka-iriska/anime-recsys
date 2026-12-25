from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from core import logs
from serving.domain.candidates import EaseParams, EaseRetrieval
from training.s1_protocol.holdout import store
from training.s2_candidates import mal_prior
from training.s2_candidates.config import EASE

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


def fit_ease_retrieval(table: pd.DataFrame, rows: pd.DataFrame, item_ids: np.ndarray) -> EaseRetrieval:
    """EASE с априором MAL (E15) по строкам сайта ленты в виде, который понимает выдача.

    :param table: Таблица взаимодействий (из неё берутся train-пользователи MAL для априора).
    :param rows: Строки пользователей сайта ленты, на которых учимся.
    :param item_ids: Отсортированные anime_id каталога.
    :returns: EaseRetrieval.
    """
    prior = mal_prior.fit_mal_prior(table, item_ids)
    weights = mal_prior.fit(rows, item_ids, prior)
    params = EaseParams(negative_weight=EASE.negative_weight)
    user_count = rows["user_id"].nunique()
    users = logs.num(user_count)
    logger.info("EASE: пользователей сайта ленты %s", users)
    return EaseRetrieval(weights, params)


def fit_retrieval(table: pd.DataFrame, catalog: np.ndarray, everyone: bool) -> tuple[EaseRetrieval, np.ndarray]:
    """Итоговый retrieval EASE с априором MAL для выдачи или симуляции.

    :param table: Таблица взаимодействий из config.INTERACTIONS.
    :param catalog: anime_id каталога.
    :param everyone: True - учиться на всех пользователях (выдача), False - только на train (симуляция,
        финальная проверка: модель не должна видеть спрятанные ответы).
    :returns: (retrieval, отсортированные anime_id каталога).
    """
    item_ids = np.sort(catalog)
    rows = table if everyone else table[table["split"] == "train"]

    # EASE: пользователи сайта ленты, MAL - только через априор
    feed_rows = store.feed_rows(rows)
    retrieval = fit_ease_retrieval(table, feed_rows, item_ids)
    return retrieval, item_ids
