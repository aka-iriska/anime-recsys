from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core import logs
from core.labels import below_mean_mask
from core.settings import PROTOCOL
from training.s1_protocol.holdout import store
from training.s1_protocol.matrix import build_matrix
from training.s2_candidates import ease
from training.s2_candidates.config import EASE

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


def split_signals(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Позитивы и негативы по правилу E12: оценка ниже средней пользователя - негатив, не позитив.

    :param rows: Строки, известные модели (user_id, anime_id, score, is_positive).
    :returns: (позитивы, негативы).
    """
    negative = below_mean_mask(rows["user_id"], rows["score"])
    positives = rows[rows["is_positive"] & ~negative]
    negatives = rows[negative]
    return positives, negatives


@dataclass(frozen=True)
class MalPrior:
    """Предобученный на MAL EASE: к нему тянутся веса аниме, которые знает MAL.

    :cvar weights: Матрица B0 (n_items, n_items).
    :cvar known: Маска (n_items,): у аниме есть позитивы в MAL.
    """

    weights: np.ndarray
    known: np.ndarray


def fit_mal_prior(table: pd.DataFrame, item_ids: np.ndarray) -> MalPrior:
    """EASE только по train-пользователям другого сайта (PROTOCOL.extra_train_from).

    :param table: Таблица взаимодействий (v4: с колонкой source).
    :param item_ids: Отсортированные anime_id каталога.
    :returns: MalPrior.
    """
    train = table[table["split"] == "train"]
    other = train[train["source"] != PROTOCOL.feed_source]
    positives, _ = split_signals(other)

    # совместные просмотры MAL и EASE по ним
    matrix, _ = build_matrix(positives, item_ids)
    gram = ease.gram_matrix(matrix)
    weights = ease.fit_ease(gram, EASE.prior_regularization)

    # аниме, о которых MAL что-то знает (у новых аниме B0 пустой)
    positive_ids = positives["anime_id"].to_numpy()
    known_ids = np.unique(positive_ids)
    known = np.isin(item_ids, known_ids)
    known_count = known.sum()
    logger.info("априор MAL: аниме с сигналом %d из %d", known_count, len(item_ids))
    return MalPrior(weights=weights, known=known)


def fit(rows: pd.DataFrame, item_ids: np.ndarray, prior: MalPrior) -> np.ndarray:
    """EASE по строкам пользователей сайта ленты с априором MAL.

    Столбцы аниме, которые знает MAL, тянутся к B0 с силой EASE.prior_strength; столбцы остальных
    (вышедших после снимка MAL) - обычный EASE с λ = EASE.regularization.

    :param rows: Строки train-пользователей сайта ленты, на которых учимся (любой статус).
    :param item_ids: Отсортированные anime_id каталога.
    :param prior: Результат fit_mal_prior.
    :returns: Матрица весов B (n_items, n_items).
    """
    positives, _ = split_signals(rows)
    matrix, _ = build_matrix(positives, item_ids)
    gram = ease.gram_matrix(matrix)

    # своя сила для каждого столбца: к B0 или к нулю
    per_column = np.where(prior.known, EASE.prior_strength, EASE.regularization)
    weights = ease.fit_ease(gram, per_column, prior=prior.weights)
    logs.matrix(logger, "EASE с априором MAL", weights)
    return weights


def score(weights: np.ndarray, liked: np.ndarray, disliked: np.ndarray) -> np.ndarray:
    """Баллы всех аниме для пользователя по его позитивам и негативам.

    :param weights: Результат fit.
    :param liked: Номера столбцов позитивов (без оценок ниже средней).
    :param disliked: Номера столбцов негативов.
    :returns: Вектор формы (n_items,).
    """
    return ease.score_history(weights, liked, disliked, EASE.negative_weight)


def feed_train_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Строки train-пользователей сайта ленты (без MAL).

    :param table: Таблица взаимодействий.
    :returns: Строки split == "train" пользователей PROTOCOL.feed_source.
    """
    train = table[table["split"] == "train"]
    return store.feed_rows(train)
