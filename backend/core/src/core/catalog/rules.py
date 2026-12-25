from __future__ import annotations

import logging

import pandas as pd

from core.labels import COMPLETED
from core.logs import num
from core.settings import PROTOCOL

logger = logging.getLogger(__name__)


def build_catalog(anime: pd.DataFrame, rates: pd.DataFrame) -> set[int]:
    """Отбирает тайтлы разрешённых типов с достаточным числом досмотров.

    :param anime: Таблица с колонками anime_id и kind.
    :param rates: Взаимодействия обучающей выборки.
    :returns: Идентификаторы тайтлов, прошедших оба условия.
    """
    # Ограничиваем каталог допустимыми типами тайтлов.
    allowed_kind = anime["kind"].isin(PROTOCOL.kept_kinds)
    allowed_ids = set(anime.loc[allowed_kind, "anime_id"])

    # Для порога каталога учитываем только статус completed.
    completed = rates.loc[rates["status"] == COMPLETED]
    counts = completed.groupby("anime_id").size()
    threshold = PROTOCOL.min_completed_per_anime
    popular_ids = set(counts.index[counts >= threshold])
    catalog = allowed_ids & popular_ids

    # Показываем, сколько тайтлов прошло каждый фильтр.
    sizes = [len(catalog), len(allowed_ids), len(popular_ids)]
    total, by_kind, by_count = [num(size) for size in sizes]
    logger.info(
        "каталог: %s аниме (подходящий тип: %s, не меньше %d completed: %s)",
        total,
        by_kind,
        threshold,
        by_count,
    )
    return catalog


def restrict_to_catalog(rates: pd.DataFrame, catalog: set[int]) -> pd.DataFrame:
    """Возвращает копию взаимодействий только для тайтлов каталога."""
    allowed = rates["anime_id"].isin(catalog)
    return rates.loc[allowed].copy()
