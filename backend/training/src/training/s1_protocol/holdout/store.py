from __future__ import annotations

import numpy as np
import pandas as pd

from core import config
from core.settings import PROTOCOL


def load_interactions() -> tuple[pd.DataFrame, np.ndarray]:
    """Читает таблицу взаимодействий и каталог из config.INTERACTIONS.

    :returns: (table, catalog): table с user_id, anime_id, status, is_positive,
        split и т. д.; catalog - массив anime_id допустимых кандидатов.
    """
    table = pd.read_csv(config.INTERACTIONS / "interactions.csv")
    catalog = pd.read_csv(config.INTERACTIONS / "catalog.csv")["anime_id"].to_numpy()
    return table, catalog


def feed_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Строки только пользователей сайта ленты (PROTOCOL.feed_source).

    Пользователи другого сайта (PROTOCOL.extra_train_from) нужны лишь для обучения iALS; примеры
    CatBoost и популярность считаются без них. В таблицах без колонки source все пользователи с
    Shikimori, и они возвращаются целиком.

    :param table: Таблица взаимодействий (или её часть).
    :returns: Те же колонки, только строки пользователей PROTOCOL.feed_source.
    """
    if "source" not in table.columns:
        return table
    return table[table["source"] == PROTOCOL.feed_source]
