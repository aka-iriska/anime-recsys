from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from core import logs
from training.s1_protocol.holdout import protocol

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


def build_matrix(rows: pd.DataFrame, item_ids: np.ndarray) -> tuple[csr_matrix, np.ndarray]:
    """Бинарная матрица «пользователь × аниме» по строкам взаимодействий.

    Общий шаг для офлайн-оценки (train-пользователи) и итоговой модели (все пользователи):
    различается только то, какие строки передаются.

    :param rows: Строки (user_id, anime_id) - обычно позитивы.
    :param item_ids: Отсортированные anime_id каталога (порядок столбцов).
    :returns: (matrix, user_ids): разреженная (CSR) matrix формы (n_users, n_items) из 0.0 и 1.0
        типа float32, строки - отсортированные user_ids. Разреженная, потому что заполнено около 3%
        клеток: плотная при 50 тысячах пользователей заняла бы 1,2 ГБ.
    """
    user_column = rows["user_id"].to_numpy()
    anime_column = rows["anime_id"].to_numpy()
    user_ids = np.sort(np.unique(user_column))

    # номер строки и столбца для каждой пары
    row_index = np.searchsorted(user_ids, user_column)
    column_index = np.searchsorted(item_ids, anime_column)

    # 1 там, где пользователь отметил аниме (повтор пары не суммируется)
    values = np.ones(len(row_index), dtype=np.float32)
    shape = (len(user_ids), len(item_ids))
    matrix = csr_matrix((values, (row_index, column_index)), shape=shape)
    matrix.data[:] = 1.0
    return matrix, user_ids


def build_train_matrix(
    table: pd.DataFrame, catalog: np.ndarray
) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Строит матрицу «пользователь × аниме» по train-пользователям (бинарный позитив is_positive).

    :param table: Таблица взаимодействий из config.INTERACTIONS.
    :param catalog: Массив anime_id допустимого каталога.
    :returns: (matrix, user_ids, item_ids): разреженная matrix формы (n_users, n_items) из 0.0 и 1.0
        типа float32 (см. build_matrix); строки соответствуют отсортированным user_ids, столбцы -
        отсортированным item_ids.
    """
    train = table[(table["split"] == "train") & table["is_positive"]]
    item_ids = np.sort(catalog)
    matrix, user_ids = build_matrix(train, item_ids)
    logs.matrix(logger, "матрица train: пользователи x аниме, 1 = позитив", matrix)
    return matrix, user_ids, item_ids


def build_histories(table: pd.DataFrame, group: str, item_ids: np.ndarray) -> dict[int, np.ndarray]:
    """Для каждого val/test-пользователя собирает индексы его позитивов из input.

    :param table: Таблица взаимодействий из config.INTERACTIONS.
    :param group: 'val' или 'test'.
    :param item_ids: Отсортированный массив anime_id (порядок столбцов матрицы).
    :returns: {user_id: массив индексов столбцов}; позитивы из input
        (protocol.completed_input), спрятанные target сюда не попадают.
    """
    completed = protocol.completed_input(table, group)
    histories = {user_id: np.searchsorted(item_ids, anime_ids) for user_id, anime_ids in completed.items()}

    # размеры историй для лога (только для отладки)
    if logger.isEnabledFor(logging.DEBUG):
        sizes = pd.Series({u: len(h) for u, h in histories.items()}, name="аниме в истории")
        described = sizes.describe().round(1)
        logs.table(logger, f"размер истории {group}-пользователей", described, rows=10)
    return histories
