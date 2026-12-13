from __future__ import annotations

import logging

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from core import config, logs
from core.settings import RETRIEVAL

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)

INIT_SCALE = 0.01  # разброс случайных начальных векторов


def cell_weights(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Уверенность и цель клеток - так же, как их понимает implicit.

    Позитив (значение > 0): уверенность alpha·значение, цель 1. Негатив (значение < 0):
    уверенность alpha·|значение|, цель 0. Пустая клетка - уверенность 1 и цель 0 (в формулах
    это общий член YᵀY).

    :param values: Значения заполненных клеток строки.
    :returns: (confidence, target).
    """
    confidence = RETRIEVAL.alpha * np.abs(values)
    target = (values > 0).astype(np.float64)
    return confidence, target


def solve_rows(cells: csr_matrix, other: np.ndarray, prior: np.ndarray | None, strength: np.ndarray) -> np.ndarray:
    """Половина шага ALS: векторы всех строк при фиксированных векторах другой стороны.

    Для строки r: (OᵀO + Σ (c - 1)·o oᵀ + (λ + s_r)·I)·v = Σ c·p·o + s_r·v0_r, где сумма по
    заполненным клеткам строки, s_r - сила априора строки (0 - без априора), v0_r - априорный вектор.

    :param cells: Разреженная матрица (n_rows, n_other) значений клеток (см. cell_weights).
    :param other: Векторы другой стороны (n_other, k).
    :param prior: Априорные векторы строк (n_rows, k) или None.
    :param strength: Сила априора каждой строки, форма (n_rows,).
    :returns: Векторы строк (n_rows, k) типа float64.
    """
    n_rows = cells.shape[0]
    k = other.shape[1]
    gram = other.T @ other
    base = gram + RETRIEVAL.regularization * np.eye(k)
    result = np.zeros((n_rows, k))

    # маленькие системы 128 × 128 быстрее решать в одном потоке BLAS
    with threadpool_limits(1):
        for row in range(n_rows):
            # заполненные клетки строки и векторы их «соседей»
            start, end = cells.indptr[row], cells.indptr[row + 1]
            columns = cells.indices[start:end]
            confidence, target = cell_weights(cells.data[start:end])
            neighbours = other[columns]

            # левая и правая части системы
            left = base + (neighbours.T * (confidence - 1)) @ neighbours
            right = (confidence * target) @ neighbours

            # априор: штраф s·‖v - v0‖² тянет вектор к априорному
            if prior is not None and strength[row] > 0:
                left = left + strength[row] * np.eye(k)
                right = right + strength[row] * prior[row]
            result[row] = np.linalg.solve(left, right)
    return result


def fit_prior_als(matrix: csr_matrix, factors: int, item_prior: np.ndarray | None = None,
                  prior_strength: np.ndarray | float = 0.0, init_items: np.ndarray | None = None,
                  iterations: int = RETRIEVAL.iterations) -> tuple[np.ndarray, np.ndarray]:
    """iALS с априором для векторов аниме: штраф s·‖y_i - y0_i‖² вместо одного λ‖y_i‖².

    implicit умеет только тянуть векторы к нулю; здесь векторы аниме тянутся к векторам,
    выученным на другой выборке (предобучение). При силе 0 это обычный iALS (та же функция
    потерь, что у implicit; implicit решает системы приближённо, здесь - точно).

    :param matrix: Значения клеток (n_users, n_items): 1 - позитив, отрицательное - негатив
        (как negatives.signed_matrix).
    :param factors: Длина векторов.
    :param item_prior: Априорные векторы аниме (n_items, factors) или None.
    :param prior_strength: Сила априора: число или вектор (n_items,); 0 у аниме без априора.
    :param init_items: Начальные векторы аниме (тёплый старт); None - случайные.
    :param iterations: Число чередований «пользователи / аниме».
    :returns: (user_factors, item_factors) типа float64.
    """
    n_users, n_items = matrix.shape
    rng = np.random.default_rng(config.SEED)
    strength = np.broadcast_to(np.asarray(prior_strength, dtype=np.float64), (n_items,))
    no_strength = np.zeros(n_users)

    # начальные векторы: случайные или переданные (тёплый старт)
    users = rng.normal(scale=INIT_SCALE, size=(n_users, factors))
    if init_items is None:
        items = rng.normal(scale=INIT_SCALE, size=(n_items, factors))
    else:
        items = np.asarray(init_items, dtype=np.float64).copy()

    # по столбцам удобнее ходить в транспонированной CSR
    by_item = csr_matrix(matrix.T)
    by_user = csr_matrix(matrix)

    # чередуем: пользователи при фиксированных аниме, затем аниме при фиксированных пользователях
    for iteration in range(iterations):
        users = solve_rows(by_user, items, None, no_strength)
        items = solve_rows(by_item, users, item_prior, strength)
        logger.debug("iALS с априором: итерация %d из %d", iteration + 1, iterations)

    logs.matrix(logger, "iALS с априором: векторы аниме", items)
    return users, items
