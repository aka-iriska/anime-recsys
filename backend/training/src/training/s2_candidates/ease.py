from __future__ import annotations

import logging

import numpy as np
from scipy.sparse import csr_matrix

from core import logs

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


def gram_matrix(matrix: csr_matrix) -> np.ndarray:
    """Матрица совместных просмотров G = XᵀX: сколько пользователей отметили оба аниме.

    :param matrix: Бинарная матрица (n_users, n_items) из build_matrix.
    :returns: Плотная симметричная матрица (n_items, n_items) типа float64; на диагонали - число
        пользователей каждого аниме. Память: n_items² × 8 байт (~300 МБ на 6198 аниме).
    """
    gram = (matrix.T @ matrix).toarray()
    return gram.astype(np.float64)


def solve_columns(gram: np.ndarray, regularization: float, prior: np.ndarray | None,
                  columns: np.ndarray) -> np.ndarray:
    """Столбцы матрицы EASE с одной силой регуляризации.

    Для столбца j решаем min ‖x_j - X·b_j‖² + λ‖b_j - b0_j‖² при b_jj = 0. Решение:
    b_j = P·(g_j + λ·b0_j) - μ_j·P·e_j, где P = (G + λI)⁻¹, а μ_j подобран так, чтобы b_jj = 0.
    Без априора (b0 = 0) это обычный EASE: B = I - P·diag(1 / diag(P)).

    :param gram: Результат gram_matrix.
    :param regularization: Сила регуляризации λ.
    :param prior: Априорная матрица B0 (n_items, n_items) или None (тянуть к нулю).
    :param columns: Номера столбцов, которые нужно посчитать.
    :returns: Матрица (n_items, len(columns)).
    """
    n_items = gram.shape[0]
    identity = np.eye(n_items)

    # P = (G + λI)⁻¹ - одна инверсия на все столбцы с этой λ (~5 секунд на 6198 аниме)
    shifted = gram + regularization * identity
    inverse = np.linalg.inv(shifted)
    inverse_columns = inverse[:, columns]

    # решение без ограничения на диагональ: P·(G + λ·B0) = I - λ·P·(I - B0)
    if prior is None:
        free = identity[:, columns] - regularization * inverse_columns
    else:
        free = identity[:, columns] - regularization * (inverse @ (identity[:, columns] - prior[:, columns]))

    # поправка μ_j: обнуляет b_jj (аниме не предсказывает само себя)
    rows = np.arange(columns.size)
    diagonal_free = free[columns, rows]
    diagonal_inverse = inverse_columns[columns, rows]
    correction = diagonal_free / diagonal_inverse
    weights = free - inverse_columns * correction[None, :]
    weights[columns, rows] = 0.0
    return weights


def fit_ease(gram: np.ndarray, regularization: float | np.ndarray, prior: np.ndarray | None = None) -> np.ndarray:
    """EASE (Steck, 2019): линейная модель «аниме → аниме» в замкнутой форме.

    Балл кандидата j для пользователя - сумма весов B[i, j] по аниме i из его истории. B ищется
    так, чтобы по строке матрицы X предсказывать её саму: min ‖X - X·B‖² + λ‖B - B0‖², diag(B) = 0.
    С априором B0 (например, EASE по другим пользователям) веса тянутся не к нулю, а к B0.

    :param gram: Результат gram_matrix (G = XᵀX).
    :param regularization: λ - одно число или вектор (n_items,): своя сила для каждого столбца
        (аниме-кандидата). Столбцы с одинаковой λ считаются одной инверсией.
    :param prior: Априорная матрица B0 (n_items, n_items); None - обычный EASE.
    :returns: Матрица весов B (n_items, n_items) типа float32 с нулевой диагональю.
    """
    n_items = gram.shape[0]
    penalties = np.asarray(regularization, dtype=np.float64)
    strengths = np.broadcast_to(penalties, (n_items,))
    weights = np.zeros((n_items, n_items), dtype=np.float32)

    # столбцы группами по λ: на каждую группу одна инверсия
    for value in np.unique(strengths):
        columns = np.flatnonzero(strengths == value)
        strength = float(value)
        weights[:, columns] = solve_columns(gram, strength, prior, columns)
        logger.debug("EASE: λ = %g для %d столбцов", value, columns.size)

    logs.matrix(logger, "EASE: веса аниме -> аниме", weights)
    return weights


def score_history(weights: np.ndarray, liked: np.ndarray, disliked: np.ndarray, negative_weight: float) -> np.ndarray:
    """Баллы всех аниме для пользователя: сумма строк B по понравившемуся минус по негативам.

    :param weights: Результат fit_ease.
    :param liked: Номера столбцов позитивов пользователя.
    :param disliked: Номера столбцов негативов пользователя.
    :param negative_weight: Во сколько раз негатив отталкивает сильнее, чем позитив притягивает; 0 - не учитывать.
    :returns: Вектор формы (n_items,).
    """
    scores = weights[liked].sum(axis=0)
    if negative_weight > 0 and len(disliked) > 0:
        scores = scores - negative_weight * weights[disliked].sum(axis=0)
    return scores
