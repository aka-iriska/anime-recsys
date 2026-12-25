from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EASE = "ease_mal"  # EASE с априором MAL: матрица весов «аниме → аниме»


@dataclass(frozen=True)
class EaseParams:
    """Параметры EASE, нужные выдаче.

    :cvar negative_weight: Во сколько раз аниме ниже средней оценки отталкивает кандидатов.
    """

    negative_weight: float


class EaseRetrieval:
    """Retrieval EASE: балл кандидата - сумма весов B[аниме истории, кандидат].

    :cvar name: EASE.
    """

    name = EASE

    def __init__(self, weights: np.ndarray, params: EaseParams):
        """Готовит матрицу весов и длины её строк (для близости аниме).

        :param weights: Матрица B (n_items, n_items) с нулевой диагональю.
        :param params: Параметры EASE.
        """
        self.weights = weights.astype(np.float32)
        self.params = params
        norms = np.linalg.norm(self.weights, axis=1)
        self.row_norms = np.where(norms > 0, norms, 1.0)

    def scores(self, positives: list[int], below_mean: list[int]) -> np.ndarray:
        """Баллы EASE: понравившееся притягивает, оценённое ниже средней отталкивает (правило E12).

        :param positives: Номера позитивов истории; оценённые ниже средней среди них не притягивают.
        :param below_mean: Номера аниме с оценкой ниже средней.
        :returns: Вектор формы (n_items,).
        """
        # Оценки ниже средней исключаем из положительной части профиля.
        negative_columns = set(below_mean)
        liked = [column for column in positives if column not in negative_columns]
        scores = self.weights[liked].sum(axis=0, dtype=np.float64)

        # Сохраняем стабильный порядок суммирования отрицательных вкладов.
        disliked = sorted(negative_columns)
        if disliked and self.params.negative_weight > 0:
            pushed = self.weights[disliked].sum(axis=0, dtype=np.float64)
            scores = scores - self.params.negative_weight * pushed
        return scores

    def similarity(self, rows: list[int], columns: list[int]) -> np.ndarray:
        """Косинус строк B: аниме близки, если «предсказывают» одно и то же.

        :param rows: Номера первых аниме.
        :param columns: Номера вторых аниме.
        :returns: Матрица (len(rows), len(columns)).
        """
        left = self.weights[rows] / self.row_norms[rows, None]
        right = self.weights[columns] / self.row_norms[columns, None]
        return (left @ right.T).astype(np.float64)

    def closest_source(self, history: list[int], candidate: int) -> int:
        """Аниме истории с наибольшим весом к кандидату: именно оно больше всех подняло его балл.

        :param history: Номера аниме истории.
        :param candidate: Номер кандидата.
        :returns: Позиция в history.
        """
        contribution = self.weights[history, candidate]
        position = np.argmax(contribution)
        return int(position)
