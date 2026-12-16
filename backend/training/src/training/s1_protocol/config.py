from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationSettings:
    """Оценка: длины списков и критерий успеха итогового списка (E01).

    :cvar ks: Значения k для метрик; 100 - метрика стадии retrieval.
    :cvar accuracy_share: ndcg@10 модели не ниже этой доли от популярности.
    :cvar coverage_factor: coverage@10 модели не меньше, чем во столько раз больше популярности.
    """

    ks: tuple[int, ...] = (10, 20, 100)
    accuracy_share: float = 0.9
    coverage_factor: float = 10.0


EVALUATION = EvaluationSettings()
