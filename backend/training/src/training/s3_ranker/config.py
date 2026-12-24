from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RankingSettings:
    """Ranking: датасет кандидатов и CatBoost (E06-E07).

    :cvar n_folds: На сколько частей делим train-пользователей (iALS каждой части - без неё).
    :cvar min_completed_per_user: Train-пользователь даёт примеры, если позитивов (is_positive) не меньше.
    :cvar iterations: Число деревьев CatBoost.
    :cvar learning_rate: Темп обучения CatBoost.
    :cvar depth: Глубина деревьев CatBoost.
    :cvar loss: Функция потерь CatBoost для ранжирования внутри списка пользователя.
    """

    n_folds: int = 5
    min_completed_per_user: int = 5
    iterations: int = 500
    learning_rate: float = 0.05
    depth: int = 6
    loss: str = "YetiRank"


RANKING = RankingSettings()

# Одинаковый бюджет на каждое сравнение без подбора по окну B.
TEMPORAL_ITERATIONS = 100
RECENT_DAYS = 90
GRADED_LOSS = "YetiRank:mode=NDCG;top=10;dcg_type=Exp;dcg_denominator=LogPosition"
