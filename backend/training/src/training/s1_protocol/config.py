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


@dataclass(frozen=True)
class LabelSettings:
    """Пороги градуированной метки r и окон (docs/redesign_plan.md, раздел "Метка"/"Разбиение").

    Прототип части 2 редизайна: настройки локальны этапу, пока новая метка не заменила
    core.labels в выдаче. Переедут в core.settings вместе с этой заменой.

    :cvar min_episodes_started: От скольких просмотренных серий "смотрит" уже ответ (r=1).
    :cvar min_episodes_negative_drop: От скольких серий брошенное - явный негатив, а не неизвестно.
    :cvar min_explicit_for_mean: Минимум явных оценок пользователя, чтобы считать его шкалу известной.
    :cvar high_score_unknown_scale: Порог "оценка выше обычного" при неизвестной шкале (включительно).
    :cvar low_score_unknown_scale: Порог "оценка ниже обычного" при неизвестной шкале (включительно).
    :cvar import_day_events: С какого числа событий пользователя за календарный день - день импорта.
    :cvar window_months: Длина окна A/B/C в месяцах.
    """

    min_episodes_started: int = 2
    min_episodes_negative_drop: int = 3
    min_explicit_for_mean: int = 5
    high_score_unknown_scale: int = 8
    low_score_unknown_scale: int = 4
    import_day_events: int = 50
    window_months: int = 3


LABELS = LabelSettings()
