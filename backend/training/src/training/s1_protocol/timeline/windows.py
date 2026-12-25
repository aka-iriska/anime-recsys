from __future__ import annotations

from datetime import datetime

import pandas as pd

from core.labels import FINISHED
from training.s1_protocol.config import LABELS
from training.s1_protocol.timeline.state import EventChange, ListState

# градации r по redesign_plan.md; отрицательная метка возвращается отдельным значением NEGATIVE
NEGATIVE = -1


def window_bounds(latest_event: datetime) -> dict[str, tuple[datetime, datetime]]:
    """Границы окон A, B (валидация) и C (тест) по LABELS.window_months до конца данных.

    :param latest_event: Момент последнего события истории (конец данных).
    :returns: {"A": (начало, конец), "B": (...), "C": (...)}, окна полуоткрытые [начало, конец).
    """
    offset = pd.DateOffset(months=LABELS.window_months)
    c_end = latest_event
    c_start = c_end - offset
    b_end, b_start = c_start, c_start - offset
    a_end, a_start = b_start, b_start - offset
    return {"A": (a_start, a_end), "B": (b_start, b_end), "C": (c_start, c_end)}


def import_day_dates(history: pd.DataFrame) -> set[tuple[int, pd.Timestamp]]:
    """Пары (user_id, дата), где у пользователя больше LABELS.import_day_events событий за день.

    День импорта - массовый перенос списка; его события входят в состояние на дату, но не
    бывают ответами окна (docs/redesign_plan.md, раздел "Разбиение").

    :param history: Таблица с колонками user_id и event_at (datetime, часовой пояс неважен).
    :returns: Множество (user_id, дата) дней импорта.
    """
    dates = history["event_at"].dt.date
    counts = history.groupby(["user_id", dates]).size()
    return set(counts[counts > LABELS.import_day_events].index)


def is_known_scale(explicit_count: int) -> bool:
    """Шкала оценок пользователя известна: явных оценок не меньше LABELS.min_explicit_for_mean.

    :param explicit_count: Число явных (score > 0) оценок пользователя до момента среза.
    :returns: True, если среднюю можно использовать как порог "выше/ниже обычного".
    """
    return explicit_count >= LABELS.min_explicit_for_mean


def is_above_usual(score: int, user_mean: float | None) -> bool:
    """Оценка выше обычного для пользователя: выше его средней, либо 8-10 при неизвестной шкале.

    :param score: Явная оценка ответа (1-10); 0, если оценки нет.
    :param user_mean: Средняя явная оценка пользователя до t, либо None - шкала неизвестна.
    :returns: True, если условие выполнено.
    """
    if score == 0:
        return False
    if user_mean is None:
        return score >= LABELS.high_score_unknown_scale
    return score > user_mean


def is_below_usual(score: int, user_mean: float | None) -> bool:
    """Оценка ниже обычного: ниже его средней, либо 1-4 при неизвестной шкале.

    :param score: Явная оценка ответа (1-10); 0, если оценки нет.
    :param user_mean: Средняя явная оценка пользователя до t, либо None - шкала неизвестна.
    :returns: True, если условие выполнено.
    """
    if score == 0:
        return False
    if user_mean is None:
        return score <= LABELS.low_score_unknown_scale
    return score < user_mean


def is_negative_response(state: ListState, user_mean: float | None) -> bool:
    """Считает негативом оценку ниже обычной или отказ после порога просмотра."""
    if is_below_usual(state.score, user_mean):
        return True
    enough_episodes = state.episodes >= LABELS.min_episodes_negative_drop
    return state.status == "dropped" and enough_episodes


def response_label(final_state: ListState, user_mean: float | None) -> int | None:
    """Метка r ответа по состоянию на конец окна (docs/redesign_plan.md, таблица "Метка").

    Порядок проверок важен: негатив сильнее r=3 и r=2 (оценка ниже обычного перевешивает
    факт "досмотрено"), а r=3 - сильнее r=2 (оценка, равная средней, даёт r=2, не r=3).

    :param final_state: training.s1_protocol.timeline.state.ListState на конец окна.
    :param user_mean: Средняя явная оценка пользователя до начала окна, либо None.
    :returns: 3, 2, 1, NEGATIVE или None (неизвестно).
    """
    # Негатив имеет приоритет даже для досмотренного тайтла.
    if is_negative_response(final_state, user_mean):
        return NEGATIVE

    # Выбираем самое сильное подтверждение интереса.
    if is_above_usual(final_state.score, user_mean):
        return 3
    if final_state.status in FINISHED:
        return 2
    if final_state.status == "watching" and final_state.episodes > LABELS.min_episodes_started:
        return 1
    return None


def is_response_trigger(change: EventChange) -> bool:
    """Событие делает аниме ответом окна: досмотрено, оценено, брошено или начато.

    "Начато" - прогресс по сериям (> 0: сброс в 0 не считается) или переход в watching/rewatching.
    Добавление в список, "в планах" и "отложено" сами по себе ответом не делают.

    :param change: training.s1_protocol.timeline.state.EventChange одного события.
    :returns: True, если событие относится к одной из этих категорий.
    """
    if change.status in ("completed", "dropped", "watching", "rewatching"):
        return True
    if change.score is not None:
        return True
    return bool(change.episodes)
