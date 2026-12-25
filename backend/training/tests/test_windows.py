import pandas as pd

from training.s1_protocol.timeline import windows
from training.s1_protocol.timeline.state import EventChange, ListState


def test_window_bounds_are_three_consecutive_three_month_windows():
    """A, B и C идут подряд по 3 месяца, C заканчивается в момент latest_event."""
    latest = pd.Timestamp("2026-12-16 22:14:43", tz="UTC")
    bounds = windows.window_bounds(latest)
    a_start, a_end = bounds["A"]
    b_start, b_end = bounds["B"]
    c_start, c_end = bounds["C"]
    assert a_end == b_start
    assert b_end == c_start
    assert c_end == latest
    assert a_start == pd.Timestamp("2026-03-16 22:14:43", tz="UTC")


def test_import_day_dates_flags_only_busy_days():
    """День импорта - у пользователя больше LABELS.import_day_events событий за календарный день."""
    busy_day = ["2026-01-01T00:00:00+00:00"] * (windows.LABELS.import_day_events + 1)
    quiet_day = ["2026-01-02T00:00:00+00:00"] * 3
    history = pd.DataFrame({
        "user_id": [1] * len(busy_day) + [1] * len(quiet_day),
        "event_at": pd.to_datetime(busy_day + quiet_day, utc=True),
    })
    flagged = windows.import_day_dates(history)
    assert (1, pd.Timestamp("2026-01-01").date()) in flagged
    assert (1, pd.Timestamp("2026-01-02").date()) not in flagged


def test_above_and_below_usual_use_relative_mean_when_scale_known():
    """При известной шкале (>= min_explicit_for_mean оценок) порог - средняя пользователя."""
    assert windows.is_above_usual(8, user_mean=7.0) is True
    assert windows.is_above_usual(7, user_mean=7.0) is False
    assert windows.is_below_usual(6, user_mean=7.0) is True
    assert windows.is_below_usual(7, user_mean=7.0) is False
    assert windows.is_below_usual(0, user_mean=7.0) is False


def test_above_and_below_usual_use_absolute_threshold_when_scale_unknown():
    """При неизвестной шкале (user_mean=None) порог - 8-10 и 1-4 (LABELS)."""
    assert windows.is_above_usual(8, user_mean=None) is True
    assert windows.is_above_usual(7, user_mean=None) is False
    assert windows.is_below_usual(4, user_mean=None) is True
    assert windows.is_below_usual(5, user_mean=None) is False


def test_response_label_negative_beats_completed():
    """Низкая оценка (ниже обычного) - негатив, даже если статус completed."""
    state = ListState(status="completed", episodes=12, score=3)
    assert windows.response_label(state, user_mean=7.0) == windows.NEGATIVE


def test_response_label_equal_to_mean_is_r2_not_r3():
    """Оценка, равная средней, даёт r=2 (как в плане), а не r=3."""
    state = ListState(status="completed", episodes=12, score=7)
    assert windows.response_label(state, user_mean=7.0) == 2


def test_response_label_above_mean_is_r3():
    """Оценка выше средней - r=3."""
    state = ListState(status="completed", episodes=12, score=9)
    assert windows.response_label(state, user_mean=7.0) == 3


def test_response_label_completed_without_score_is_r2():
    """Досмотрено без оценки - r=2."""
    state = ListState(status="rewatching", episodes=12, score=0)
    assert windows.response_label(state, user_mean=7.0) == 2


def test_response_label_watching_enough_episodes_is_r1():
    """Смотрит, episodes > min_episodes_started, не брошено - r=1."""
    state = ListState(status="watching", episodes=5, score=0)
    assert windows.response_label(state, user_mean=None) == 1


def test_response_label_watching_too_few_episodes_is_unknown():
    """Смотрит, но серий <= min_episodes_started - неизвестно (None)."""
    state = ListState(status="watching", episodes=2, score=0)
    assert windows.response_label(state, user_mean=None) is None


def test_response_label_dropped_early_is_unknown_not_negative():
    """Брошено до min_episodes_negative_drop серий - неизвестно, не негатив."""
    state = ListState(status="dropped", episodes=2, score=0)
    assert windows.response_label(state, user_mean=None) is None


def test_response_label_dropped_late_is_negative():
    """Брошено после min_episodes_negative_drop и больше серий - негатив."""
    state = ListState(status="dropped", episodes=3, score=0)
    assert windows.response_label(state, user_mean=None) == windows.NEGATIVE


def test_response_label_planned_or_on_hold_without_progress_is_unknown():
    """В планах или отложено без прогресса - неизвестно."""
    assert windows.response_label(ListState(status="planned"), user_mean=None) is None
    assert windows.response_label(ListState(status="on_hold"), user_mean=None) is None
    assert windows.response_label(ListState(status=None), user_mean=None) is None


def test_is_response_trigger_covers_finish_rate_drop_and_start():
    """Триггер ответа: статус completed/dropped/watching/rewatching, оценка или прогресс > 0."""
    assert windows.is_response_trigger(EventChange(status="completed")) is True
    assert windows.is_response_trigger(EventChange(status="dropped")) is True
    assert windows.is_response_trigger(EventChange(status="watching")) is True
    assert windows.is_response_trigger(EventChange(score=5)) is True
    assert windows.is_response_trigger(EventChange(episodes=3)) is True


def test_is_response_trigger_excludes_planned_added_and_episode_reset():
    """Добавление в список, "в планах" и сброс серий в 0 - не триггер ответа."""
    assert windows.is_response_trigger(EventChange(added=True)) is False
    assert windows.is_response_trigger(EventChange(status="planned")) is False
    assert windows.is_response_trigger(EventChange(status="on_hold")) is False
    assert windows.is_response_trigger(EventChange(episodes=0)) is False
