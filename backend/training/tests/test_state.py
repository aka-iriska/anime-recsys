from datetime import datetime, timezone

from training.s1_protocol.timeline import state

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
T1 = datetime(2026, 1, 2, tzinfo=timezone.utc)


def at(day: int) -> datetime:
    """Момент времени в день day января 2026, UTC."""
    return datetime(2026, 1, day, tzinfo=timezone.utc)


def test_parse_event_recognizes_every_real_template():
    """Каждый из 22 реальных шаблонов событий истории распознаётся (не None)."""
    descriptions = [
        "Добавлено в список", "Удалено из списка", "Запланировано", "Смотрю", "Отложено",
        "Брошено", "Пересматриваю", "Просмотрено", "Просмотрено и оценено на <b>10</b>",
        "Оценено на <b>6</b>", "Изменена оценка c <b>9</b> на <b>10</b>", "Отменена оценка",
        "Просмотрен 1-й эпизод", "Просмотрены 845-й и 846-й эпизоды",
        "Просмотрены 10-й, 11-й и 12-й эпизоды", "Просмотрены с 7-го по 11-й эпизоды",
        "Просмотрено 9 эпизодов", "Просмотрены 4 эпизода", "Просмотрен 21 эпизод",
        "Просмотрены все эпизоды", "Сброшено число эпизодов", "Просмотрен фильм",
    ]
    for description in descriptions:
        assert state.parse_event(description, total_episodes=12) is not None, description


def test_parse_event_rejects_unknown_text():
    """Текст вне известных шаблонов не распознаётся (None), а не падает."""
    assert state.parse_event("Какой-то новый текст события", total_episodes=12) is None


def test_episode_events_take_the_maximum_number_not_an_increment():
    """Номер серии - кумулятивный максимум в тексте, а не прибавка к прежнему значению."""
    assert state.parse_event("Просмотрен 847-й эпизод", None).episodes == 847
    assert state.parse_event("Просмотрены 845-й и 846-й эпизоды", None).episodes == 846
    assert state.parse_event("Просмотрены с 7-го по 11-й эпизоды", None).episodes == 11
    assert state.parse_event("Просмотрены 10-й, 11-й и 12-й эпизоды", None).episodes == 12


def test_all_episodes_event_uses_catalog_total_or_noop_if_unknown():
    """"Просмотрены все эпизоды" берёт число серий из каталога; без него - событие без изменений."""
    assert state.parse_event("Просмотрены все эпизоды", total_episodes=24).episodes == 24
    change = state.parse_event("Просмотрены все эпизоды", total_episodes=None)
    assert change is not None and change.episodes is None


def test_episode_progress_does_not_change_status():
    """Просмотр серии не меняет статус, даже если он сейчас "отложено" (как в реальных данных)."""
    changes = [
        state.parse_event("Отложено", None),
        state.parse_event("Просмотрен 5-й эпизод", None),
    ]
    result = state.replay(changes)
    assert result.status == "on_hold"
    assert result.episodes == 5


def test_added_alone_gives_planned_status():
    """Только "Добавлено в список" без других событий - статус planned (подтверждено на данных)."""
    result = state.replay([state.parse_event("Добавлено в список", None)])
    assert result.status == "planned"
    assert result.episodes == 0
    assert result.score == 0


def test_removed_clears_the_entry_entirely():
    """"Удалено из списка" стирает статус, серии и оценку."""
    changes = [
        state.parse_event("Смотрю", None),
        state.parse_event("Просмотрен 5-й эпизод", None),
        state.parse_event("Оценено на <b>8</b>", None),
        state.parse_event("Удалено из списка", None),
    ]
    result = state.replay(changes)
    assert result == state.ListState(status=None, episodes=0, score=0)


def test_score_change_and_cancel():
    """Оценка меняется "Изменена оценка", обнуляется "Отменена оценка"."""
    changes = [
        state.parse_event("Оценено на <b>9</b>", None),
        state.parse_event("Изменена оценка c <b>9</b> на <b>10</b>", None),
    ]
    assert state.replay(changes).score == 10
    changes.append(state.parse_event("Отменена оценка", None))
    assert state.replay(changes).score == 0


def test_completed_with_score_sets_both_fields():
    """"Просмотрено и оценено на N" одновременно ставит статус completed и оценку N."""
    result = state.replay([state.parse_event("Просмотрено и оценено на <b>7</b>", None)])
    assert result.status == "completed"
    assert result.score == 7


def test_state_at_replays_history_strictly_before_cutoff():
    """state_at учитывает событие, только если оно раньше cutoff (не включая сам момент cutoff)."""
    history = [(at(1), "Смотрю"), (at(5), "Просмотрено")]
    result, unknown = state.state_at(history, snapshot=None, total_episodes=None, cutoff=at(5))
    assert result.status == "watching"
    assert unknown == 0

    result, unknown = state.state_at(history, snapshot=None, total_episodes=None, cutoff=at(6))
    assert result.status == "completed"


def test_state_at_counts_unknown_events_without_failing():
    """Нераспознанные события не прерывают сборку состояния и считаются отдельно."""
    history = [(at(1), "Смотрю"), (at(2), "Загадочное новое событие")]
    result, unknown = state.state_at(history, snapshot=None, total_episodes=None, cutoff=at(3))
    assert result.status == "watching"
    assert unknown == 1


def test_state_at_uses_snapshot_when_it_predates_cutoff():
    """Снимок, не менявшийся после cutoff, берётся как есть - без разбора истории."""
    snapshot = (T0, "completed", 24, 9)
    result, unknown_events = state.state_at(history=[], snapshot=snapshot, total_episodes=None, cutoff=T1)
    assert result == state.ListState(status="completed", episodes=24, score=9)
    assert unknown_events == 0


def test_state_at_ignores_snapshot_that_changed_after_cutoff():
    """Снимок, изменённый после cutoff, не используется - состояние строится по истории."""
    snapshot = (at(10), "completed", 24, 9)
    history = [(at(1), "Смотрю")]
    result, unknown_events = state.state_at(history, snapshot=snapshot, total_episodes=None, cutoff=at(5))
    assert result.status == "watching"
    assert result.score == 0
    assert unknown_events == 0
