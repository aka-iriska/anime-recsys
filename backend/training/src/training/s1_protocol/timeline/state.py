from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

SCORE_SET_RE = re.compile(r"^Оценено на <b>(\d+)</b>$")
SCORE_CHANGED_RE = re.compile(r"^Изменена оценка c <b>\d+</b> на <b>(\d+)</b>$")
COMPLETED_WITH_SCORE_RE = re.compile(r"^Просмотрено и оценено на <b>(\d+)</b>$")
EPISODE_NUMBER_RE = re.compile(r"\d+")


@dataclass(frozen=True)
class EventChange:
    """Разобранное изменение одного события истории; None-поле - событие его не меняет.

    :cvar added: Запись создаётся, если её ещё нет (статус становится planned).
    :cvar removed: Запись исчезает целиком.
    :cvar status: Новый статус.
    :cvar score: Новая оценка (0 - оценки нет).
    :cvar episodes: Новый кумулятивный номер просмотренной серии.
    """

    added: bool = False
    removed: bool = False
    status: str | None = None
    score: int | None = None
    episodes: int | None = None


@dataclass(frozen=True)
class ListState:
    """Состояние одной записи списка пользователя на момент среза.

    :cvar status: Один из core.labels.STATUSES; None - записи нет (не добавлена или удалена).
    :cvar episodes: Просмотрено серий (кумулятивно).
    :cvar score: Оценка 0-10; 0 - оценки нет.
    """

    status: str | None
    episodes: int = 0
    score: int = 0


# события с фиксированным текстом (без чисел) -> готовое изменение состояния
EXACT_EVENTS = {
    "Добавлено в список": EventChange(added=True),
    "Удалено из списка": EventChange(removed=True),
    "Запланировано": EventChange(status="planned"),
    "Смотрю": EventChange(status="watching"),
    "Отложено": EventChange(status="on_hold"),
    "Брошено": EventChange(status="dropped"),
    "Пересматриваю": EventChange(status="rewatching"),
    "Просмотрено": EventChange(status="completed"),
    "Отменена оценка": EventChange(score=0),
    "Сброшено число эпизодов": EventChange(episodes=0),
    "Просмотрен фильм": EventChange(episodes=1),
}

SCORE_EVENTS = (
    (COMPLETED_WITH_SCORE_RE, "completed"),
    (SCORE_SET_RE, None),
    (SCORE_CHANGED_RE, None),
)


def parse_score(description: str) -> EventChange | None:
    """Извлекает новую оценку и статус при одновременном завершении просмотра."""
    for pattern, status in SCORE_EVENTS:
        match = pattern.match(description)
        if match:
            value = match.group(1)
            score = int(value)
            return EventChange(status=status, score=score)
    return None


def parse_episode_numbers(description: str) -> int | None:
    """Наибольший номер серии в тексте события о просмотре (конец диапазона/списка серий).

    :param description: Текст события.
    :returns: Номер серии или None, если в тексте нет чисел.
    """
    numbers = [int(value) for value in EPISODE_NUMBER_RE.findall(description)]
    return max(numbers) if numbers else None


def parse_progress(description: str, total_episodes: int | None) -> EventChange | None:
    """Распознаёт просмотр всего тайтла, серии, списка или диапазона серий."""
    if description == "Просмотрены все эпизоды":
        return EventChange(episodes=total_episodes)
    if not description.startswith("Просмотрен") or "эпизод" not in description:
        return None

    # Для диапазона или списка берём последнюю просмотренную серию.
    episodes = parse_episode_numbers(description)
    if episodes is None:
        return None
    return EventChange(episodes=episodes)


def parse_event(description: str, total_episodes: int | None) -> EventChange | None:
    """Разбирает текст события истории в изменение состояния записи списка.

    Статус и прогресс по сериям меняются независимо: событие о просмотре серии не меняет
    статус, даже если формально запись сейчас "отложено" (подтверждено на реальных данных).

    :param description: Текст события (колонка description в user_anime_history.csv).
    :param total_episodes: Число серий аниме, для события "Просмотрены все эпизоды"; None,
        если неизвестно (тогда событие распознано, но не меняет episodes).
    :returns: EventChange, либо None, если текст не распознан ни одним известным шаблоном.
    """
    # Сначала обрабатываем события с фиксированным текстом.
    if description in EXACT_EVENTS:
        return EXACT_EVENTS[description]

    # Событие оценки может одновременно менять статус.
    rating = parse_score(description)
    if rating is not None:
        return rating

    return parse_progress(description, total_episodes)


def replay(changes: list[EventChange]) -> ListState:
    """Состояние записи списка после всех изменений по порядку.

    :param changes: Разобранные события одной пары пользователь-аниме, в хронологическом порядке.
    :returns: Итоговое состояние.
    """
    state = ListState(status=None)
    for change in changes:
        if change.removed:
            state = ListState(status=None)
            continue

        # после удаления новое "Добавлено в список" снова даёт planned
        status = change.status if change.status is not None else state.status
        if change.added and status is None:
            status = "planned"

        episodes = change.episodes if change.episodes is not None else state.episodes
        score = change.score if change.score is not None else state.score
        state = ListState(status=status, episodes=episodes, score=score)
    return state


def state_at(
    history: list[tuple[datetime, str]],
    snapshot: tuple[datetime, str, int, int] | None,
    total_episodes: int | None,
    cutoff: datetime,
) -> tuple[ListState, int]:
    """Состояние одной записи списка на момент cutoff.

    Если снимок не менялся после cutoff (snapshot.updated_at < cutoff), берёт его как есть:
    часть истории не покрывает такие старые изменения статуса (см. 01_data_labels). Иначе
    прогоняет события истории строго до cutoff (событие ровно в cutoff не считается случившимся).

    :param history: События (event_at, description) одной пары пользователь-аниме, по времени.
    :param snapshot: (updated_at, status, episodes, score) строки user_anime_rates для этой пары,
        или None, если пары там нет.
    :param total_episodes: Число серий этого аниме; None, если неизвестно.
    :param cutoff: Момент среза.
    :returns: (состояние, число нераспознанных событий до cutoff).
    """
    if snapshot is not None and snapshot[0] < cutoff:
        _, status, episodes, score = snapshot
        return ListState(status=status, episodes=episodes, score=score), 0

    changes = []
    unknown = 0
    for event_at, description in history:
        if event_at >= cutoff:
            break
        change = parse_event(description, total_episodes)
        if change is None:
            unknown += 1
            continue
        changes.append(change)
    return replay(changes), unknown
