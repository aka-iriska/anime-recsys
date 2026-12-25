from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from training.s1_protocol.timeline import windows
from training.s1_protocol.timeline.state import parse_event, state_at


@dataclass(frozen=True)
class Indexes:
    """Предпосчитанные индексы по данным shikimori_v1, нужные для разбора окон.

    :cvar rates_by_pair: (user_id, anime_id) -> (updated_at, status, episodes, score) из снимка.
    :cvar history_by_pair: (user_id, anime_id) -> [(event_at, description), ...] по времени.
    :cvar history_by_user: user_id -> [(anime_id, event_at, description), ...] по времени.
    :cvar pairs_by_user: user_id -> anime_id, с которыми пользователь хоть раз соприкасался.
    :cvar anime_episodes: anime_id -> число серий (None, если неизвестно).
    :cvar import_days: (user_id, дата) дней массового импорта (windows.import_day_dates).
    """

    rates_by_pair: dict
    history_by_pair: dict
    history_by_user: dict
    pairs_by_user: dict
    anime_episodes: dict
    import_days: set


def anime_episode_counts(anime: pd.DataFrame) -> dict[int, int | None]:
    """Число серий каждого аниме каталога; None, если неизвестно.

    :param anime: Таблица anime.csv с колонками anime_id, episodes.
    :returns: {anime_id: episodes}.
    """
    counts = anime.set_index("anime_id")["episodes"]
    return {anime_id: (int(value) if pd.notna(value) else None) for anime_id, value in counts.items()}


def pairs_index(rates: pd.DataFrame, history: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Индексы по паре (user_id, anime_id): снимок, события истории, события по пользователю.

    :param rates: Таблица user_anime_rates.csv (updated_at - datetime).
    :param history: Таблица user_anime_history.csv (event_at - datetime), любого порядка строк.
    :returns: (rates_by_pair, history_by_pair, history_by_user); события отсортированы по времени.
    """
    rates_by_pair = {
        (row.user_id, row.anime_id): (row.updated_at, row.status, row.episodes, row.score)
        for row in rates.itertuples(index=False)
    }

    history_sorted = history.sort_values("event_at")
    history_by_pair = defaultdict(list)
    history_by_user = defaultdict(list)
    for row in history_sorted.itertuples(index=False):
        history_by_pair[(row.user_id, row.anime_id)].append((row.event_at, row.description))
        history_by_user[row.user_id].append((row.anime_id, row.event_at, row.description))
    return rates_by_pair, dict(history_by_pair), dict(history_by_user)


def build_indexes(rates: pd.DataFrame, history: pd.DataFrame, anime: pd.DataFrame) -> Indexes:
    """Строит все индексы, нужные для разбора окон, одним вызовом.

    :param rates: Таблица user_anime_rates.csv (updated_at - datetime).
    :param history: Таблица user_anime_history.csv (event_at - datetime), любого порядка строк.
    :param anime: Таблица anime.csv с колонками anime_id, episodes.
    :returns: Indexes.
    """
    rates_by_pair, history_by_pair, history_by_user = pairs_index(rates, history)

    pairs_by_user_ = defaultdict(set)
    for user_id, anime_id in rates_by_pair:
        pairs_by_user_[user_id].add(anime_id)
    for user_id, anime_id in history_by_pair:
        pairs_by_user_[user_id].add(anime_id)

    import_days = windows.import_day_dates(history)
    return Indexes(
        rates_by_pair=rates_by_pair,
        history_by_pair=history_by_pair,
        history_by_user=history_by_user,
        pairs_by_user=dict(pairs_by_user_),
        anime_episodes=anime_episode_counts(anime),
        import_days=import_days,
    )


def user_known_and_scores(user_id: int, anime_ids: set[int], indexes: Indexes, cutoff: datetime) -> tuple[set[int], list[int]]:
    """Известные пользователю anime_id и его явные оценки на момент cutoff.

    :param user_id: Пользователь.
    :param anime_ids: anime_id, с которыми пользователь соприкасался (indexes.pairs_by_user[user_id]).
    :param indexes: Результат build_indexes.
    :param cutoff: Момент среза.
    :returns: (известные пользователю anime_id, его явные (> 0) оценки - для средней шкалы).
    """
    known = set()
    scores = []
    for anime_id in anime_ids:
        pair = (user_id, anime_id)
        result, _ = state_at(
            indexes.history_by_pair.get(pair, []),
            indexes.rates_by_pair.get(pair),
            indexes.anime_episodes.get(anime_id),
            cutoff,
        )
        if result.status is not None:
            known.add(anime_id)
        if result.score > 0:
            scores.append(result.score)
    return known, scores


def user_mean_score(scores_before: list[int]) -> float | None:
    """Средняя явная оценка пользователя, если его шкала известна (windows.is_known_scale).

    :param scores_before: Явные оценки пользователя до начала окна.
    :returns: Средняя оценка или None - шкала неизвестна, используются абсолютные пороги.
    """
    if not windows.is_known_scale(len(scores_before)):
        return None
    return sum(scores_before) / len(scores_before)


def triggered_anime(
    window_events: list[tuple[int, datetime, str]], known_now: set[int], anime_episodes: dict[int, int | None]
) -> set[int]:
    """anime_id, ставшие ответом окна: не были известны и хотя бы раз встретили событие-триггер.

    :param window_events: События (anime_id, event_at, description) пользователя внутри окна,
        без дней импорта.
    :param known_now: anime_id, уже известные пользователю на начало окна (не могут быть ответом).
    :param anime_episodes: Результат anime_episode_counts.
    :returns: anime_id ответов (ещё без метки r).
    """
    triggered = set()
    for anime_id, _, description in window_events:
        if anime_id in known_now or anime_id in triggered:
            continue
        change = parse_event(description, anime_episodes.get(anime_id))
        if change is not None and windows.is_response_trigger(change):
            triggered.add(anime_id)
    return triggered


def response_labels_for_user(
    user_id: int, events: list[tuple[int, datetime, str]], start: datetime, end: datetime, indexes: Indexes
) -> list[int | None]:
    """Метки r всех ответов одного пользователя в одном окне.

    :param user_id: Пользователь.
    :param events: Вся его история (anime_id, event_at, description), любой период.
    :param start: Начало окна.
    :param end: Конец окна (меткой служит состояние на этот момент).
    :param indexes: Результат build_indexes.
    :returns: Метка r (3, 2, 1, windows.NEGATIVE, None) каждого ответа.
    """
    window_events = [
        (anime_id, event_at, description) for anime_id, event_at, description in events
        if start <= event_at < end and (user_id, event_at.date()) not in indexes.import_days
    ]
    if not window_events:
        return []

    known_now, scores_before = user_known_and_scores(user_id, indexes.pairs_by_user[user_id], indexes, start)
    user_mean = user_mean_score(scores_before)
    responses = triggered_anime(window_events, known_now, indexes.anime_episodes)

    labels = []
    for anime_id in responses:
        pair = (user_id, anime_id)
        final_state, _ = state_at(
            indexes.history_by_pair.get(pair, []),
            indexes.rates_by_pair.get(pair),
            indexes.anime_episodes.get(anime_id),
            end,
        )
        labels.append(windows.response_label(final_state, user_mean))
    return labels


def window_label_report(window_bounds: dict[str, tuple[datetime, datetime]], indexes: Indexes) -> dict[str, Counter]:
    """Распределение меток r ответов каждого окна (docs/redesign_plan.md, раздел "Разбиение").

    :param window_bounds: Результат windows.window_bounds.
    :param indexes: Результат build_indexes.
    :returns: {имя окна: Counter меток r (ключ None - неизвестно)}.
    """
    reports = {}
    for window_name, (start, end) in window_bounds.items():
        label_counts = Counter()
        for user_id, events in indexes.history_by_user.items():
            labels = response_labels_for_user(user_id, events, start, end, indexes)
            label_counts.update(labels)
        reports[window_name] = label_counts
    return reports
