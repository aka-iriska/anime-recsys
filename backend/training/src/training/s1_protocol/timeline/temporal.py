from datetime import datetime

import pandas as pd

from core import config
from core.catalog import rules
from training.s1_protocol.timeline import report, windows
from training.s1_protocol.timeline.state import ListState, state_at


def snapshot(indexes: report.Indexes, user: int, item: int, cutoff: datetime) -> ListState:
    """Восстанавливает запись строго до границы окна."""
    pair = user, item
    state, _ = state_at(
        indexes.history_by_pair.get(pair, []),
        indexes.rates_by_pair.get(pair),
        indexes.anime_episodes.get(item),
        cutoff,
    )
    return state


def user_rows(indexes: report.Indexes, user: int, start: datetime, end: datetime):
    """Возвращает историю и новые ответы с общей шкалой оценок на начало окна."""
    # Восстанавливаем весь список, включая запланированные тайтлы.
    known = {}
    for item in sorted(indexes.pairs_by_user[user]):
        state = snapshot(indexes, user, item, start)
        if state.status is not None:
            known[item] = state

    # Фиксируем личную шкалу до появления ответов.
    scores = [state.score for state in known.values() if state.score > 0]
    mean = report.user_mean_score(scores)
    for item, state in known.items():
        yield user, item, "history", state.status, windows.response_label(state, mean), state.score

    # Импорт попадает в состояние, но сам по себе не создаёт ответ.
    events = [
        event for event in indexes.history_by_user.get(user, [])
        if start <= event[1] < end and (user, event[1].date()) not in indexes.import_days
    ]
    answers = report.triggered_anime(events, set(known), indexes.anime_episodes)
    for item in sorted(answers):
        state = snapshot(indexes, user, item, end)
        yield user, item, "target", state.status, windows.response_label(state, mean), None


def build_window(indexes: report.Indexes, anime: pd.DataFrame, start: datetime, end: datetime):
    """Строит таблицу пар и каталог по досмотрам до начала окна."""
    rows = (row for user in sorted(indexes.pairs_by_user) for row in user_rows(indexes, user, start, end))
    table = pd.DataFrame(rows, columns=["user_id", "anime_id", "part", "status", "r", "score"])
    table["r"] = table["r"].astype("Int8")
    if table.duplicated(["user_id", "anime_id"]).any():
        raise ValueError("Повтор пары пользователь-аниме")

    # Оставляем недоступные ответы в таблице для диагностики потерь.
    catalog = rules.build_catalog(anime, table[table.part == "history"])
    table["eligible"] = table.anime_id.isin(catalog)
    return table


def load_window(name: str):
    """Готовит обучающее окно A или валидационное B, не создавая метки C."""
    if name not in ("A", "B"):
        raise ValueError("Допустимы только A и B")
    anime = pd.read_csv(config.SOURCE / "anime.csv", usecols=["anime_id", "episodes", "kind"])
    columns = ["user_id", "anime_id", "updated_at", "status", "score", "episodes"]
    rates = pd.read_csv(config.SOURCE / "user_anime_rates.csv", usecols=columns)
    history = pd.read_csv(config.SOURCE / "user_anime_history.csv")
    rates["updated_at"] = pd.to_datetime(rates.updated_at, utc=True)
    history["event_at"] = pd.to_datetime(history.event_at, utc=True)
    if rates.duplicated(["user_id", "anime_id"]).any() or anime.anime_id.duplicated().any():
        raise ValueError("Дубли в исходных данных")

    # Конец снимка нужен только для расчёта границ.
    start, end = windows.window_bounds(history.event_at.max())[name]
    indexes = report.build_indexes(rates, history[history.event_at < end], anime)
    table = build_window(indexes, anime, start, end)
    return table, start, end


def validation_window():
    """Готовит окно B для сравнения генераторов кандидатов."""
    return load_window("B")
