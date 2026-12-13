from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core import feedback, logs
from core.catalog import franchise
from serving.recommender import Recommender
from training.evaluation import protocol, stats
from training.interactions import store
from training.simulation.feedback import simulation_recommender

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)

K = 10  # длина ленты
SEQUEL = "sequel"  # связь «продолжение» из franchise.load_anime_links
INFLUENCE_SAMPLE = 10  # сколько аниме истории каждого пользователя проверяем на влияние
SEED = 42


@dataclass(frozen=True)
class UserFeed:
    """Лента одного пользователя и то, из чего она построена.

    :cvar user_id: Пользователь.
    :cvar signals: Его список, разложенный по политике меток (input).
    :cvar feed: anime_id ленты по порядку.
    """

    user_id: int
    signals: feedback.UserSignals
    feed: np.ndarray


def links_from(links: pd.DataFrame, kinds: tuple[str, ...]) -> dict[int, set[int]]:
    """Какие аниме связаны с каждым аниме связями нужных видов.

    :param links: Результат franchise.load_anime_links (source, anime_id, link).
    :param kinds: Виды связей, например ("sequel",).
    :returns: {source: множество связанных anime_id}.
    """
    chosen = links[links["link"].isin(kinds)]
    return chosen.groupby("source")["anime_id"].apply(set).to_dict()


def linked_to_history(history: list[int], linked: dict[int, set[int]]) -> set[int]:
    """Все аниме, связанные хотя бы с одним аниме истории.

    :param history: anime_id позитивов пользователя.
    :param linked: Результат links_from.
    :returns: Множество anime_id.
    """
    result = set()
    for anime_id in history:
        result |= linked.get(anime_id, set())
    return result


def user_signals(table: pd.DataFrame, group: str) -> dict[int, feedback.UserSignals]:
    """Сигналы input каждого пользователя группы по политике меток выдачи.

    :param table: Таблица взаимодействий.
    :param group: "val" или "test".
    :returns: {user_id: UserSignals}.
    """
    inputs = table[table["split"] == f"{group}_input"]
    result = {}
    for user_id, rows in inputs.groupby("user_id"):
        entries = [feedback.ListEntry(int(r.anime_id), r.status, int(r.score)) for r in rows.itertuples()]
        result[int(user_id)] = feedback.split_entries(entries)
    return result


def build_feed(recommender: Recommender, signals: feedback.UserSignals, k: int = K) -> np.ndarray:
    """Лента выдачи по сигналам пользователя: тот же вызов, что в POST /feed.

    :param recommender: Сервис выдачи.
    :param signals: Сигналы пользователя.
    :param k: Длина ленты.
    :returns: anime_id ленты по порядку.
    """
    result = recommender.feed(signals.positives, exclude=signals.seen, favourites=signals.favourites, k=k,
                              negatives=signals.negatives, below_mean=signals.below_mean)
    return np.array([item.card.anime_id for item in result.items], dtype=int)


def build_feeds(recommender: Recommender, signals: dict[int, feedback.UserSignals]) -> list[UserFeed]:
    """Ленты всех пользователей группы.

    :param recommender: Сервис выдачи.
    :param signals: Результат user_signals.
    :returns: Список UserFeed в порядке user_id.
    """
    feeds = []
    for user_id in sorted(signals):
        feed = build_feed(recommender, signals[user_id])
        feeds.append(UserFeed(user_id=user_id, signals=signals[user_id], feed=feed))
    return feeds


def linked_shares(feeds: list[UserFeed], sequels: dict[int, set[int]], related: dict[int, set[int]]) -> pd.DataFrame:
    """Доля мест ленты, занятых продолжениями истории и вообще связанным с историей.

    :param feeds: Результат build_feeds.
    :param sequels: links_from(..., ("sequel",)).
    :param related: links_from(..., все виды связей).
    :returns: DataFrame с индексом user_id: sequel_share, linked_share.
    """
    rows = {}
    for user in feeds:
        if len(user.feed) == 0:
            continue

        # аниме, которые продолжают историю и вообще связаны с ней
        sequel_ids = linked_to_history(user.signals.positives, sequels)
        linked_ids = linked_to_history(user.signals.positives, related)

        # доли мест ленты
        in_sequels = np.isin(user.feed, list(sequel_ids))
        in_linked = np.isin(user.feed, list(linked_ids))
        rows[user.user_id] = {"sequel_share": float(in_sequels.mean()), "linked_share": float(in_linked.mean())}
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def outside_franchise_cases(feeds: list[UserFeed], cases: dict, related: dict[int, set[int]]) -> dict:
    """Спрятанные ответы без аниме, связанных с историей: то, что лента должна найти «сама».

    Пользователи, у которых все ответы связаны с историей, не входят.

    :param feeds: Результат build_feeds.
    :param cases: protocol.build_cases той же группы.
    :param related: links_from(..., все виды связей).
    :returns: {user_id: (seen, targets вне франшиз истории)}.
    """
    result = {}
    for user in feeds:
        seen, targets = cases[user.user_id]
        linked_ids = linked_to_history(user.signals.positives, related)
        outside = {a for a in targets if a not in linked_ids}
        if outside:
            result[user.user_id] = (seen, outside)
    return result


def accuracy(feeds: list[UserFeed], cases: dict) -> pd.DataFrame:
    """ndcg@K и recall@K лент по спрятанным ответам (только пользователи из cases).

    :param feeds: Результат build_feeds.
    :param cases: {user_id: (seen, targets)}.
    :returns: DataFrame с индексом user_id.
    """
    rankings = {user.user_id: user.feed for user in feeds if user.user_id in cases}
    per_user = protocol.per_user_metrics(rankings, cases, (K,))
    return per_user.sort_index()


def influence(recommender: Recommender, feeds: list[UserFeed], sample: int = INFLUENCE_SAMPLE,
              seed: int = SEED) -> pd.DataFrame:
    """Влияние аниме истории: сколько мест ленты меняется, если убрать это аниме из истории.

    Для каждого пользователя проверяются до sample случайных позитивов истории (все - дорого:
    одна лента на каждое аниме).

    :param recommender: Сервис выдачи.
    :param feeds: Результат build_feeds.
    :param sample: Сколько аниме истории проверять у пользователя.
    :param seed: Зерно выбора аниме.
    :returns: DataFrame: user_id, anime_id, history_size, changed (мест ленты, которых не было в исходной).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for user in feeds:
        positives = user.signals.positives
        history = recommender.catalog_history(positives)
        if len(history) < 2:
            continue

        # случайные аниме истории
        n_checked = min(sample, len(history))
        checked = rng.choice(history, size=n_checked, replace=False)
        for anime_id in checked.tolist():
            # та же лента без одного аниме истории; само аниме по-прежнему не показываем
            reduced = [a for a in positives if a != anime_id]
            reduced_signals = feedback.UserSignals(positives=reduced, negatives=user.signals.negatives,
                                                   seen=user.signals.seen, favourites=user.signals.favourites,
                                                   below_mean=user.signals.below_mean)
            feed = build_feed(recommender, reduced_signals)
            changed = len(set(feed.tolist()) - set(user.feed.tolist()))
            rows.append({"user_id": user.user_id, "anime_id": int(anime_id), "history_size": len(history),
                         "changed": changed})
    result = pd.DataFrame(rows)
    logs.table(logger, "влияние аниме истории на ленту", result)
    return result


def user_metrics(feeds: list[UserFeed], cases: dict, links: pd.DataFrame, influence_rows: pd.DataFrame) -> pd.DataFrame:
    """Метрики этапа 2 по каждому пользователю - для парных сравнений вариантов ленты.

    :param feeds: Результат build_feeds.
    :param cases: protocol.build_cases той же группы.
    :param links: franchise.load_anime_links().
    :param influence_rows: Результат influence.
    :returns: DataFrame с индексом user_id (NaN там, где метрика для пользователя не определена).
    """
    sequels = links_from(links, (SEQUEL,))
    related = links_from(links, tuple(links["link"].unique()))
    outside = outside_franchise_cases(feeds, cases, related)
    shares = linked_shares(feeds, sequels, related)
    columns = {
        f"ndcg@{K}": accuracy(feeds, cases)[f"ndcg@{K}"],
        f"ndcg@{K} вне франшиз истории": accuracy(feeds, outside)[f"ndcg@{K}"],
        "доля мест: продолжение истории": shares["sequel_share"],
        "доля мест: связано с историей": shares["linked_share"],
        "мест меняется без одного аниме истории": influence_rows.groupby("user_id")["changed"].mean(),
    }
    return pd.DataFrame(columns).sort_index()


def run(group: str = "val") -> tuple[list[UserFeed], dict, pd.DataFrame, pd.DataFrame]:
    """Ленты выдачи для пользователей группы и всё, что нужно метрикам этапа 2.

    Выдача та же, что в продукте, но retrieval обучен только на train (как в симуляции E10).

    :param group: "val" (по умолчанию) или "test".
    :returns: (feeds, cases, links, influence_rows).
    """
    table, catalog = store.load_interactions()
    recommender, _ = simulation_recommender(table, catalog)

    # ленты по input и спрятанные ответы
    signals = user_signals(table, group)
    feeds = build_feeds(recommender, signals)
    cases = protocol.build_cases(table, group)

    # связи каталога и влияние истории
    links = franchise.load_anime_links()
    influence_rows = influence(recommender, feeds)
    return feeds, cases, links, influence_rows


def main() -> None:
    """Метрики этапа 2 для текущей выдачи на val: печатает сводку с интервалами."""
    feeds, cases, links, influence_rows = run()
    per_user = user_metrics(feeds, cases, links, influence_rows)
    rows = {}
    for column in per_user.columns:
        values = per_user[column].dropna()
        estimate = stats.summarize(values)
        rows[column] = {"mean": estimate.mean, "low": estimate.low, "high": estimate.high, "users": len(values)}
    table = pd.DataFrame.from_dict(rows, orient="index")
    print(table.round(4).to_string())
    print(f"доля проверенных аниме истории без влияния: {(influence_rows['changed'] == 0).mean():.3f}")


if __name__ == "__main__":
    # подробные логи по шагам; уровень - переменная окружения RECSYS_LOG_LEVEL (по умолчанию INFO, таблицы - DEBUG)
    logs.enable()
    main()
