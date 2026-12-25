from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from core import labels, logs
from core.catalog import franchise
from serving.domain.recommender import Recommender
from training.s1_protocol import stats
from training.s1_protocol.holdout import protocol
from training.s5_evaluation.config import INFLUENCE_SAMPLE, SEED, SEQUEL, THEME_REPEAT, K
from training.s5_evaluation.recommenders import evaluation_recommender

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UserFeed:
    """Лента одного пользователя и то, из чего она построена.

    :cvar user_id: Пользователь.
    :cvar signals: Его список, разложенный по политике меток (input).
    :cvar feed: anime_id ленты по порядку.
    """

    user_id: int
    signals: labels.UserSignals
    feed: np.ndarray


def links_from(links: pd.DataFrame, kinds: tuple[str, ...]) -> dict[int, set[int]]:
    """Какие аниме связаны с каждым аниме связями нужных видов.

    :param links: Результат franchise.load_anime_links (source, anime_id, link).
    :param kinds: Виды связей, например ("sequel",).
    :returns: {source: множество связанных anime_id}.
    """
    chosen = links[links["link"].isin(kinds)]
    groups = chosen.groupby("source")["anime_id"]
    linked = groups.apply(set)
    return linked.to_dict()


def linked_to_history(history: list[int], linked: dict[int, set[int]]) -> set[int]:
    """Все аниме, связанные хотя бы с одним аниме истории.

    :param history: anime_id позитивов пользователя.
    :param linked: Результат links_from.
    :returns: Множество anime_id.
    """
    result = set()
    for anime_id in history:
        neighbours = linked.get(anime_id, ())
        result.update(neighbours)
    return result


def user_signals(table: pd.DataFrame, group: str) -> dict[int, labels.UserSignals]:
    """Сигналы input каждого пользователя группы по политике меток выдачи.

    :param table: Таблица взаимодействий.
    :param group: "val" или "test".
    :returns: {user_id: UserSignals}.
    """
    inputs = table[table["split"] == f"{group}_input"]
    result = {}
    for user_id, rows in inputs.groupby("user_id"):
        entries = [labels.ListEntry(int(row.anime_id), row.status, int(row.score)) for row in rows.itertuples()]
        result[int(user_id)] = labels.split_entries(entries)
    return result


def build_feed(recommender: Recommender, signals: labels.UserSignals, k: int = K,
               shown: np.ndarray | None = None) -> np.ndarray:
    """Страница ленты выдачи по сигналам пользователя: тот же вызов, что в POST /feed.

    :param recommender: Сервис выдачи.
    :param signals: Сигналы пользователя.
    :param k: Длина страницы.
    :param shown: anime_id, показанные на прошлых страницах; None - первая страница.
    :returns: anime_id страницы по порядку.
    """
    shown_ids = [] if shown is None else shown.tolist()
    result = recommender.feed(signals.positives, exclude=signals.seen, favourites=signals.favourites, k=k,
                              negatives=signals.negatives, below_mean=signals.below_mean, shown=shown_ids)
    return np.array([item.card.anime_id for item in result.items], dtype=int)


def build_pages(recommender: Recommender, signals: labels.UserSignals, pages: int, k: int = K) -> np.ndarray:
    """Бесконечная лента без реакции на показанное: страница за страницей, каждая - с уже показанным.

    :param recommender: Сервис выдачи.
    :param signals: Сигналы пользователя.
    :param pages: Сколько страниц пролистать.
    :param k: Длина страницы.
    :returns: anime_id всех страниц подряд (короче pages × k, если кандидаты кончились).
    """
    feed = np.zeros(0, dtype=int)
    for _ in range(pages):
        page = build_feed(recommender, signals, k, shown=feed)
        if len(page) == 0:
            break
        feed = np.concatenate([feed, page])
    return feed


def build_feeds(recommender: Recommender, signals: dict[int, labels.UserSignals], pages: int = 1) -> list[UserFeed]:
    """Ленты всех пользователей группы.

    :param recommender: Сервис выдачи.
    :param signals: Результат user_signals.
    :param pages: Сколько страниц по K мест пролистать.
    :returns: Список UserFeed в порядке user_id.
    """
    feeds = []
    for user_id in sorted(signals):
        feed = build_pages(recommender, signals[user_id], pages)
        user_feed = UserFeed(user_id=user_id, signals=signals[user_id], feed=feed)
        feeds.append(user_feed)
    return feeds


def share_in(page: np.ndarray, ids: list[int]) -> float:
    """Возвращает долю позиций непустой страницы, занятых указанными тайтлами."""
    matches = np.isin(page, ids)
    share = matches.mean()
    return float(share)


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
        sequel_titles = list(sequel_ids)
        related_titles = list(linked_ids)
        rows[user.user_id] = {
            "sequel_share": share_in(user.feed, sequel_titles),
            "linked_share": share_in(user.feed, related_titles),
        }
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


def accuracy(feeds: list[UserFeed], cases: dict, k: int = K) -> pd.DataFrame:
    """ndcg@k и recall@k лент по спрятанным ответам (только пользователи из cases).

    :param feeds: Результат build_feeds.
    :param cases: {user_id: (seen, targets)}.
    :param k: Глубина ленты.
    :returns: DataFrame с индексом user_id.
    """
    rankings = {user.user_id: user.feed for user in feeds if user.user_id in cases}
    per_user = protocol.per_user_metrics(rankings, cases, (k,))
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
        history_size = len(history)
        if history_size < 2:
            continue

        # случайные аниме истории
        original = set(user.feed)
        n_checked = min(sample, history_size)
        checked = rng.choice(history, size=n_checked, replace=False)
        for anime_id in checked.tolist():
            # та же лента без одного аниме истории; само аниме по-прежнему не показываем
            reduced = [a for a in positives if a != anime_id]
            reduced_signals = replace(user.signals, positives=reduced)
            feed = build_feed(recommender, reduced_signals)

            # Считаем новые тайтлы, перестановка старых не меняет результат.
            additions = set(feed) - original
            changed = len(additions)
            row = {
                "user_id": user.user_id,
                "anime_id": int(anime_id),
                "history_size": history_size,
                "changed": changed,
            }
            rows.append(row)

    result = pd.DataFrame(rows)
    logs.table(logger, "влияние аниме истории на ленту", result)
    return result


def most_frequent_theme_count(page: np.ndarray, theme_of: dict[int, frozenset[int]]) -> int:
    """Считает тайтлы самой частой темы на странице, включая страницы без тем."""
    counts = Counter()
    for anime_id in page.tolist():
        themes = theme_of.get(anime_id, ())
        counts.update(themes)

    frequencies = counts.values()
    return max(frequencies, default=0)


def theme_repeats(feeds: list[UserFeed], theme_of: dict[int, frozenset[int]], k: int = K) -> pd.DataFrame:
    """Повторы тем Shikimori на страницах ленты: сколько аниме самой частой темы и часто ли тема набирает THEME_REPEAT.

    :param feeds: Результат build_feeds (одна или несколько страниц).
    :param theme_of: anime_id → его темы (artifacts.RerankRules.theme_of).
    :param k: Длина страницы.
    :returns: DataFrame с индексом user_id: max_theme (среднее по страницам число аниме самой частой
        темы), repeat_share (доля страниц, где одна тема встречается THEME_REPEAT раз и больше).
    """
    rows = {}
    for user in feeds:
        if len(user.feed) == 0:
            continue
        # Находим максимум для каждой страницы, включая последнюю неполную.
        feed_size = len(user.feed)
        maxima = []
        for start in range(0, feed_size, k):
            page = user.feed[start:start + k]
            count = most_frequent_theme_count(page, theme_of)
            maxima.append(count)

        # Сводим повторы на страницах к двум показателям пользователя.
        page_max = np.array(maxima)
        repeated = page_max >= THEME_REPEAT
        rows[user.user_id] = {"max_theme": page_max.mean(), "repeat_share": repeated.mean()}

    result = pd.DataFrame.from_dict(rows, orient="index")
    return result.sort_index()


def user_metrics(feeds: list[UserFeed], cases: dict, links: pd.DataFrame, influence_rows: pd.DataFrame,
                 recommender: Recommender | None = None, k: int = K) -> pd.DataFrame:
    """Метрики этапа 2 по каждому пользователю - для парных сравнений вариантов ленты.

    :param feeds: Результат build_feeds.
    :param cases: protocol.build_cases той же группы.
    :param links: franchise.load_anime_links().
    :param influence_rows: Результат influence.
    :param recommender: Сервис выдачи, которым построены ленты; если задан - ещё повторы тем на страницах.
    :param k: Глубина ленты для точности (K - одна страница).
    :returns: DataFrame с индексом user_id (NaN там, где метрика для пользователя не определена).
    """
    sequels = links_from(links, (SEQUEL,))
    kinds = links["link"].unique()
    link_types = tuple(kinds)
    related = links_from(links, link_types)
    outside = outside_franchise_cases(feeds, cases, related)
    shares = linked_shares(feeds, sequels, related)

    # Для NDCG и Recall используем один расчёт метрик на полном наборе ответов.
    overall = accuracy(feeds, cases, k)
    independent = accuracy(feeds, outside, k)
    changes = influence_rows.groupby("user_id")["changed"]
    columns = {
        f"ndcg@{k}": overall[f"ndcg@{k}"],
        f"recall@{k}": overall[f"recall@{k}"],
        f"ndcg@{k} вне франшиз истории": independent[f"ndcg@{k}"],
        "доля мест: продолжение истории": shares["sequel_share"],
        "доля мест: связано с историей": shares["linked_share"],
        "мест меняется без одного аниме истории": changes.mean(),
    }
    if recommender is not None:
        repeats = theme_repeats(feeds, recommender.rules.theme_of)
        columns["аниме самой частой темы на странице"] = repeats["max_theme"]
        columns[f"доля страниц с темой {THEME_REPEAT}+ раз"] = repeats["repeat_share"]
    return pd.DataFrame(columns).sort_index()


def page_profile(feeds: list[UserFeed], links: pd.DataFrame, hits: set[int], k: int = K) -> pd.DataFrame:
    """Что на каждой странице ленты: доля продолжений истории, связанного с историей и хитов.

    :param feeds: Результат build_feeds с несколькими страницами.
    :param links: franchise.load_anime_links().
    :param hits: Множество anime_id, которые считаются хитами.
    :param k: Длина страницы.
    :returns: DataFrame: индекс - номер страницы (с 1), колонки - средние доли по пользователям.
    """
    sequels = links_from(links, (SEQUEL,))
    kinds = links["link"].unique()
    link_types = tuple(kinds)
    related = links_from(links, link_types)
    hit_ids = list(hits)

    # Списки связанных тайтлов одинаковы для всех страниц пользователя.
    rows = []
    for user in feeds:
        history = user.signals.positives
        sequel_ids = linked_to_history(history, sequels)
        linked_ids = linked_to_history(history, related)
        sequel_titles = list(sequel_ids)
        related_titles = list(linked_ids)

        # Вычисляем доли по фактической длине каждой страницы.
        feed_size = len(user.feed)
        for start in range(0, feed_size, k):
            page = user.feed[start:start + k]
            row = {
                "страница": start // k + 1,
                "продолжения истории": share_in(page, sequel_titles),
                "связано с историей": share_in(page, related_titles),
                "хиты": share_in(page, hit_ids),
            }
            rows.append(row)

    # Усредняем показатели страниц с одинаковым номером.
    table = pd.DataFrame(rows)
    pages = table.groupby("страница")
    return pages.mean()


def prepare(group: str = "val") -> tuple[Recommender, list[UserFeed], dict, pd.DataFrame]:
    """Выдача, ленты пользователей группы, спрятанные ответы и связи каталога.

    Выдача та же, что в продукте, но retrieval обучен только на train (train_only_recommender).

    :param group: "val" (по умолчанию) или "test".
    :returns: (recommender, feeds, cases, links).
    """
    recommender, table = evaluation_recommender()

    # ленты по input и спрятанные ответы
    signals = user_signals(table, group)
    feeds = build_feeds(recommender, signals)
    cases = protocol.build_cases(table, group)
    links = franchise.load_anime_links()
    return recommender, feeds, cases, links


def run(group: str = "val") -> tuple[list[UserFeed], dict, pd.DataFrame, pd.DataFrame]:
    """Ленты выдачи для пользователей группы и всё, что нужно метрикам этапа 2, кроме покрытия вкусов.

    :param group: "val" (по умолчанию) или "test".
    :returns: (feeds, cases, links, influence_rows).
    """
    recommender, feeds, cases, links = prepare(group)
    influence_rows = influence(recommender, feeds)
    return feeds, cases, links, influence_rows


def report_feed_metrics() -> None:
    """Метрики этапа 2 для текущей выдачи на val: печатает сводку с интервалами."""
    recommender, feeds, cases, links = prepare()
    influence_rows = influence(recommender, feeds)
    per_user = user_metrics(feeds, cases, links, influence_rows, recommender)
    rows = {}
    for column in per_user.columns:
        values = per_user[column].dropna()
        estimate = stats.summarize(values)
        rows[column] = {"mean": estimate.mean, "low": estimate.low, "high": estimate.high, "users": len(values)}
    table = pd.DataFrame.from_dict(rows, orient="index")
    rounded = table.round(4)
    summary = rounded.to_string()
    print(summary)
    print(f"доля проверенных аниме истории без влияния: {(influence_rows['changed'] == 0).mean():.3f}")
