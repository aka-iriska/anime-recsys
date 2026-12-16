from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from core import feedback, logs
from core.catalog import franchise
from core.settings import RerankSettings
from serving.artifacts import (
    RANKER_ARTIFACTS,
    RERANK_ARTIFACTS,
    RETRIEVAL_ARTIFACTS,
    load_ranker,
    load_rerank,
)
from serving.recommender import Recommender
from serving.retrieval import load_retrieval
from training.evaluation import protocol, stats
from training.interactions import store
from training.retrieval.final import fit_retrieval

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)

K = 10  # длина ленты
SEQUEL = "sequel"  # связь «продолжение» из franchise.load_anime_links
INFLUENCE_SAMPLE = 10  # сколько аниме истории каждого пользователя проверяем на влияние
SEED = 42
HIT_COUNT = 100  # «хит» - одно из стольких самых популярных аниме каталога
THEME_REPEAT = 3  # тема «повторяется» на странице, если на ней столько аниме этой темы или больше
# «сегодня» для офлайн-оценки: списки собраны в ноябре 2025 - феврале 2026, возраст аниме считаем от этой даты
REFERENCE_DATE = pd.Timestamp("2026-01-01")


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


def build_feed(recommender: Recommender, signals: feedback.UserSignals, k: int = K,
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


def build_pages(recommender: Recommender, signals: feedback.UserSignals, pages: int, k: int = K) -> np.ndarray:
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


def build_feeds(recommender: Recommender, signals: dict[int, feedback.UserSignals], pages: int = 1) -> list[UserFeed]:
    """Ленты всех пользователей группы.

    :param recommender: Сервис выдачи.
    :param signals: Результат user_signals.
    :param pages: Сколько страниц по K мест пролистать.
    :returns: Список UserFeed в порядке user_id.
    """
    feeds = []
    for user_id in sorted(signals):
        feed = build_pages(recommender, signals[user_id], pages)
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
        page_max = []
        for start in range(0, len(user.feed), k):
            page = user.feed[start:start + k]

            # сколько аниме страницы у каждой темы
            counts = {}
            for anime_id in page.tolist():
                for theme in theme_of.get(anime_id, ()):
                    counts[theme] = counts.get(theme, 0) + 1
            page_max.append(max(counts.values(), default=0))
        page_max = np.array(page_max)
        rows[user.user_id] = {"max_theme": page_max.mean(), "repeat_share": (page_max >= THEME_REPEAT).mean()}
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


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
    related = links_from(links, tuple(links["link"].unique()))
    outside = outside_franchise_cases(feeds, cases, related)
    shares = linked_shares(feeds, sequels, related)
    columns = {
        f"ndcg@{k}": accuracy(feeds, cases, k)[f"ndcg@{k}"],
        f"recall@{k}": accuracy(feeds, cases, k)[f"recall@{k}"],
        f"ndcg@{k} вне франшиз истории": accuracy(feeds, outside, k)[f"ndcg@{k}"],
        "доля мест: продолжение истории": shares["sequel_share"],
        "доля мест: связано с историей": shares["linked_share"],
        "мест меняется без одного аниме истории": influence_rows.groupby("user_id")["changed"].mean(),
    }
    if recommender is not None:
        repeats = theme_repeats(feeds, recommender.rules.theme_of)
        columns["аниме самой частой темы на странице"] = repeats["max_theme"]
        columns[f"доля страниц с темой {THEME_REPEAT}+ раз"] = repeats["repeat_share"]
    return pd.DataFrame(columns).sort_index()


def hit_ids(recommender: Recommender, count: int = HIT_COUNT) -> set[int]:
    """Хиты: самые популярные аниме каталога по числу зрителей на Shikimori.

    :param recommender: Сервис выдачи (популярность из артефактов правил).
    :param count: Сколько аниме считать хитами.
    :returns: Множество anime_id.
    """
    popularity = recommender.rules.popularity.sort_values(ascending=False)
    return set(popularity.index[:count].astype(int).tolist())


def page_profile(feeds: list[UserFeed], links: pd.DataFrame, hits: set[int], k: int = K) -> pd.DataFrame:
    """Что на каждой странице ленты: доля продолжений истории, связанного с историей и хитов.

    :param feeds: Результат build_feeds с несколькими страницами.
    :param links: franchise.load_anime_links().
    :param hits: Результат hit_ids.
    :param k: Длина страницы.
    :returns: DataFrame: индекс - номер страницы (с 1), колонки - средние доли по пользователям.
    """
    sequels = links_from(links, (SEQUEL,))
    related = links_from(links, tuple(links["link"].unique()))
    rows = []
    for user in feeds:
        sequel_ids = linked_to_history(user.signals.positives, sequels)
        linked_ids = linked_to_history(user.signals.positives, related)
        for start in range(0, len(user.feed), k):
            page = user.feed[start:start + k]
            rows.append({"страница": start // k + 1,
                         "продолжения истории": np.isin(page, list(sequel_ids)).mean(),
                         "связано с историей": np.isin(page, list(linked_ids)).mean(),
                         "хиты": np.isin(page, list(hits)).mean()})
    return pd.DataFrame(rows).groupby("страница").mean()


def train_only_recommender(table: pd.DataFrame, catalog: np.ndarray) -> tuple[Recommender, pd.Series]:
    """Сервис выдачи без утечки: те же классы, что в продукте, но модели не видели пользователей группы.

    Итоговый retrieval из models/retrieval_v0 обучен на всех пользователях (в том числе на спрятанных
    ответах test), поэтому здесь он переобучается на train-пользователях, как в E09.
    CatBoost из models/ranker_v0 и так обучен только на train-кандидатах. Популярность в
    правилах ленты - тоже по train-пользователям.

    :param table: Таблица взаимодействий из config.INTERACTIONS.
    :param catalog: Массив anime_id каталога.
    :returns: (Recommender, число train-зрителей каждого аниме каталога).
    """
    # retrieval по train-пользователям
    retrieval, item_ids = fit_retrieval(table, catalog, everyone=False)

    # справочник, CatBoost, правила - из артефактов выдачи
    _, exported_ids, anime = load_retrieval(RETRIEVAL_ARTIFACTS)
    if not np.array_equal(exported_ids, item_ids):
        raise ValueError("Каталог артефактов не совпадает с каталогом протокола: пересоберите export_models")
    ranker = load_ranker(RANKER_ARTIFACTS)
    rules = load_rerank(RERANK_ARTIFACTS)

    # популярность - число train-зрителей (как признак CatBoost), а не всех пользователей
    is_train_completed = (table["split"] == "train") & (table["status"] == "completed")
    viewers = table[is_train_completed].groupby("anime_id")["user_id"].nunique()
    viewers = viewers.reindex(item_ids, fill_value=0)
    rules = replace(rules, popularity=np.log1p(viewers).astype(float))
    recommender = Recommender(retrieval, item_ids, anime, ranker, rules)
    return recommender, viewers


def evaluation_recommender() -> tuple[Recommender, pd.DataFrame]:
    """Выдача для офлайн-оценки: retrieval по train (train_only_recommender), «сегодня» - дата сбора списков.

    :returns: (Recommender, таблица взаимодействий).
    """
    table, catalog = store.load_interactions()
    recommender, _ = train_only_recommender(table, catalog)
    recommender.today = REFERENCE_DATE
    return recommender, table


def variant_feeds(recommender: Recommender, signals: dict[int, feedback.UserSignals],
                  variants: dict[str, RerankSettings], pages: int = 1) -> dict[str, list[UserFeed]]:
    """Ленты одних и тех же пользователей для каждого варианта правил.

    :param recommender: Результат evaluation_recommender.
    :param signals: Результат user_signals.
    :param variants: {название: настройки правил}.
    :param pages: Сколько страниц ленты листать.
    :returns: {название: ленты пользователей}.
    """
    start_rules = recommender.rules
    result = {}
    for name, settings in variants.items():
        recommender.rules = replace(start_rules, settings=settings)
        result[name] = build_feeds(recommender, signals, pages)
    recommender.rules = start_rules
    return result


def compare_feeds(recommender: Recommender, feeds_by_variant: dict[str, list[UserFeed]], cases: dict,
                  links: pd.DataFrame, k: int = K) -> pd.DataFrame:
    """Метрики этапа 2 для лент нескольких вариантов и парная разница с первым вариантом.

    Влияние истории здесь не считается: это одна лента на каждое аниме истории, слишком дорого для сетки.

    :param recommender: Сервис выдачи (для покрытия вкусов; правила не важны).
    :param feeds_by_variant: Результат variant_feeds; первый вариант - опорный.
    :param cases: protocol.build_cases той же группы.
    :param links: franchise.load_anime_links().
    :param k: Глубина лент для точности.
    :returns: DataFrame: строка - (вариант, метрика), колонки mean, diff, low, high.
    """
    no_influence = pd.DataFrame({"user_id": pd.Series(dtype=int), "changed": pd.Series(dtype=float)})
    per_variant = {}
    for name, feeds in feeds_by_variant.items():
        per_user = user_metrics(feeds, cases, links, no_influence, recommender, k)
        per_variant[name] = per_user.drop(columns=["мест меняется без одного аниме истории"])

    # парные разницы с опорным вариантом
    reference = next(iter(per_variant.values()))
    rows = {}
    for name, per_user in per_variant.items():
        for column in per_user.columns:
            both = per_user[column].notna() & reference[column].notna()
            compared = stats.compare(per_user.loc[both, column], reference.loc[both, column])
            rows[(name, column)] = {"mean": compared.value.mean, "diff": compared.diff.mean,
                                    "low": compared.diff.low, "high": compared.diff.high}
    return pd.DataFrame.from_dict(rows, orient="index")


def compare_variants(recommender: Recommender, signals: dict[int, feedback.UserSignals], cases: dict,
                     links: pd.DataFrame, variants: dict[str, RerankSettings], pages: int = 1) -> pd.DataFrame:
    """Варианты правил ленты на одних и тех же пользователях: метрики E18 и парная разница с первым.

    :param recommender: Результат evaluation_recommender.
    :param signals: Результат user_signals.
    :param cases: protocol.build_cases той же группы.
    :param links: franchise.load_anime_links().
    :param variants: {название: настройки правил}; первый - опорный.
    :param pages: Сколько страниц ленты листать; точность считается на всю глубину pages × K.
    :returns: DataFrame: строка - (вариант, метрика), колонки mean, diff, low, high.
    """
    feeds_by_variant = variant_feeds(recommender, signals, variants, pages)
    return compare_feeds(recommender, feeds_by_variant, cases, links, pages * K)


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


def main() -> None:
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
    print(table.round(4).to_string())
    print(f"доля проверенных аниме истории без влияния: {(influence_rows['changed'] == 0).mean():.3f}")


if __name__ == "__main__":
    # подробные логи по шагам; уровень - переменная окружения RECSYS_LOG_LEVEL (по умолчанию INFO, таблицы - DEBUG)
    logs.enable()
    main()
