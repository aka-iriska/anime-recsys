from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.catalog import franchise
from serving.domain.rerank import Candidates, FeedRules, allowed_by_prequel, rerank
from training.s1_protocol.config import EVALUATION
from training.s1_protocol.holdout import protocol, store
from training.s2_candidates import popularity
from training.s3_ranker import model as rk
from training.s4_rerank.config import K


@dataclass(frozen=True)
class RerankContext:
    """Всё, что нужно правилам ленты и их оценке на val.

    :cvar table: Таблица взаимодействий из config.INTERACTIONS.
    :cvar catalog: anime_id каталога.
    :cvar completed: {user_id: досмотренное из input} - по нему проверяется правило о приквелах.
    :cvar prequels: anime_id → прямые приквелы из каталога.
    :cvar franchise_of: anime_id → франшиза.
    :cvar cases: Спрятанные ответы val: {user_id: (seen, targets)}.
    """

    table: pd.DataFrame
    catalog: np.ndarray
    completed: dict[int, set[int]]
    prequels: dict[int, set[int]]
    franchise_of: pd.Series
    cases: dict[int, tuple[set[int], set[int]]]


@dataclass(frozen=True)
class Criterion:
    """Пороги критерия итогового списка (E01): точность и покрытие относительно популярности.

    :cvar ndcg_min: Наименьший допустимый ndcg@10.
    :cvar coverage_min: Наименьшее допустимое coverage@10.
    """

    ndcg_min: float
    coverage_min: float

    def met(self, ndcg: float, feed_coverage: float) -> bool:
        """Выполнен ли критерий для ленты с такими точностью и покрытием.

        :param ndcg: Средний ndcg@10.
        :param feed_coverage: coverage@10.
        :returns: True, если оба порога пройдены.
        """
        accurate = ndcg >= self.ndcg_min
        diverse = feed_coverage >= self.coverage_min
        return accurate and diverse


@dataclass(frozen=True)
class FeedSummary:
    """Свойства выдачи в целом (не по отдельному пользователю).

    :cvar coverage: Доля каталога, попавшая хотя бы в одну ленту.
    :cvar franchise_repeats: Доля мест ленты, занятых повтором франшизы.
    :cvar max_franchise: Среднее по пользователям наибольшее число аниме одной франшизы в ленте.
    :cvar no_prequel: Доля мест с продолжением, приквел которого пользователь не досмотрел.
    """

    coverage: float
    franchise_repeats: float
    max_franchise: float
    no_prequel: float

    def as_row(self) -> dict[str, float]:
        """Поля для строки таблицы; покрытие подписано длиной ленты, как в остальных таблицах.

        :returns: {"coverage@10", "franchise_repeats", "max_franchise", "no_prequel"}.
        """
        return {f"coverage@{K}": self.coverage, "franchise_repeats": self.franchise_repeats,
                "max_franchise": self.max_franchise, "no_prequel": self.no_prequel}


def load_context(group: str = "val") -> RerankContext:
    """Всё, что нужно правилам и оценке: история, связи, франшизы, ответы.

    :param group: "val" (по умолчанию) или "test" - только для финальной проверки.
    :returns: RerankContext.
    """
    table, catalog = store.load_interactions()

    # что val-пользователь досмотрел в input: по этому правило «сначала приквел» проверяет приквелы
    completed_ids = protocol.completed_input(table, group)
    completed = {}
    for user_id, anime_ids in completed_ids.items():
        completed[user_id] = set(anime_ids.tolist())

    # приквелы только из каталога: досмотреть аниме вне каталога в наших данных нельзя
    catalog_ids = set(catalog.tolist())
    prequels = franchise.load_prequels(catalog_ids)
    franchise_of = franchise.load_franchise_names()

    # спрятанные ответы - из уже прочитанной таблицы
    cases = protocol.build_cases(table, group)
    return RerankContext(table=table, catalog=catalog, completed=completed, prequels=prequels,
                         franchise_of=franchise_of, cases=cases)


def criterion_thresholds(context: RerankContext) -> Criterion:
    """Пороги критерия итогового списка от популярности на тех же val-пользователях.

    :param context: Результат load_context.
    :returns: Criterion: доля EVALUATION.accuracy_share от ndcg@10 популярности и
        EVALUATION.coverage_factor × её coverage@10.
    """
    # метрики популярности на тех же пользователях
    scores = popularity.popularity_scores(context.table)
    ranker = popularity.make_popularity_ranker(scores)
    baseline = protocol.evaluate(ranker, context.cases, context.catalog)

    # пороги относительно популярности
    ndcg_min = EVALUATION.accuracy_share * baseline[f"ndcg@{K}"]
    coverage_min = EVALUATION.coverage_factor * baseline[f"coverage@{K}"]
    return Criterion(ndcg_min=ndcg_min, coverage_min=coverage_min)


def score_val(data: pd.DataFrame, columns: list[str], params: dict | None = None) -> pd.DataFrame:
    """Val-кандидаты с баллом CatBoost, обученного на всех train-кандидатах.

    :param data: Результат rk.prepare.
    :param columns: Колонки-признаки (все группы).
    :param params: Параметры CatBoost; None - по умолчанию.
    :returns: Строки val (user_id, anime_id, popularity, label, ...) с колонкой score.
    """
    # обучение на train-кандидатах
    train = data[data["group"] == "train"]
    train_pool = rk.make_pool(train, columns)
    model = rk.train_ranker(train_pool, params)

    # балл модели для каждого val-кандидата - тем же шагом, что в оценке ranking
    return rk.score_split(model, data, columns, "val")


def build_feeds(scored: pd.DataFrame, context: RerankContext, max_per_franchise: int | None = None,
                popularity_weight: float = 0.0, require_prequel: bool = True,
                max_sequels: int | None = None) -> dict[int, np.ndarray]:
    """Ленты всех val-пользователей по одним и тем же правилам.

    По умолчанию правила, кроме «сначала приквел», выключены: так сетка сравнивает их явно.

    :param scored: Результат score_val.
    :param context: Результат load_context.
    :param max_per_franchise: Лимит аниме одной франшизы; None - без лимита.
    :param popularity_weight: Сила штрафа за популярность.
    :param require_prequel: Применять ли правило «сначала приквел».
    :param max_sequels: Мягкий лимит продолжений на страницу, None сохраняет исходный протокол.
    :returns: {user_id: anime_id ленты по порядку}.
    """
    rules = FeedRules(
        franchise_of=context.franchise_of,
        prequels=context.prequels,
        max_per_franchise=max_per_franchise,
        popularity_weight=popularity_weight,
        require_prequel=require_prequel,
        max_sequels=max_sequels,
    )
    feeds = {}
    for user_id, rows in scored.groupby("user_id"):
        # кандидаты пользователя, их баллы и популярность
        anime_ids = rows["anime_id"].to_numpy()
        scores = rows["score"].to_numpy()
        item_popularity = rows["popularity"].to_numpy()
        completed = context.completed.get(user_id, set())

        # лента по правилам
        candidates = Candidates(anime_ids, scores, item_popularity)
        feeds[int(user_id)] = rerank(candidates, completed, rules, k=K)
    return feeds


def accuracy_per_user(feeds: dict[int, np.ndarray], cases: dict) -> pd.DataFrame:
    """Точность каждой ленты по спрятанным ответам пользователя.

    :param feeds: Результат build_feeds.
    :param cases: Результат protocol.build_cases.
    :returns: DataFrame с индексом user_id: recall@K, hit_rate@K, ndcg@K.
    """
    per_user = protocol.per_user_metrics(feeds, cases, (K,))
    return per_user.sort_index()


def coverage(feeds: dict[int, np.ndarray], catalog: np.ndarray) -> float:
    """Доля каталога, попавшая хотя бы в одну ленту.

    :param feeds: Результат build_feeds.
    :param catalog: anime_id каталога.
    :returns: coverage@K.
    """
    shown = set()
    for feed in feeds.values():
        shown.update(feed.tolist())
    return len(shown) / len(catalog)


def franchise_stats(feeds: dict[int, np.ndarray], franchise_of: pd.Series) -> tuple[float, float]:
    """Насколько ленты забиты одной франшизой.

    :param feeds: Результат build_feeds.
    :param franchise_of: anime_id → франшиза.
    :returns: (доля мест ленты, занятых повтором франшизы; среднее по пользователям наибольшее
        число аниме одной франшизы в ленте).
    """
    repeats = 0
    slots = 0
    max_franchise = []
    for feed in feeds.values():
        names = franchise_of.reindex(feed)

        # повторы: мест в ленте минус число разных франшиз
        repeats += len(feed) - names.nunique()
        slots += len(feed)

        # сколько аниме у самой частой франшизы ленты
        counts = names.value_counts()
        most_common = counts.max()
        max_franchise.append(most_common)

    repeat_share = repeats / slots
    mean_maximum = np.mean(max_franchise)
    return repeat_share, float(mean_maximum)


def prequel_violations(feeds: dict[int, np.ndarray], completed: dict[int, set[int]],
                       prequels: dict[int, set[int]]) -> float:
    """Доля мест ленты с продолжением, приквел которого пользователь не досмотрел.

    :param feeds: Результат build_feeds.
    :param completed: {user_id: досмотренное из input}.
    :param prequels: anime_id → прямые приквелы.
    :returns: Доля таких мест среди всех мест всех лент.
    """
    violations = 0
    slots = 0
    for user_id, feed in feeds.items():
        user_completed = completed.get(user_id, set())
        allowed = allowed_by_prequel(feed, user_completed, prequels)
        forbidden = ~allowed
        count = forbidden.sum()
        violations += int(count)
        slots += len(feed)
    return violations / slots


def feed_metrics(feeds: dict[int, np.ndarray], context: RerankContext) -> tuple[pd.DataFrame, FeedSummary]:
    """Точность лент по каждому пользователю и свойства выдачи в целом.

    :param feeds: Результат build_feeds.
    :param context: Результат load_context.
    :returns: (per_user, summary): per_user - accuracy_per_user; summary - FeedSummary.
    """
    per_user = accuracy_per_user(feeds, context.cases)

    # свойства выдачи по отдельности
    shown_share = coverage(feeds, context.catalog)
    repeats, max_franchise = franchise_stats(feeds, context.franchise_of)
    violations = prequel_violations(feeds, context.completed, context.prequels)
    summary = FeedSummary(coverage=shown_share, franchise_repeats=repeats,
                          max_franchise=max_franchise, no_prequel=violations)
    return per_user, summary
