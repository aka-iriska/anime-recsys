from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from core import logs
from core.settings import PROTOCOL, RETRIEVAL
from training.evaluation import metrics, protocol
from training.interactions import store
from training.interactions.matrix import build_matrix
from training.retrieval import als, ease, negatives, prior_als, sources

NEGATIVE = negatives.Variant("m=0, c=2", margin=0.0, confidence=2.0)  # обращение с негативами из E12
PRIOR_STRENGTHS_ALS = (10.0, 100.0, 1000.0)  # сила априора MAL для векторов аниме в iALS
EASE_LAMBDAS = (100.0, 300.0, 1000.0)  # λ обычного EASE на Shikimori
EASE_MAL_LAMBDAS = (1000.0, 3000.0, 10000.0)  # λ EASE на Shikimori + MAL «в лоб»
MAL_LAMBDA = 3000.0  # λ EASE, предобученного только на MAL (априор B0)
PRIOR_STRENGTHS_EASE = (300.0, 1000.0, 3000.0, 10000.0)  # сила априора B0 для столбцов старых аниме
NEGATIVE_WEIGHTS = (0.25, 0.5, 1.0)  # во сколько раз негатив отталкивает в баллах EASE
PRIOR_NEGATIVE_WEIGHTS = (0.0, 0.25, 0.5)  # то же для EASE с априором MAL

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainSignals:
    """Позитивы и негативы train-пользователей отдельно по сайтам (правило E12: m = 0).

    :cvar shikimori_positive: Позитивы пользователей Shikimori.
    :cvar shikimori_negative: Негативы пользователей Shikimori.
    :cvar mal_positive: Позитивы пользователей MAL.
    :cvar mal_negative: Негативы пользователей MAL.
    :cvar known: Маска (n_items,): у аниме есть хоть один позитив в MAL (для него есть априор).
    """

    shikimori_positive: pd.DataFrame
    shikimori_negative: pd.DataFrame
    mal_positive: pd.DataFrame
    mal_negative: pd.DataFrame
    known: np.ndarray


@dataclass(frozen=True)
class Context:
    """Всё, что нужно для оценки любого варианта на одних и тех же val-пользователях.

    :cvar item_ids: Отсортированные anime_id каталога.
    :cvar catalog: anime_id каталога.
    :cvar data: Протокол E12: случаи, понравившиеся ответы, спрятанные негативы.
    :cvar fresh: Аниме после снимка MAL.
    :cvar liked: {user_id: номера столбцов видимых позитивов}.
    :cvar disliked: {user_id: номера столбцов видимых негативов}.
    """

    item_ids: np.ndarray
    catalog: np.ndarray
    data: negatives.EvalData
    fresh: set[int]
    liked: dict[int, np.ndarray]
    disliked: dict[int, np.ndarray]


def column_index(rows: pd.DataFrame, item_ids: np.ndarray) -> dict[int, np.ndarray]:
    """Номера столбцов аниме каждого пользователя.

    :param rows: Строки (user_id, anime_id).
    :param item_ids: Отсортированные anime_id каталога.
    :returns: {user_id: массив номеров столбцов}.
    """
    result = {}
    for user_id, user_rows in rows.groupby("user_id"):
        result[int(user_id)] = np.searchsorted(item_ids, user_rows["anime_id"].to_numpy())
    return result


def load_signals(table: pd.DataFrame, item_ids: np.ndarray) -> TrainSignals:
    """Делит train-строки по сайтам и на позитивы и негативы.

    :param table: Таблица взаимодействий v4 (с колонкой source).
    :param item_ids: Отсортированные anime_id каталога.
    :returns: TrainSignals.
    """
    train = table[table["split"] == "train"]
    is_feed = train["source"] == PROTOCOL.feed_source

    # позитивы без оценок ниже средней пользователя и негативы - отдельно по сайтам
    shikimori_positive, shikimori_negative = negatives.split_signals(train[is_feed], NEGATIVE)
    mal_positive, mal_negative = negatives.split_signals(train[~is_feed], NEGATIVE)

    # для каких аниме у MAL есть сигнал
    known_ids = np.unique(mal_positive["anime_id"].to_numpy())
    known = np.isin(item_ids, known_ids)
    logger.info("аниме с сигналом MAL: %d из %d", int(known.sum()), len(item_ids))
    return TrainSignals(shikimori_positive, shikimori_negative, mal_positive, mal_negative, known)


def build_context(table: pd.DataFrame, catalog: np.ndarray) -> Context:
    """Протокол E12 на val и видимые сигналы val-пользователей.

    :param table: Таблица взаимодействий.
    :param catalog: anime_id каталога.
    :returns: Context.
    """
    item_ids = np.sort(catalog)
    data = negatives.build_eval_data(table)
    fresh = sources.new_anime(catalog)

    # история val-пользователя: позитивы и негативы из input без спрятанного
    positive, negative = negatives.split_signals(data.visible, NEGATIVE)
    liked = column_index(positive, item_ids)
    disliked = column_index(negative, item_ids)
    return Context(item_ids, catalog, data, fresh, liked, disliked)


def user_metrics(ranked: np.ndarray, liked: set[int], hidden: set[int], fresh: set[int]) -> dict[str, float]:
    """Метрики списка по понравившемуся: в целом, по новым и старым аниме, и доля негативов.

    :param ranked: anime_id по убыванию балла.
    :param liked: Спрятанные ответы, которые пользователю понравились (не ниже его средней).
    :param hidden: Спрятанные негативы.
    :param fresh: Аниме после снимка MAL.
    :returns: Словарь метрик; NaN, если у пользователя нет таких ответов.
    """
    new_liked = liked & fresh
    old_liked = liked - fresh
    return {
        "ndcg@10": metrics.ndcg_at_k(ranked, liked, 10) if liked else np.nan,
        "recall@100": metrics.recall_at_k(ranked, liked, 100) if liked else np.nan,
        "recall@100 новые": metrics.recall_at_k(ranked, new_liked, 100) if new_liked else np.nan,
        "recall@100 старые": metrics.recall_at_k(ranked, old_liked, 100) if old_liked else np.nan,
        "негативы в top-100": metrics.recall_at_k(ranked, hidden, 100) if hidden else np.nan,
    }


def evaluate_scores(score_user: Callable[[int], np.ndarray], context: Context) -> pd.DataFrame:
    """Метрики каждого val-пользователя для функции «пользователь → баллы всех аниме».

    :param score_user: Функция user_id → вектор баллов (n_items,).
    :param context: Результат build_context.
    :returns: DataFrame: индекс user_id, колонки user_metrics.
    """
    ranker = protocol.make_score_ranker(score_user, context.item_ids)
    rankings = protocol.rank_users(ranker, context.data.cases, context.catalog)
    rows = {}
    for user_id, ranked in rankings.items():
        liked = context.data.liked_targets.get(user_id, set())
        hidden = context.data.hidden.get(user_id, set())
        rows[user_id] = user_metrics(ranked, liked, hidden, context.fresh)
    return pd.DataFrame.from_dict(rows, orient="index")


def evaluate_factors(item_factors: np.ndarray, context: Context) -> pd.DataFrame:
    """Метрики iALS: вектор пользователя - fold-in E12 по его позитивам и негативам.

    :param item_factors: Векторы аниме (n_items, factors).
    :param context: Результат build_context.
    :returns: DataFrame метрик по пользователям.
    """
    factors = np.asarray(item_factors, dtype=np.float64)
    gram = factors.T @ factors
    empty = np.array([], dtype=int)

    def score_user(user_id: int) -> np.ndarray:
        # один шаг iALS по истории при фиксированных векторах аниме
        liked = context.liked.get(user_id, empty)
        disliked = context.disliked.get(user_id, empty)
        vector = negatives.fold_in(factors, gram, liked, disliked, NEGATIVE)
        return factors @ vector

    return evaluate_scores(score_user, context)


def evaluate_ease(weights: np.ndarray, context: Context, negative_weight: float = 0.0) -> pd.DataFrame:
    """Метрики EASE: балл - сумма строк весов по позитивам минус по негативам.

    :param weights: Результат ease.fit_ease.
    :param context: Результат build_context.
    :param negative_weight: Сила отталкивания негативов (0 - не учитывать).
    :returns: DataFrame метрик по пользователям.
    """
    empty = np.array([], dtype=int)

    def score_user(user_id: int) -> np.ndarray:
        liked = context.liked.get(user_id, empty)
        disliked = context.disliked.get(user_id, empty)
        return ease.score_history(weights, liked, disliked, negative_weight)

    return evaluate_scores(score_user, context)


def signed(positive: pd.DataFrame, negative: pd.DataFrame, item_ids: np.ndarray) -> csr_matrix:
    """Матрица iALS: позитив 1, негатив -c/alpha (правило E12).

    :param positive: Позитивы.
    :param negative: Негативы.
    :param item_ids: Отсортированные anime_id каталога.
    :returns: Разреженная матрица (n_users, n_items).
    """
    return negatives.signed_matrix(positive, negative, item_ids, NEGATIVE.confidence)


def run_als(signals: TrainSignals, context: Context) -> dict[str, pd.DataFrame]:
    """Варианты iALS: только Shikimori, + MAL «в лоб», тёплый старт и априор MAL.

    Векторы с априором и опорный вариант обучаются одной реализацией (prior_als), чтобы разница
    шла от данных, а не от кода; строка implicit - проверка, что реализации согласны.

    :param signals: Результат load_signals.
    :param context: Результат build_context.
    :returns: {название варианта: метрики по пользователям}.
    """
    item_ids = context.item_ids
    factors = RETRIEVAL.factors
    shikimori = signed(signals.shikimori_positive, signals.shikimori_negative, item_ids)
    results = {}

    # опорный вариант: только Shikimori, точная реализация
    _, items = prior_als.fit_prior_als(shikimori, factors)
    results["iALS: только Shikimori"] = evaluate_factors(items, context)
    logger.info("готово: iALS только Shikimori")

    # проверка: то же самое средствами implicit
    model = als.fit_als(shikimori, factors)
    results["iALS: только Shikimori (implicit)"] = evaluate_factors(model.item_factors, context)

    # + MAL «в лоб»: одна матрица на всех (implicit - 49 тысяч строк)
    all_positive = pd.concat([signals.shikimori_positive, signals.mal_positive])
    all_negative = pd.concat([signals.shikimori_negative, signals.mal_negative])
    combined = signed(all_positive, all_negative, item_ids)
    model = als.fit_als(combined, factors)
    results["iALS: + MAL в лоб"] = evaluate_factors(model.item_factors, context)
    logger.info("готово: iALS + MAL в лоб")

    # предобучение: векторы аниме только по MAL; у аниме без сигнала MAL априора нет
    mal = signed(signals.mal_positive, signals.mal_negative, item_ids)
    pretrained = als.fit_als(mal, factors)
    prior = np.asarray(pretrained.item_factors, dtype=np.float64)
    prior[~signals.known] = 0.0

    # тёплый старт: начать с векторов MAL и дальше учиться только на Shikimori
    _, items = prior_als.fit_prior_als(shikimori, factors, init_items=prior)
    results["iALS: тёплый старт MAL"] = evaluate_factors(items, context)
    logger.info("готово: iALS тёплый старт")

    # априор: векторы старых аниме тянутся к векторам MAL с силой s, новые - как обычно
    for strength in PRIOR_STRENGTHS_ALS:
        per_item = np.where(signals.known, strength, 0.0)
        _, items = prior_als.fit_prior_als(shikimori, factors, item_prior=prior,
                                           prior_strength=per_item, init_items=prior)
        results[f"iALS: априор MAL, s={strength:g}"] = evaluate_factors(items, context)
        logger.info("готово: iALS априор s=%g", strength)
    return results


def best_by_ndcg(results: dict[str, pd.DataFrame], names: list[str]) -> str:
    """Вариант с наибольшим средним ndcg@10 по понравившемуся.

    :param results: Метрики вариантов.
    :param names: Из каких вариантов выбирать.
    :returns: Название лучшего.
    """
    means = {name: results[name]["ndcg@10"].mean() for name in names}
    return max(means, key=means.get)


def run_ease(signals: TrainSignals, context: Context) -> dict[str, pd.DataFrame]:
    """Варианты EASE: подбор λ на Shikimori, учёт негативов, + MAL «в лоб» и априор MAL.

    :param signals: Результат load_signals.
    :param context: Результат build_context.
    :returns: {название варианта: метрики по пользователям}.
    """
    item_ids = context.item_ids
    shikimori, _ = build_matrix(signals.shikimori_positive, item_ids)
    gram = ease.gram_matrix(shikimori)
    results = {}

    # обычный EASE на Shikimori: подбор λ
    weights_by_lambda = {}
    for regularization in EASE_LAMBDAS:
        weights = ease.fit_ease(gram, regularization)
        weights_by_lambda[regularization] = weights
        results[f"EASE: только Shikimori, λ={regularization:g}"] = evaluate_ease(weights, context)
    best_name = best_by_ndcg(results, list(results))
    best_lambda = EASE_LAMBDAS[list(results).index(best_name)]
    logger.info("готово: EASE на Shikimori, лучшая λ = %g", best_lambda)

    # негативы истории отталкивают кандидатов
    best_weights = weights_by_lambda.pop(best_lambda)
    weights_by_lambda.clear()
    for negative_weight in NEGATIVE_WEIGHTS:
        name = f"EASE: только Shikimori, λ={best_lambda:g}, негативы ×{negative_weight:g}"
        results[name] = evaluate_ease(best_weights, context, negative_weight)
    del best_weights

    # + MAL «в лоб»: совместные просмотры обоих сайтов в одной матрице
    mal, _ = build_matrix(signals.mal_positive, item_ids)
    mal_gram = ease.gram_matrix(mal)
    combined_gram = gram + mal_gram
    for regularization in EASE_MAL_LAMBDAS:
        weights = ease.fit_ease(combined_gram, regularization)
        results[f"EASE: + MAL в лоб, λ={regularization:g}"] = evaluate_ease(weights, context)
    del combined_gram
    logger.info("готово: EASE + MAL в лоб")

    # предобучение: EASE только на MAL - априор B0
    prior = ease.fit_ease(mal_gram, MAL_LAMBDA)
    del mal_gram

    # столбцы старых аниме тянутся к B0 с силой s, столбцы новых - обычный EASE с лучшей λ
    for strength in PRIOR_STRENGTHS_EASE:
        per_column = np.where(signals.known, strength, best_lambda)
        weights = ease.fit_ease(gram, per_column, prior=prior)

        # те же веса с разной силой отталкивания негативов истории
        for negative_weight in PRIOR_NEGATIVE_WEIGHTS:
            name = f"EASE: априор MAL, s={strength:g}, негативы ×{negative_weight:g}"
            results[name] = evaluate_ease(weights, context, negative_weight)
        logger.info("готово: EASE априор s=%g", strength)
    return results


def run() -> dict[str, pd.DataFrame]:
    """E15 целиком: iALS и EASE с MAL «в лоб», тёплым стартом и априором, те же val-пользователи.

    :returns: {название варианта: метрики по пользователям}.
    """
    table, catalog = store.load_interactions()
    context = build_context(table, catalog)
    signals = load_signals(table, context.item_ids)
    del table

    results = run_als(signals, context)
    ease_results = run_ease(signals, context)
    results.update(ease_results)
    return results


def table_for(results: dict[str, pd.DataFrame], names: list[str]) -> pd.DataFrame:
    """Средние метрик и парные разницы с первым вариантом из names (95% bootstrap).

    :param results: Результат run.
    :param names: Варианты; первый - опорный.
    :returns: Результат negatives.compare_to_reference.
    """
    chosen = {name: results[name] for name in names}
    return negatives.compare_to_reference(chosen)


def main() -> None:
    """Печатает таблицы E15: iALS и EASE, у каждого - разница со своим «только Shikimori»."""
    results = run()
    als_names = [name for name in results if name.startswith("iALS")]
    ease_names = [name for name in results if name.startswith("EASE")]
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60):
        for names in (als_names, ease_names):
            table = table_for(results, names)
            means = table[[column for column in table.columns if not column.startswith("Δ")]]
            diffs = table[[column for column in table.columns if column.startswith("Δ")]]
            print(means.to_string())
            print()
            print(diffs.to_string())
            print()


if __name__ == "__main__":
    # подробные логи по шагам; уровень - переменная окружения RECSYS_LOG_LEVEL (по умолчанию INFO, таблицы - DEBUG)
    logs.enable()
    main()
