from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix

from core import config, logs
from core.settings import RETRIEVAL
from training.evaluation import metrics, protocol, stats
from training.interactions import store
from training.interactions.matrix import build_histories

GROUP = "val"  # test не трогаем
SNAPSHOT = "2022-03-27"  # дата снимка MAL: аниме, вышедшие позже, есть только у Shikimori

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Variant:
    """Чьи данные видит iALS и с каким весом.

    :cvar name: Название в таблице результатов.
    :cvar with_mal: Добавлять ли пользователей MAL.
    :cvar shikimori_weight: Значение клетки у пользователей Shikimori (у MAL - 1); implicit умножает его на alpha.
    :cvar factors: Длина векторов iALS.
    :cvar regularization: Штраф за размер векторов.
    """

    name: str
    with_mal: bool
    shikimori_weight: float = 1.0
    factors: int = RETRIEVAL.factors
    regularization: float = RETRIEVAL.regularization


VARIANTS = (
    Variant("только Shikimori", with_mal=False),
    Variant("+ MAL", with_mal=True),
    Variant("+ MAL, вес Shikimori 5", with_mal=True, shikimori_weight=5.0),
    Variant("+ MAL, вес Shikimori 20", with_mal=True, shikimori_weight=20.0),
    Variant("+ MAL, 256 факторов", with_mal=True, factors=256),
    Variant("+ MAL, регуляризация 10", with_mal=True, regularization=10.0),
)


def new_anime(catalog: np.ndarray) -> set[int]:
    """Аниме каталога, вышедшие после снимка MAL.

    :param catalog: anime_id каталога.
    :returns: Множество anime_id.
    """
    anime = pd.read_csv(config.SOURCE / "anime.csv", usecols=["anime_id", "aired_on"])
    aired = pd.to_datetime(anime.set_index("anime_id")["aired_on"], errors="coerce")
    aired = aired.reindex(catalog)
    return set(aired.index[aired > SNAPSHOT])


def train_matrix(table: pd.DataFrame, item_ids: np.ndarray, variant: Variant) -> csr_matrix:
    """Матрица позитивов train-пользователей варианта; клетки Shikimori - shikimori_weight.

    :param table: Таблица взаимодействий v4 (с колонкой source).
    :param item_ids: Отсортированные anime_id каталога.
    :param variant: Вариант.
    :returns: Разреженная матрица (n_users, n_items) типа float32.
    """
    rows = table[(table["split"] == "train") & table["is_positive"]]
    if not variant.with_mal:
        rows = rows[rows["source"] == "shikimori"]

    # значения клеток: вес Shikimori или 1 у другого сайта
    is_shikimori = (rows["source"] == "shikimori").to_numpy()
    values = np.where(is_shikimori, variant.shikimori_weight, 1.0).astype(np.float32)

    # номера строк и столбцов
    user_ids, user_rows = np.unique(rows["user_id"].to_numpy(), return_inverse=True)
    columns = np.searchsorted(item_ids, rows["anime_id"].to_numpy())
    shape = (len(user_ids), len(item_ids))
    return csr_matrix((values, (user_rows, columns)), shape=shape)


def fit(matrix: csr_matrix, variant: Variant) -> AlternatingLeastSquares:
    """iALS с длиной векторов и регуляризацией варианта.

    :param matrix: Результат train_matrix.
    :param variant: Вариант.
    :returns: Обученная модель.
    """
    model = AlternatingLeastSquares(
        factors=variant.factors,
        regularization=variant.regularization,
        alpha=RETRIEVAL.alpha,
        iterations=RETRIEVAL.iterations,
        random_state=config.SEED,
    )
    model.fit(matrix, show_progress=False)
    return model


def make_ranker(model: AlternatingLeastSquares, item_ids: np.ndarray, histories: dict[int, np.ndarray],
                weight: float) -> protocol.Ranker:
    """Ранжер iALS: история val-пользователя с тем же весом, что у Shikimori в обучении.

    :param model: Результат fit.
    :param item_ids: Отсортированные anime_id каталога.
    :param histories: Результат build_histories.
    :param weight: Значение клеток истории.
    :returns: Функция ranker(user_id, candidates).
    """
    empty = np.array([], dtype=int)
    n_items = len(item_ids)

    def score_user(user_id: int) -> np.ndarray:
        # история пользователя как строка матрицы и один шаг iALS по ней
        history = histories.get(user_id, empty)
        if len(history) == 0:
            return np.zeros(n_items, dtype=np.float32)
        values = np.full(len(history), weight, dtype=np.float32)
        zeros = np.zeros(len(history), dtype=int)
        row = csr_matrix((values, (zeros, history)), shape=(1, n_items))
        vector = model.recalculate_user(0, row)
        return model.item_factors @ vector

    return protocol.make_score_ranker(score_user, item_ids)


def user_metrics(ranked: np.ndarray, targets: set[int], fresh: set[int]) -> dict[str, float]:
    """Метрики списка: в целом, по ответам среди новых и старых аниме, доля новых в top-100.

    :param ranked: anime_id по убыванию балла.
    :param targets: Спрятанные ответы.
    :param fresh: Аниме после снимка MAL.
    :returns: Словарь метрик; recall по подмножеству - NaN, если таких ответов нет.
    """
    new_targets = targets & fresh
    old_targets = targets - fresh
    top = ranked[:100]
    return {
        "ndcg@10": metrics.ndcg_at_k(ranked, targets, 10),
        "recall@100": metrics.recall_at_k(ranked, targets, 100),
        "recall@100 новые": metrics.recall_at_k(ranked, new_targets, 100) if new_targets else np.nan,
        "recall@100 старые": metrics.recall_at_k(ranked, old_targets, 100) if old_targets else np.nan,
        "доля новых в top-100": float(np.isin(top, list(fresh)).mean()),
    }


def evaluate(ranker: protocol.Ranker, cases: dict, catalog: np.ndarray, fresh: set[int]) -> pd.DataFrame:
    """Метрики каждого val-пользователя.

    :param ranker: Функция ranker(user_id, candidates).
    :param cases: Результат protocol.build_cases.
    :param catalog: anime_id каталога.
    :param fresh: Аниме после снимка MAL.
    :returns: DataFrame: индекс user_id, колонки user_metrics.
    """
    rankings = protocol.rank_users(ranker, cases, catalog)
    rows = {}
    for user_id, ranked in rankings.items():
        rows[user_id] = user_metrics(ranked, cases[user_id][1], fresh)
    return pd.DataFrame.from_dict(rows, orient="index")


def compare(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Средние метрик и парные разницы с первым вариантом (95% bootstrap).

    :param results: {название: результат evaluate}; первый - опорный.
    :returns: DataFrame: строки - варианты.
    """
    names = list(results)
    reference = results[names[0]]
    rows = []
    for name in names:
        row = {"вариант": name}
        for column in reference.columns:
            values = results[name][column].dropna()
            base = reference[column].reindex(values.index)
            comparison = stats.compare(values, base)
            row[column] = round(comparison.value.mean, 4)
            row[f"Δ {column}"] = f"{comparison.diff.mean:+.4f} [{comparison.diff.low:+.4f}; {comparison.diff.high:+.4f}]"
        rows.append(row)
    return pd.DataFrame(rows).set_index("вариант")


def run() -> pd.DataFrame:
    """E13: iALS на Shikimori и на Shikimori + MAL, одни и те же val-пользователи.

    :returns: Результат compare.
    """
    table, catalog = store.load_interactions()
    item_ids = np.sort(catalog)
    cases = protocol.build_cases(table, GROUP)
    histories = build_histories(table, GROUP, item_ids)
    fresh = new_anime(catalog)
    logger.info("аниме каталога после %s: %d", SNAPSHOT, len(fresh))

    results = {}
    for variant in VARIANTS:
        matrix = train_matrix(table, item_ids, variant)
        model = fit(matrix, variant)
        ranker = make_ranker(model, item_ids, histories, variant.shikimori_weight)
        results[variant.name] = evaluate(ranker, cases, catalog, fresh)
        logger.info("готово: %s (пользователей в матрице %s)", variant.name, logs.num(matrix.shape[0]))
    return compare(results)


def main() -> None:
    """Печатает таблицу E13: средние и разницы с «только Shikimori»."""
    table = run()
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table[[column for column in table.columns if not column.startswith("Δ")]].to_string())
        print()
        print(table[[column for column in table.columns if column.startswith("Δ")]].to_string())


if __name__ == "__main__":
    # подробные логи по шагам; уровень - переменная окружения RECSYS_LOG_LEVEL (по умолчанию INFO, таблицы - DEBUG)
    logs.enable()
    main()
