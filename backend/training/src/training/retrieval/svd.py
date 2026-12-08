from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import svds

from core import logs
from core.validation import require
from training.evaluation import protocol
from training.interactions import store
from training.interactions.matrix import build_histories, build_train_matrix
from training.retrieval import item_knn as knn
from training.retrieval import popularity

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


K_VALUES = (16, 32, 64, 128)  # размерности эмбеддингов, которые сравниваем на val
WEIGHT_FORM = 1  # форма веса пользователя из item_knn.user_weights (1 = 1/sqrt(n), лучшая по recall@100 в E02)
RETRIEVAL_METRICS = protocol.RETRIEVAL_METRICS  # главные метрики стадии retrieval


def fit_item_factors(matrix: csr_matrix, weights: np.ndarray, k: int) -> np.ndarray:
    """Векторы аниме - первые k правых сингулярных векторов взвешенной матрицы.

    :param matrix: Матрица (n_users, n_items) из matrix.build_train_matrix, значения 0/1.
    :param weights: Вес вклада каждого пользователя, форма (n_users,), из knn.user_weights.
    :param k: Размерность эмбеддинга, строго меньше min(n_users, n_items).
    :returns: Матрица факторов формы (n_items, k) типа float32: строка - вектор одного
        аниме; столбцы ортонормированы (Vᵀ·V ≈ единичная матрица).
    """
    n_users, n_items = matrix.shape
    if k >= min(n_users, n_items):
        smallest = min(n_users, n_items)
        raise ValueError(f"k={k} must be less than min(n_users, n_items)={smallest}")

    # умножаем строки на корень из веса: в произведении Xᵀ·X он встречается дважды, и
    # вклад пользователя в сходство аниме получается равным его весу, как в item-item
    row_scale = np.sqrt(weights)
    weighted = diags(row_scale) @ matrix

    # X  ≈  U · Σ · Vᵀ
    # U (n_users, k) как каждый пользователь «вписывается» в каждый фактор
    # Σ (k,) насколько каждый фактор важен
    # Vᵀ (k, n_items) как каждое аниме «вписывается» в каждый скрытый фактор
    sparse = csr_matrix(weighted)
    u, s, vt = svds(sparse, k=k, rng=0)

    # svds возвращает факторы по возрастанию важности: ставим самые важные первыми
    vt = vt[np.argsort(-s)]
    logs.matrix(logger, "SVD: U, векторы пользователей", u)
    logs.matrix(logger, "SVD: Vt, векторы аниме (строки - факторы)", vt)

    # делаем копию матрицы с ПОСТРОЧНЫМ расположением; транспонируем, чтобы строка = вектор одного аниме
    return np.ascontiguousarray(vt.T, dtype=np.float32)


def fold_in(item_factors: np.ndarray, history: np.ndarray) -> np.ndarray:
    """Вектор пользователя из его истории (проекция, без обучения).

    :param item_factors: Матрица (n_items, k) из fit_item_factors.
    :param history: Индексы строк item_factors (не anime_id) аниме, которые досмотрел
        пользователь; может быть пустым.
    :returns: Вектор формы (k,) типа float32. Для пустой истории - нулевой вектор.

    Идея: вектор пользователя - сумма векторов аниме из его истории. Это то же самое,
    что умножить его бинарный вектор «что смотрел» (длины n_items) на матрицу факторов.
    """
    result = np.zeros(shape=item_factors.shape[1])

    user_animes = item_factors[history] # (m_items, k)
    result = user_animes.sum(axis=0)

    return result


def check_item_factors(item_factors: np.ndarray, k: int, n_items: int) -> None:
    """Проверяет форму и свойства факторов; при нарушении бросает ValueError.

    :param item_factors: Результат fit_item_factors.
    :param k: Ожидаемая размерность.
    :param n_items: Число аниме в каталоге.
    """
    require(item_factors.shape == (n_items, k), f"Factors must have shape ({n_items}, {k})")
    finite = np.isfinite(item_factors).all()
    require(finite, "Factors contain NaN or inf")
    gram = item_factors.T @ item_factors  # для ортонормированных столбцов это единичная матрица
    identity = np.eye(k)
    require(np.allclose(gram, identity, atol=1e-3), "Factor columns must be orthonormal")


def make_svd_ranker(
    item_factors: np.ndarray,
    item_ids: np.ndarray,
    histories: dict[int, np.ndarray],
) -> protocol.Ranker:
    """Ранжер по эмбеддингам: балл кандидата - скалярное произведение с вектором пользователя.

    Пользователь без истории получает нулевые баллы, порядок для него задаётся только
    по anime_id.

    :param item_factors: Матрица (n_items, k) из fit_item_factors.
    :param item_ids: Отсортированный массив anime_id (порядок строк item_factors).
    :param histories: Результат matrix.build_histories.
    :returns: Функция ranker(user_id, candidates).
    """
    empty = np.array([], dtype=int)

    def score_user(user_id: int) -> np.ndarray:
        # вектор пользователя - сумма векторов аниме из его истории
        history = histories.get(user_id, empty)
        user_vector = fold_in(item_factors, history)  # (k,)

        # баллы всех аниме каталога, (n_items,)
        return item_factors @ user_vector

    return protocol.make_score_ranker(score_user, item_ids)


def main(group: str = "val") -> None:
    """Сравнивает на val популярность, item-item и PureSVD при разных k.

    :param group: 'val' или 'test'. Тест оставляем для финального сравнения.
    """
    table, catalog = store.load_interactions()
    cases = protocol.build_cases(table, group)

    matrix, train_users, item_ids = build_train_matrix(table, catalog)
    weights = knn.user_weights(matrix, form=WEIGHT_FORM)
    histories = build_histories(table, group, item_ids)

    similarity = knn.item_similarity(matrix, weights)
    popularity_scores = popularity.popularity_scores(table)
    rankers = {
        "popularity": popularity.make_popularity_ranker(popularity_scores),
        "item_knn": knn.make_item_knn_ranker(similarity, item_ids, histories),
    }
    for k in K_VALUES:
        factors = fit_item_factors(matrix, weights, k)
        check_item_factors(factors, k, len(item_ids))
        rankers[f"svd_k{k}"] = make_svd_ranker(factors, item_ids, histories)

    # одна и та же оценка для всех моделей на одних и тех же пользователях
    metrics_by_model = {}
    for name, ranker in rankers.items():
        metrics_by_model[name] = protocol.evaluate(ranker, cases, catalog)
    results = pd.DataFrame(metrics_by_model)
    print(f"group={group}, users={len(cases)}, catalog={len(catalog)}, train users={len(train_users)}, weight form={WEIGHT_FORM}")
    print("метрики retrieval (главные):")
    main_metrics = results.loc[RETRIEVAL_METRICS].round(4)
    print(main_metrics.to_string())
    print("\nбонус (итоговый список, опираться на него не нужно):")
    bonus_metrics = results.drop(index=RETRIEVAL_METRICS).round(4)
    print(bonus_metrics.to_string())


if __name__ == "__main__":
    # подробные логи по шагам; уровень - переменная окружения RECSYS_LOG_LEVEL (по умолчанию INFO, таблицы - DEBUG)
    logs.enable()
    main()
