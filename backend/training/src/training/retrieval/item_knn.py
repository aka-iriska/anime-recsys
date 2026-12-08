from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags

from core import logs
from core.settings import EVALUATION
from training.evaluation import protocol
from training.interactions import store
from training.interactions.matrix import build_histories, build_train_matrix
from training.retrieval import popularity

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


def user_weights(matrix: csr_matrix, form: int = 0) -> np.ndarray:
    """Вес вклада каждого пользователя в сходство между аниме.

    :param matrix: Матрица (n_users, n_items) из matrix.build_train_matrix.
    :param form: Форма веса,
        где 0 - 1/n;
        1 - 1/sqrt(n);
        2 - 1/log(1 + n).
    :returns: Вектор формы (n_users,) из положительных чисел.
    """

    completed = np.asarray(matrix.sum(axis=1)).ravel()  # сумма строки: сколько аниме досмотрел каждый пользователь
    completed = np.maximum(completed, 1)  # пустая строка: делим на 1, а не на 0
    match form:
        case 1:
            return 1/np.sqrt(completed)
        case 2:
            # log(1 + n): при n = 1 обычный log дал бы деление на 0
            return 1/np.log1p(completed)

    return 1/completed


def item_similarity(matrix: csr_matrix, weights: np.ndarray) -> np.ndarray:
    """Косинусное сходство между аниме с учётом весов пользователей.

    :param matrix: Матрица (n_users, n_items) из matrix.build_train_matrix с 1, если человек посмотрел аниме и 0, если нет.
    :param weights: Вес каждого пользователя, форма (n_users,).
    :returns: Матрица (n_items, n_items) типа float32: симметричная, значения от 0
        до 1, на диагонали 0 (аниме не должно быть похоже само на себя).

    Что считаем: для пары аниме A и B - взвешенное число общих зрителей,
    делённое на корень из произведения взвешенных размеров их аудиторий
    (нормировка на популярность, чтобы хиты не были «похожи на всё»).
    """

    weighted = diags(weights) @ matrix  # каждая строка (пользователь) умножена на его вес

    # взвешенные общие зрители пар: Σ_пользователей вес × (смотрел A) × (смотрел B)
    co_viewers = (matrix.T @ weighted).toarray()  # (n_items, n_items), плотная: ~150 МБ
    audience = np.asarray(weighted.sum(axis=0)).ravel()  # взвешенный размер аудитории каждого аниме, (n_items,)

    # нормировка на размеры аудиторий обеих аниме; пустая аудитория даёт 0, а не деление на 0
    multiply_audience = np.outer(audience, audience) # [i, j] равен a[i] * b[j]
    denominator = np.sqrt(multiply_audience) # Итого: знаменатель для косинусного сходства
    zeros = np.zeros_like(co_viewers)
    similarity = np.divide(co_viewers, denominator, out=zeros, where=denominator > 0)

    np.fill_diagonal(similarity, 0.0)  # аниме не должно быть похоже само на себя
    logs.matrix(logger, "матрица сходства аниме x аниме", similarity)
    return similarity.astype(np.float32)


def score_candidates(similarity: np.ndarray, history: np.ndarray) -> np.ndarray:
    """Балл каждого аниме каталога для пользователя по его истории.

    :param similarity: Матрица сходства (n_items, n_items).
    :param history: Индексы столбцов (не anime_id) аниме, которые досмотрел
        пользователь; может быть пустым.
    :returns: Вектор формы (n_items,): чем больше, тем лучше кандидат.

    Идея: балл аниме - сумма его сходств с тем, что пользователь уже досмотрел.

    Подсказки:
    - Выбери строки матрицы для history и просуммируй их по оси 0.
    - Пустая история должна дать нулевой вектор, а не ошибку.
    - Аниме из history получат баллы тоже, но они отфильтрованы выше (их нет в
      кандидатах), поэтому здесь убирать их не нужно.
    - Подумай, что произойдёт, если у пользователя 500 досмотренных и 5: баллы
      первого будут больше просто из-за размера истории. Для порядка внутри одного
      пользователя это не важно.
    """
    # для каждого пользователя в history смотрим его историю
    taste = similarity[history].sum(axis=0) # общий вектор "вкуса" пользователя

    # по этой истории в матрице similarity находим похожие аниме
    return taste


def make_item_knn_ranker(
    similarity: np.ndarray,
    item_ids: np.ndarray,
    histories: dict[int, np.ndarray],
) -> protocol.Ranker:
    """Ранжер по сходству с историей пользователя.

    Пользователь без истории получает нулевые баллы, и порядок для него задаётся
    только по anime_id (в будущем сюда можно подставить популярность).

    :param similarity: Матрица сходства (n_items, n_items).
    :param item_ids: Отсортированный массив anime_id (порядок строк и столбцов).
    :param histories: Результат build_histories.
    :returns: Функция ranker(user_id, candidates).
    """
    empty = np.array([], dtype=int)

    def score_user(user_id: int) -> np.ndarray:
        # сумма сходств каждого аниме с историей пользователя
        history = histories.get(user_id, empty)
        return score_candidates(similarity, history)

    return protocol.make_score_ranker(score_user, item_ids)


def check_criterion(results: pd.DataFrame, model: str, baseline: str = "popularity") -> dict[str, bool]:
    """Проверяет критерий успеха: точность не ниже EVALUATION.accuracy_share от baseline, покрытие в EVALUATION.coverage_factor раз больше.

    :param results: Таблица метрик (колонки - модели, строки - метрики).
    :param model: Название оцениваемой модели.
    :param baseline: Название опорной модели.
    :returns: {'accuracy': bool, 'coverage': bool}.
    """
    ndcg_min = EVALUATION.accuracy_share * results.loc["ndcg@10", baseline]
    coverage_min = EVALUATION.coverage_factor * results.loc["coverage@10", baseline]
    accurate = results.loc["ndcg@10", model] >= ndcg_min
    diverse = results.loc["coverage@10", model] >= coverage_min
    return {"accuracy": accurate, "coverage": diverse}


def main(group: str = "val") -> None:
    """Строит item-item модель по train, оценивает её на val и сравнивает с популярностью.

    :param group: 'val' или 'test'. Тест оставляем для финального сравнения.
    """
    table, catalog = store.load_interactions()
    cases = protocol.build_cases(table, group)

    matrix, user_ids, item_ids = build_train_matrix(table, catalog)
    weights = user_weights(matrix)
    similarity = item_similarity(matrix, weights)

    histories = build_histories(table, group, item_ids)
    popularity_scores = popularity.popularity_scores(table)
    rankers = {
        "popularity": popularity.make_popularity_ranker(popularity_scores),
        "item_knn": make_item_knn_ranker(similarity, item_ids, histories),
    }

    # одна и та же оценка для всех моделей на одних и тех же пользователях
    metrics_by_model = {}
    for name, ranker in rankers.items():
        metrics_by_model[name] = protocol.evaluate(ranker, cases, catalog)
    results = pd.DataFrame(metrics_by_model)

    print(f"group={group}, users={len(cases)}, catalog={len(catalog)}, train users={len(user_ids)}")
    rounded = results.round(4)
    print(rounded.to_string())
    criterion = check_criterion(results, "item_knn")
    print("criterion:", criterion)


if __name__ == "__main__":
    # подробные логи по шагам; уровень - переменная окружения RECSYS_LOG_LEVEL (по умолчанию INFO, таблицы - DEBUG)
    logs.enable()
    main()
