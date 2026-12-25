from __future__ import annotations

from typing import Sequence

import numpy as np


def graded_dcg(labels: Sequence[int]) -> float:
    """Суммирует усиления 2^r - 1 с логарифмической скидкой за позицию."""
    grades = np.asarray(labels, dtype=float)
    gains = np.exp2(grades) - 1
    positions = np.arange(grades.size) + 1
    discounts = np.log2(positions + 1)
    dcg = np.sum(gains / discounts)
    return float(dcg)


def graded_ndcg_at_k(ranked: Sequence[int], targets: dict[int, int], k: int) -> float:
    """Сравнивает выдачу с идеалом по всем ответам каталога, включая пропуски генератора."""
    if k <= 0:
        raise ValueError("k должно быть положительным")
    top = ranked[:k]
    unique = set(top)
    if len(unique) != len(top):
        raise ValueError("Повтор тайтла в выдаче")

    # Явные негативы и неизвестные ответы не добавляют полезности.
    relevant = {item: int(r) for item, r in targets.items() if r > 0}
    grades = relevant.values()
    ideal = sorted(grades, reverse=True)[:k]
    if not ideal:
        return 0.0
    actual = [relevant.get(item, 0) for item in top]
    actual_dcg = graded_dcg(actual)
    ideal_dcg = graded_dcg(ideal)
    return actual_dcg / ideal_dcg


def recall_at_k(ranked: Sequence[int], targets: set[int], k: int) -> float:
    """Доля спрятанных позитивов, попавших в первые k позиций.

    :param ranked: Id аниме по убыванию полезности.
    :param targets: Спрятанные ответы.
    :param k: Всего мест в топе.
    :returns: Число от 0 до 1.

    Знаменатель - число всех targets, а не k. Если у пользователя targets больше k,
    Recall@k не может достичь 1 даже у идеального ранжера: это нормально, метрика
    усредняется по пользователям. В targets всегда >= 1 элемент (проверено при
    подготовке данных), поэтому деления на ноль нет.
    """
    top_k = set(ranked[:k])  # первые k аниме из рекомендаций
    hits = top_k & targets  # из них те, что пользователь действительно досмотрел
    return len(hits) / len(targets)


def hit_rate_at_k(ranked: Sequence[int], targets: set[int], k: int) -> float:
    """Попал ли хотя бы один спрятанный позитив в первые k позиций.

    :param ranked: Id аниме по убыванию полезности.
    :param targets: Спрятанные ответы пользователя.
    :param k: Всего мест в топе.
    :returns: 1.0, если среди первых k есть хотя бы один target, иначе 0.0.
        Усреднение по пользователям даёт долю пользователей, которым модель
        угадала хотя бы одно аниме.
    """
    top_k = set(ranked[:k])  # первые k аниме из рекомендаций
    hits = top_k & targets  # из них те, что пользователь действительно досмотрел
    return 1.0 if len(hits) > 0 else 0.0


def ndcg_at_k(ranked: Sequence[int], targets: set[int], k: int) -> float:
    """NDCG@k с бинарной релевантностью: учитывает не только попадание, но и позицию.

    Попадание на позиции i (счёт с 1) даёт вклад 1 / log2(i + 1), то есть чем выше,
    тем больше. DCG - сумма вкладов по попаданиям в первых k позициях. IDCG - DCG
    идеального списка, где все targets стоят в начале; в нём не больше
    min(k, len(targets)) слагаемых.

    :param ranked: Id аниме по убыванию полезности (порядок важен).
    :param targets: Спрятанные ответы пользователя (минимум один).
    :param k: Всего мест в топе.
    :returns: DCG / IDCG, число от 0 до 1; 1.0, если все targets (или первые k из
        них) стоят в начале списка.
    """
    top_k = ranked[:k]  # порядок важен, поэтому список, а не множество

    # DCG: вклад каждого найденного ответа тем меньше, чем ниже его место
    dcg = 0.0
    for position, anime_id in enumerate(top_k, start=1):
        if anime_id in targets:
            dcg += 1 / np.log2(position + 1)

    # IDCG: тот же DCG, если бы все ответы (сколько поместится в топ-k) стояли первыми
    n_ideal = min(k, len(targets))
    idcg = 0.0
    for position in range(1, n_ideal + 1):
        idcg += 1 / np.log2(position + 1)
    return float(dcg / idcg)


def ranked_metrics(ranked: Sequence[int], targets: set[int], ks: Sequence[int]) -> dict[str, float]:
    """recall@k, hit_rate@k и ndcg@k одного списка для каждого k - общий шаг всех оценок.

    :param ranked: Id аниме по убыванию полезности.
    :param targets: Спрятанные ответы пользователя.
    :param ks: Значения k.
    :returns: {"recall@k": ..., "hit_rate@k": ..., "ndcg@k": ...} для каждого k по порядку.
    """
    row = {}
    for k in ks:
        row[f"recall@{k}"] = recall_at_k(ranked, targets, k)
        row[f"hit_rate@{k}"] = hit_rate_at_k(ranked, targets, k)
        row[f"ndcg@{k}"] = ndcg_at_k(ranked, targets, k)
    return row
