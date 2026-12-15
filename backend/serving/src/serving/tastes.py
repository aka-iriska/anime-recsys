from __future__ import annotations

import numpy as np


def pick_medoids(similarity: np.ndarray, n_groups: int) -> list[int]:
    """Центры групп истории: жадно добавляем аниме, которое лучше всех «покрывает» остальную историю.

    Покрытие аниме - его близость к ближайшему уже выбранному центру. На каждом шаге берём аниме,
    с которым сумма покрытий по всей истории растёт больше всего (шаг BUILD алгоритма k-medoids).
    Одиночные выбросы так центром не становятся: они почти ничего не покрывают.

    :param similarity: Близость аниме истории друг к другу, форма (n, n).
    :param n_groups: Сколько центров выбрать (не больше n).
    :returns: Номера аниме-центров в истории.
    """
    n = len(similarity)
    medoids = []
    covered = np.full(n, -np.inf)
    for _ in range(n_groups):
        # покрытие истории, если добавить центром каждое аниме
        gains = np.maximum(similarity, covered[None, :]).sum(axis=1)
        gains[medoids] = -np.inf

        # лучшее аниме становится центром
        best = int(np.argmax(gains))
        medoids.append(best)
        covered = np.maximum(covered, similarity[best])
    return medoids


def group_history(similarity: np.ndarray, n_groups: int) -> np.ndarray:
    """Делит историю на группы похожего - «вкусы»: каждое аниме идёт к ближайшему центру.

    :param similarity: Близость аниме истории друг к другу, форма (n, n).
    :param n_groups: Число групп (не больше n).
    :returns: Номер группы каждого аниме истории, форма (n,), группы 0 .. n_groups-1.
    """
    medoids = pick_medoids(similarity, n_groups)
    to_medoids = similarity[:, medoids]
    return to_medoids.argmax(axis=1)


def taste_slots(sizes: np.ndarray, k: int) -> np.ndarray:
    """Сколько мест ленты получает каждый вкус: по одному каждому, остальное - пропорционально размеру.

    Остаток делим методом наибольших остатков: сначала целые части долей, потом по одному месту
    вкусам с наибольшей дробной частью.

    :param sizes: Сколько аниме истории в каждом вкусе, форма (n_groups,).
    :param k: Длина ленты.
    :returns: Мест на вкус, форма (n_groups,), сумма - k (если вкусов не больше k).
    """
    n_groups = len(sizes)
    if n_groups > k:
        # вкусов больше, чем мест: по месту крупнейшим
        slots = np.zeros(n_groups, dtype=int)
        slots[np.argsort(-sizes, kind="stable")[:k]] = 1
        return slots

    # по одному месту каждому вкусу
    slots = np.ones(n_groups, dtype=int)
    rest = k - n_groups

    # остальное - пропорционально размеру: целые части, затем наибольшие остатки
    shares = rest * sizes / sizes.sum()
    whole = np.floor(shares).astype(int)
    slots = slots + whole
    left = rest - whole.sum()
    remainders = shares - whole
    slots[np.argsort(-remainders, kind="stable")[:left]] += 1
    return slots
