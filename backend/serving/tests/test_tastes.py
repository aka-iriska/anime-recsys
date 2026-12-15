import numpy as np

from serving.rerank import pick_with_limits
from serving.tastes import group_history, pick_medoids, taste_slots

# две плотные группы похожего (0-3 и 4-5) и одиночный выброс 6
SIMILARITY = np.array([
    [1.0, 0.9, 0.9, 0.9, 0.0, 0.0, 0.1],
    [0.9, 1.0, 0.9, 0.9, 0.0, 0.0, 0.0],
    [0.9, 0.9, 1.0, 0.9, 0.0, 0.0, 0.0],
    [0.9, 0.9, 0.9, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 1.0, 0.8, 0.1],
    [0.0, 0.0, 0.0, 0.0, 0.8, 1.0, 0.0],
    [0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 1.0],
])


def test_medoids_cover_groups_not_outliers():
    """Центрами становятся аниме из плотных групп, а не одиночный выброс."""
    medoids = pick_medoids(SIMILARITY, 2)
    assert medoids[0] in {0, 1, 2, 3}
    assert medoids[1] in {4, 5}


def test_history_splits_into_similar_groups():
    """Похожие аниме попадают в одну группу."""
    labels = group_history(SIMILARITY, 2)
    assert len(set(labels[:4])) == 1
    assert labels[4] == labels[5]
    assert labels[0] != labels[4]


def test_slots_give_each_taste_one_and_rest_by_size():
    """Каждый вкус получает место, остальные - пропорционально размеру; всего k."""
    slots = taste_slots(np.array([12, 6, 2]), 10)
    assert slots.tolist() == [5, 3, 2]
    assert slots.sum() == 10


def test_more_tastes_than_slots_go_to_largest():
    """Если вкусов больше мест, места достаются крупнейшим."""
    assert taste_slots(np.array([1, 5, 3]), 2).tolist() == [0, 1, 1]


def test_taste_limit_lets_other_tastes_up():
    """Вкус, занявший свои места, пропускает вперёд другие; не хватило - добираем отложенными."""
    order = np.arange(5)
    franchises = np.array(["a", "b", "c", "d", "e"])
    tastes = np.array([0, 0, 0, 1, 1])
    picked = pick_with_limits(order, franchises, 4, None, tastes, np.array([2, 1]))
    assert picked == [0, 1, 3, 2]
