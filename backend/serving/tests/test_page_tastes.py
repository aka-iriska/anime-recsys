import numpy as np

from serving.recommender import Recommender


class FakeRecommender(Recommender):
    """Recommender без моделей: вкус показанного задаётся словарём."""

    def __init__(self, taste_of: dict[int, int]):
        """Запоминает вкус каждого показанного аниме."""
        # pylint: disable=super-init-not-called
        self.taste_of = taste_of

    def catalog_history(self, history):
        """Всё показанное - из каталога."""
        return [int(a) for a in history]

    def candidate_tastes(self, anime_ids, history_ids, tastes):
        """Вкус берётся из словаря."""
        return np.array([self.taste_of[int(a)] for a in anime_ids], dtype=int)


def test_page_slots_continue_shares_of_whole_feed():
    """Места вкусов на второй странице - доля от 20 мест минус занятое на первой."""
    history_tastes = np.array([0] * 12 + [1] * 6 + [2] * 2)
    shown = list(range(10))
    recommender = FakeRecommender({a: 0 for a in range(8)} | {8: 1, 9: 2})

    slots = recommender.page_taste_slots(history_tastes, history_ids=[], shown=shown, k=10)

    # на 20 мест: 1 + 17 · доля → [11, 6, 3]; занято [8, 1, 1]
    assert slots.tolist() == [3, 5, 2]


def test_first_page_slots_are_plain_shares():
    """Без показанного места - обычная раздача по размеру вкусов."""
    recommender = FakeRecommender({})
    slots = recommender.page_taste_slots(np.array([0] * 12 + [1] * 6 + [2] * 2), [], [], 10)
    assert slots.tolist() == [5, 3, 2]
