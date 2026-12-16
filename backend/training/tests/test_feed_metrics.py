from types import SimpleNamespace

import numpy as np
import pandas as pd

from core.labels import UserSignals
from training.s5_evaluation import feed_metrics as fm

LINKS = pd.DataFrame({
    "source": [1, 1, 1, 2],
    "anime_id": [10, 10, 11, 20],
    "link": ["sequel", "franchise", "franchise", "related"],
})


def make_user(user_id: int, positives: list[int], feed: list[int]) -> fm.UserFeed:
    """Пользователь с историей и готовой лентой."""
    signals = UserSignals(positives=positives, negatives=[], seen=set(positives), favourites=[])
    return fm.UserFeed(user_id=user_id, signals=signals, feed=np.array(feed))


def test_linked_shares_count_sequels_and_any_link():
    """Продолжение истории - только связь sequel; связано - любая связь с любым аниме истории."""
    sequels = fm.links_from(LINKS, ("sequel",))
    related = fm.links_from(LINKS, ("sequel", "related", "franchise"))
    user = make_user(7, [1, 2], [10, 11, 20, 99])

    shares = fm.linked_shares([user], sequels, related)

    assert shares.loc[7, "sequel_share"] == 0.25
    assert shares.loc[7, "linked_share"] == 0.75


def test_outside_franchise_drops_linked_targets_and_users():
    """Ответы, связанные с историей, не считаются; пользователь без других ответов выпадает."""
    related = fm.links_from(LINKS, ("sequel", "related", "franchise"))
    users = [make_user(7, [1], [10, 50]), make_user(8, [2], [20])]
    cases = {7: ({1}, {10, 50}), 8: ({2}, {20})}

    outside = fm.outside_franchise_cases(users, cases, related)

    assert outside == {7: ({1}, {50})}


class PagedRecommender:
    """Выдача-заглушка: страница - следующие k аниме по порядку, кроме показанного."""

    def feed(self, positives, k=10, shown=(), **signals):
        """Страница без показанного; история и остальные сигналы не важны."""
        del positives, signals
        ids = [a for a in range(100, 125) if a not in set(shown)][:k]
        items = [SimpleNamespace(card=SimpleNamespace(anime_id=a)) for a in ids]
        return SimpleNamespace(items=items)


def test_pages_do_not_repeat_and_stop_when_empty():
    """Страницы идут подряд без повторов; когда кандидаты кончились, лента короче."""
    signals = UserSignals(positives=[1], negatives=[], seen={1}, favourites=[])
    feed = fm.build_pages(PagedRecommender(), signals, pages=5)
    assert feed.tolist() == list(range(100, 125))


def test_page_profile_splits_feed_into_pages():
    """Профиль считает доли отдельно на каждой странице."""
    user = make_user(7, [1], [10, 99, 98, 97])
    profile = fm.page_profile([user], LINKS, hits={99}, k=2)
    assert profile.loc[1, "продолжения истории"] == 0.5
    assert profile.loc[1, "хиты"] == 0.5
    assert profile.loc[2, "хиты"] == 0.0


def test_theme_repeats_count_most_frequent_theme_per_page():
    """На каждой странице считается самая частая тема; страница «повторяется» с THEME_REPEAT аниме одной темы."""
    theme_of = {10: frozenset({1}), 11: frozenset({1, 2}), 12: frozenset({1}), 13: frozenset({2})}
    user = make_user(7, [1], [10, 11, 12, 13, 99, 98])
    repeats = fm.theme_repeats([user], theme_of, k=3)
    assert repeats.loc[7, "max_theme"] == 2.0
    assert repeats.loc[7, "repeat_share"] == 0.5
