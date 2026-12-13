import numpy as np
import pandas as pd

from core.feedback import UserSignals
from training.evaluation import feed_metrics as fm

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
