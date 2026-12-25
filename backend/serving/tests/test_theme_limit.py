import numpy as np
import pandas as pd

from serving.domain.rerank import Candidates, FeedRules, pick_with_limits, rerank

# пять кандидатов разных франшиз; баллы по убыванию; 1, 2, 3 - исэкай (7), 3 и 4 - ещё и школа (8)
ANIME = np.array([1, 2, 3, 4, 5])
SCORES = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
FRANCHISE = pd.Series(["a", "b", "c", "d", "e"], index=ANIME)
THEME_OF = {1: frozenset({7}), 2: frozenset({7}), 3: frozenset({7, 8}), 4: frozenset({8})}


def feed(k: int, max_per_theme: int | None) -> list[int]:
    """Лента без остальных правил: только лимит темы."""
    rules = FeedRules(franchise_of=FRANCHISE, prequels={}, max_per_franchise=None, popularity_weight=0.0,
                      require_prequel=False, theme_of=THEME_OF, max_per_theme=max_per_theme)
    candidates = Candidates(ANIME, SCORES, np.zeros(5))
    completed = set()
    ranked = rerank(candidates, completed, rules, k=k)
    return ranked.tolist()


def test_without_theme_limit_keeps_order():
    """Без лимита темы лента повторяет порядок баллов."""
    assert feed(3, None) == [1, 2, 3]


def test_theme_limit_lets_other_themes_up():
    """Третий исэкай пропускает вперёд аниме другой темы и аниме без тем."""
    assert feed(3, 2) == [1, 2, 4]
    assert feed(4, 2) == [1, 2, 4, 5]


def test_anime_counts_in_every_own_theme():
    """Аниме с двумя темами занимает место в каждой: после 3 (исэкай и школа) школа 4 уже сверх лимита 1."""
    order = np.array([2, 3, 4])
    franchises = np.array(["a", "b", "c", "d", "e"])
    themes = [THEME_OF.get(int(a), frozenset()) for a in ANIME]
    picked = pick_with_limits(order, franchises, 2, None, themes=themes, max_per_theme=1)
    assert picked == [2, 4]


def test_theme_limit_backfills_when_not_enough():
    """Если других тем не хватает, лента добирается отложенными, лучшими первыми."""
    assert feed(5, 1) == [1, 4, 5, 2, 3]
