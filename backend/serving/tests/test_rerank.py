import numpy as np
import pandas as pd

from serving.domain.rerank import Candidates, FeedRules, allowed_by_prequel, rerank

# пять кандидатов: 1, 2, 3 - одна франшиза, 4 и 5 - сами по себе; баллы по убыванию
ANIME = np.array([1, 2, 3, 4, 5])
SCORES = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
FLAT_POPULARITY = np.zeros(5)
FRANCHISE = pd.Series(["a", "a", "a", "anime_4", "anime_5"], index=ANIME)


def feed(k: int = 3, completed: set[int] | None = None, penalty: np.ndarray | None = None,
         popularity: np.ndarray = FLAT_POPULARITY, scores: np.ndarray = SCORES, **rule_params) -> list[int]:
    """Лента по умолчанию без правила приквела и без штрафа; правила задаются явно."""
    params = {"prequels": {}, "max_per_franchise": None, "popularity_weight": 0.0, "require_prequel": False}
    params.update(rule_params)
    rules = FeedRules(franchise_of=FRANCHISE, **params)
    candidates = Candidates(ANIME, scores, popularity, penalty)
    history = completed or set()
    ranked = rerank(candidates, history, rules, k=k)
    return ranked.tolist()


def test_without_rules_keeps_ranking_order():
    """Без правил лента повторяет порядок баллов."""
    assert feed() == [1, 2, 3]


def test_franchise_limit_lets_next_franchises_up():
    """Лимит на франшизу пропускает вперёд аниме других франшиз."""
    assert feed(max_per_franchise=1) == [1, 4, 5]
    assert feed(max_per_franchise=2) == [1, 2, 4]


def test_franchise_limit_backfills_when_not_enough_franchises():
    """Если разных франшиз не хватает, лента добирается отложенными."""
    # разных франшиз всего три, а лента длиной 4: добираем лучшим отложенным
    assert feed(max_per_franchise=1, k=4) == [1, 4, 5, 2]


def test_prequel_rule_hides_sequel_until_prequel_completed():
    """Продолжение скрыто, пока не досмотрен его приквел."""
    prequels = {2: {1}}
    empty = set()
    before = allowed_by_prequel(ANIME, empty, prequels)
    after = allowed_by_prequel(ANIME, {1}, prequels)
    assert before.tolist() == [True, False, True, True, True]
    assert after.tolist() == [True, True, True, True, True]
    assert feed(prequels=prequels, require_prequel=True) == [1, 3, 4]


def test_any_completed_prequel_is_enough():
    """Для показа продолжения хватает любого досмотренного приквела."""
    prequels = {3: {1, 2}}
    candidates = np.array([3])
    allowed = allowed_by_prequel(candidates, {2}, prequels)
    assert allowed.tolist() == [True]


def test_popularity_penalty_moves_popular_down():
    """Штраф за популярность сдвигает популярное аниме вниз."""
    popularity = np.array([10.0, 0.0, 0.0, 0.0, 0.0])
    assert feed(k=2, popularity=popularity, popularity_weight=1.0) == [2, 3]


def test_ties_keep_input_order():
    """При равных баллах сохраняется исходный порядок кандидатов."""
    assert feed(k=5, scores=np.ones(5)) == [1, 2, 3, 4, 5]


def test_everything_filtered_gives_empty_feed():
    """Если правило приквела убрало всех кандидатов, лента пустая."""
    prequels = {a: {99} for a in ANIME.tolist()}
    assert feed(prequels=prequels, require_prequel=True) == []


def test_penalty_pushes_candidate_down():
    """Понижение за близость к негативу опускает кандидата ниже соседей."""
    # SCORES стандартизуются в (1.41, 0.71, 0, -0.71, -1.41); понижение 2 опускает 1-го на третье место
    penalty = np.array([2.0, 0.0, 0.0, 0.0, 0.0])
    assert feed(penalty=penalty) == [2, 3, 1]


def test_penalty_follows_prequel_filter():
    """Понижение остаётся у своего кандидата, когда правило приквела убирает других."""
    prequels = {2: {99}}
    penalty = np.array([0.0, 0.0, 5.0, 0.0, 0.0])
    assert feed(require_prequel=True, prequels=prequels, penalty=penalty, k=4) == [1, 4, 5, 3]


def test_seven_sequels_from_different_franchises_leave_room_for_discovery():
    """Из семи продолжений разных франшиз в десятке остаются три лучших."""
    ids = np.arange(1, 15)
    scores = np.arange(14, 0, -1)
    candidates = Candidates(ids, scores, np.zeros(14))
    franchises = pd.Series(ids, index=ids)
    prequels = {i: {100 + i} for i in range(1, 8)}
    rules = FeedRules(franchise_of=franchises, prequels=prequels)
    completed = set(range(101, 108))

    ranked = rerank(candidates, completed, rules, k=10)
    assert ranked.tolist() == [1, 2, 3, 8, 9, 10, 11, 12, 13, 14]


def test_sequel_limit_yields_only_after_other_allowed_titles_run_out():
    """При доборе повтор темы предпочтительнее лишнего сиквела, запрет приквела обязателен."""
    prequels = {1: {99}, 2: {10}, 3: {10}}
    themes = {4: frozenset({7}), 5: frozenset({7})}
    ranked = feed(
        k=5, completed={10}, require_prequel=True, prequels=prequels,
        max_sequels=1, theme_of=themes, max_per_theme=1,
    )
    assert ranked == [2, 4, 5, 3]


def test_sequel_quota_counts_only_selected_candidates():
    """Отложенный из-за франшизы сиквел не занимает место другого продолжения."""
    prequels = {2: {10}, 4: {11}}
    ranked = feed(prequels=prequels, max_per_franchise=1, max_sequels=1)
    assert ranked == [1, 4, 5]


def test_sequel_limit_can_be_disabled_or_set_to_zero():
    """Без лимита сохраняется порядок баллов, при нуле вперёд проходят самостоятельные тайтлы."""
    prequels = {1: {10}, 2: {11}}
    assert feed(prequels=prequels, max_sequels=None) == [1, 2, 3]
    assert feed(prequels=prequels, max_sequels=0) == [3, 4, 5]
