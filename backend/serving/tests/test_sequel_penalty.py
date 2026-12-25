import numpy as np
import pandas as pd

from core.settings import RerankSettings
from serving.domain.models import RerankRules
from serving.domain.recommender import Recommender

# 10 - старое продолжение 1, 11 - новое продолжение 1, 20 - старое продолжение 2, 30 - не продолжение
PREQUELS = {10: {1}, 11: {1}, 20: {2}}
AIRED = pd.to_datetime(pd.Series({10: "2015-04-01", 11: "2025-10-01", 20: "2010-01-01", 30: "2005-01-01"}))
CANDIDATES = np.array([10, 11, 20, 30])


def make_recommender(**settings) -> Recommender:
    """Recommender только с тем, что нужно понижению продолжений (без моделей)."""
    recommender = object.__new__(Recommender)
    rules_settings = RerankSettings(**settings)
    recommender.rules = RerankRules(prequels=PREQUELS, franchise_of=pd.Series(dtype=object),
                                    popularity=pd.Series(dtype=float), settings=rules_settings)
    recommender.aired_on = AIRED
    recommender.today = pd.Timestamp("2026-01-01")
    return recommender


def test_stale_sequel_of_history_is_lowered():
    """Понижается только давно вышедшее продолжение досмотренного; новое и не-продолжения - нет."""
    recommender = make_recommender(stale_sequel_years=2.0, stale_sequel_weight=1.5)
    penalty = recommender.sequel_penalty(CANDIDATES, history_ids=[1])
    assert penalty.tolist() == [1.5, 0.0, 0.0, 0.0]


def test_zero_weight_turns_penalty_off():
    """Вес 0 выключает понижение."""
    recommender = make_recommender(stale_sequel_weight=0.0)
    assert not recommender.sequel_penalty(CANDIDATES, history_ids=[1, 2]).any()


def test_feed_rules_use_sequel_limit_from_artifact():
    """Настройка из артефакта доходит до отбора карточек."""
    recommender = make_recommender(max_sequels=1)
    rules = recommender.feed_rules(popularity_weight=0.0)
    assert rules.max_sequels == 1
