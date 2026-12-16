import numpy as np
import pandas as pd

from core.settings import RETRIEVAL
from training.s3_ranker import dataset as rd


def test_top_candidates_skip_known_and_keep_scores():
    """Кандидаты не включают уже известное и идут по убыванию балла; исходные баллы не меняются."""
    n_items = RETRIEVAL.n_candidates + 10
    scores = np.arange(n_items, dtype=np.float64)
    known = np.array([n_items - 1, n_items - 2])

    top, top_scores = rd.top_candidates(scores, known)

    assert len(top) == RETRIEVAL.n_candidates
    assert not np.isin(known, top).any()
    assert np.all(np.diff(top_scores) <= 0)
    assert scores[n_items - 1] == n_items - 1


def test_input_negatives_below_user_mean():
    """Негатив val-пользователя - оценка ниже его средней по явным оценкам input."""
    table = pd.DataFrame({
        "user_id": [1] * 6,
        "anime_id": [10, 20, 30, 40, 50, 60],
        "score": [9, 9, 8, 8, 3, 0],
        "split": ["val_input"] * 6,
    })
    item_ids = np.array([10, 20, 30, 40, 50, 60])

    negatives = rd.input_negatives(table, "val", item_ids)

    assert negatives[1].tolist() == [4]
