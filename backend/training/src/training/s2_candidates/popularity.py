from __future__ import annotations

import numpy as np
import pandas as pd

from core.config import SEED
from training.s1_protocol.holdout import protocol, store
from training.s1_protocol.holdout.protocol import Ranker


def item_popularity(completed: pd.DataFrame) -> pd.Series:
    """Популярность аниме: log(1 + число разных пользователей, досмотревших его).

    Одно определение для baseline, признака ranking и штрафа re-ranking в выдаче; разные
    только строки, по которым считаем. Считаются разные пользователи, а не строки, чтобы
    кит не перетянул популярность.

    :param completed: Строки досмотренного (user_id, anime_id).
    :returns: Series с индексом anime_id; аниме без зрителей в результат не входят.
    """
    # сколько разных пользователей досмотрели каждое аниме
    viewers = completed.groupby("anime_id")["user_id"].nunique()

    # log(1 + n): разница между 1 и 10 зрителями важнее, чем между 1000 и 1010
    counts = viewers.to_numpy()
    values = np.log1p(counts)
    return pd.Series(values, index=viewers.index, name="popularity")


def popularity_scores(table: pd.DataFrame) -> pd.Series:
    """Популярность аниме по train-пользователям сайта ленты.

    Считается только по строкам split == 'train' со статусом completed: val/test
    сюда попасть не должны (утечка). Пользователи другого сайта не учитываются (store.feed_rows).

    :param table: Таблица взаимодействий (user_id, anime_id, status, split, ...).
    :returns: Результат item_popularity по train-строкам; аниме без train-зрителей не входят.
    """
    mask = (table["split"] == "train") & (table["status"] == "completed")
    train_completed = store.feed_rows(table[mask])
    return item_popularity(train_completed)


def make_random_ranker(seed: int = SEED) -> Ranker:
    """Случайный ранжер: произвольный порядок кандидатов, воспроизводимый по seed."""
    # каждый вызов ranker даёт новую перестановку, но весь прогон воспроизводим по seed
    rng = np.random.default_rng(seed)

    def ranker(_user_id: int, candidates: np.ndarray) -> np.ndarray:
        """Перемешивает кандидатов независимо от истории пользователя."""
        # _user_id не используется: случайный порядок не зависит от пользователя.
        # permutation возвращает те же аниме, но в случайном порядке.
        return rng.permutation(candidates)

    return ranker


def make_popularity_ranker(scores: pd.Series) -> Ranker:
    """Ранжер по популярности: одинаков для всех пользователей."""
    def ranker(_user_id: int, candidates: np.ndarray) -> np.ndarray:
        """Сортирует кандидатов по популярности на обучающей выборке."""
        # Популярность каждого кандидата.
        # Аниме, которого нет в scores (никто из train его не досмотрел), получает 0 вместо пропуска.
        aligned = scores.reindex(candidates)
        filled = aligned.fillna(0)
        values = filled.to_numpy()

        # по убыванию популярности, при равенстве - по anime_id
        return protocol.rank_by_values(candidates, values)

    return ranker


def report_baselines(group: str = "val") -> None:
    """Считает метрики случайного и популярного ранжеров на выбранной группе.

    :param group: 'val' или 'test'.
    """
    table, catalog = store.load_interactions()
    cases = protocol.build_cases(table, group)

    scores = popularity_scores(table)
    rankers = {
        "random": make_random_ranker(),
        "popularity": make_popularity_ranker(scores),
    }

    # одна и та же оценка для всех моделей на одних и тех же пользователях
    metrics_by_model = {}
    for name, ranker in rankers.items():
        metrics_by_model[name] = protocol.evaluate(ranker, cases, catalog)
    results = pd.DataFrame(metrics_by_model)
    print(f"group={group}, users={len(cases)}, catalog={len(catalog)}")
    rounded = results.round(4)
    print(rounded.to_string())
