import json

import numpy as np
import pandas as pd

from core import config
from training.s1_protocol import metrics
from training.s1_protocol.matrix import build_matrix
from training.s1_protocol.timeline import temporal
from training.s2_candidates import ease, temporal_eval
from training.s2_candidates.config import EASE
from training.s3_ranker import model

FEATURES = ["retrieval_score", "retrieval_rank"]


def retrieve(history, users, items, weights, window="A"):
    """Выбирает кандидатов только по состоянию списка на начало окна."""
    profiles = history.groupby("user_id").indices
    frames = []
    for user in users:
        profile = history.iloc[profiles[user]]
        known = np.searchsorted(items, profile.anime_id)
        labels = profile.r.fillna(0).to_numpy(dtype=int)
        scores = temporal_eval.profile_scores(weights, known, labels, "binary", 0.0)
        top = temporal_eval.unseen_top(scores, known)

        # Номер строки внутри запроса начинается с единицы.
        frames.append(pd.DataFrame({
            "group": window, "user_id": user, "anime_id": items[top],
            "retrieval_score": scores[top], "retrieval_rank": np.arange(1, len(top) + 1),
        }))
    return pd.concat(frames, ignore_index=True)


def label_candidates(candidates, table):
    """Присоединяет ответы без добавления пропущенных EASE тайтлов и сохраняет исходный r."""
    keys = ["user_id", "anime_id"]
    answers = table.loc[table.part == "target", keys + ["r"]]
    rows = candidates.merge(answers, how="left", on=keys, validate="one_to_one")
    rows["label"] = rows.r.fillna(0).clip(lower=0).astype(int)
    return rows


def training_rows(rows):
    """Оставляет для обучения только списки с найденными позитивами."""
    best = rows.groupby("user_id").label.transform("max")
    return rows[best > 0].sort_values(["user_id", "retrieval_rank"])


def score_groups(rows, targets, order="retrieval_rank"):
    """Считает NDCG@10 и потолок при идеальной перестановке сотни кандидатов."""
    lists = rows.sort_values(order, kind="stable").groupby("user_id").anime_id.agg(list)
    scores = []
    for user, answers in targets.groupby("user_id"):
        relevant = dict(zip(answers.anime_id, answers.r, strict=True))
        ranked = lists.get(user, [])
        ideal_pool = sorted(ranked, key=lambda item: relevant.get(item, 0), reverse=True)
        scores.append({
            "user_id": user,
            "ndcg@10": metrics.graded_ndcg_at_k(ranked, relevant, 10),
            "ceiling@10": metrics.graded_ndcg_at_k(ideal_pool, relevant, 10),
        })
    return pd.DataFrame(scores)


def run() -> None:
    """Готовит группы A и проверяет их загрузку в CatBoost без обучения и обращения к B или C."""
    table, start, end = temporal.load_window("A")
    history, positives, targets, cold = temporal_eval.validation_groups(table)
    items = np.sort(history.anime_id.unique())
    matrix, _ = build_matrix(positives, items)
    gram = ease.gram_matrix(matrix)
    weights = ease.fit_ease(gram, EASE.regularization)

    # Сначала замораживаем выдачу, затем раскрываем ответы для разметки.
    candidates = retrieve(history, targets.user_id.unique(), items, weights)
    rows = label_candidates(candidates, table)
    scores = score_groups(rows, targets)
    train = training_rows(rows)
    if train.empty:
        raise ValueError("EASE не нашёл ни одного позитива в окне A")
    pool = model.make_pool(train, FEATURES, partial=True)

    # Сохраняем отдельно данные для обучения и диагностику всех запросов.
    output = config.PROCESSED / "ranking_v1_window_a"
    output.mkdir(exist_ok=True)
    train.to_csv(output / "train.csv", index=False)
    scores.to_csv(output / "scores.csv", index=False)
    summary = dict(
        start=str(start), end=str(end), catalog=len(items), cold=cold, users=len(scores),
        targets=len(targets), groups=train.user_id.nunique(), rows=pool.num_row(),
        features=FEATURES, labels=train.label.value_counts().to_dict(),
        ease_ndcg10=scores["ndcg@10"].mean(), ceiling10=scores["ceiling@10"].mean(),
    )
    report = json.dumps(summary, indent=2, allow_nan=False)
    (output / "summary.json").write_text(report, encoding="utf-8")
    print(report)
