import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from core import config
from core.settings import PROTOCOL
from training.s1_protocol.holdout import prepare
from training.s1_protocol.matrix import build_matrix
from training.s1_protocol.timeline import temporal, windows
from training.s2_candidates import ease, mal_prior
from training.s2_candidates.config import EASE


def positive_values(labels, mode, alpha):
    """Преобразует положительные метки в одинаковые веса для обучения и запроса."""
    values = np.asarray(labels, dtype=np.float32)
    if mode == "binary":
        return np.ones_like(values)
    scaled = 1 + alpha * values
    if mode == "sqrt":
        return np.sqrt(scaled)
    if mode == "linear":
        return scaled
    raise ValueError(f"Неизвестный режим: {mode}")


def weighted_matrix(positives, items, mode):
    """Строит разреженную матрицу по координатам пар независимо от порядка строк."""
    users, rows = np.unique(positives.user_id, return_inverse=True)
    columns = np.searchsorted(items, positives.anime_id)
    values = positive_values(positives.r, mode, EASE.alpha)
    shape = (len(users), len(items))
    return csr_matrix((values, (rows, columns)), shape=shape)


def profile_scores(weights, known, labels, mode, penalty):
    """Суммирует взвешенные строки EASE и вычитает вклад явных негативов."""
    positive = labels > 0
    values = positive_values(labels[positive], mode, EASE.alpha)
    liked = weights[known[positive]]
    scores = (liked * values[:, None]).sum(axis=0)

    if penalty:
        disliked = known[labels == windows.NEGATIVE]
        scores -= penalty * weights[disliked].sum(axis=0)
    return scores


def unseen_top(scores, known, limit=100):
    """Исключает весь список и разрешает ничьи по порядку отсортированного каталога."""
    masked = scores.copy()
    masked[known] = -np.inf
    order = np.argsort(-masked, kind="stable")
    available = np.isfinite(masked[order])
    return order[available][:limit]


def evaluate(history, targets, items, popularity, weights=None, mode="binary", penalty=0.0):
    """Считает среднюю по пользователям полноту и покрытие сотни кандидатов."""
    rng = np.random.default_rng(config.SEED)
    profiles = history.groupby("user_id").indices
    catalog_size = len(items)
    recalls = []
    covered = set()
    for user, answers in targets.groupby("user_id"):
        # Убираем весь известный список, включая планы и негативы.
        profile = history.iloc[profiles[user]]
        known = np.searchsorted(items, profile.anime_id)
        if weights is not None:
            labels = profile.r.fillna(0).to_numpy(dtype=int)
            scores = profile_scores(weights, known, labels, mode, penalty)
        elif popularity is not None:
            scores = popularity.copy()
        else:
            scores = rng.random(catalog_size)

        # При равенстве баллов первым идёт меньший anime_id.
        positions = unseen_top(scores, known)
        top = items[positions]
        covered.update(top)
        hits = answers.anime_id.isin(top)
        recall = hits.mean()
        recalls.append(float(recall))

    # Учитываем в среднем и пользователей без попаданий.
    mean_recall = np.mean(recalls)
    coverage = len(covered) / catalog_size
    users_hit = np.count_nonzero(recalls)
    return {"recall@100": float(mean_recall), "coverage@100": coverage, "users_hit": int(users_hit)}


def validation_groups(table):
    """Отбирает пользователей по истории и всем доступным ответам до генерации кандидатов."""
    eligible = table[table.eligible]
    history = eligible[eligible.part == "history"]
    positives = history[history.r > 0]
    answers = eligible[(eligible.part == "target") & (eligible.r > 0)]
    counts = positives.groupby("user_id").size()
    warm = counts[counts >= PROTOCOL.min_positives_per_user].index
    targets = answers[answers.user_id.isin(warm)]
    if targets.empty:
        raise ValueError("Нет пользователей для оценки")
    return history, positives, targets, answers.user_id.nunique() - targets.user_id.nunique()


def fit_prior(items):
    """Строит априор только из старого снимка MAL на каталоге окна B."""
    catalog = set(items)
    extra = prepare.load_extra_train(catalog)
    if extra is None or PROTOCOL.extra_train_from != "mal_v1":
        raise ValueError("Для временного сравнения нужен mal_v1")
    extra["source"] = PROTOCOL.extra_train_from
    return mal_prior.fit_mal_prior(extra, items)


def run() -> dict:
    """Переобучает бинарный EASE на начало B и сохраняет исследовательские артефакты."""
    table, start, end = temporal.validation_window()
    history, positives, targets, cold = validation_groups(table)
    catalog = history.anime_id.unique()
    items = np.sort(catalog)
    matrix, users = build_matrix(positives, items)
    output = config.PROCESSED / "ease_v1_window_b"
    output.mkdir(exist_ok=True)
    table.to_csv(output / "window.csv", index=False)
    np.save(output / "anime_ids.npy", items)

    # Сравниваем с простыми моделями на тех же ответах.
    summary = {
        "start": str(start),
        "end": str(end),
        "matrix": [len(users), len(items)],
        "positives": len(positives),
        "evaluated": targets.user_id.nunique(),
        "cold": cold,
        "targets": len(targets),
    }
    totals = matrix.sum(axis=0)
    counts = np.asarray(totals)
    popularity = counts.ravel().astype(float)
    summary["random"] = evaluate(history, targets, items, None)
    summary["popularity"] = evaluate(history, targets, items, popularity)
    print(summary, flush=True)

    # Сравниваем две конфигурации при одной бинарной истории, без отталкивания.
    gram = ease.gram_matrix(matrix)
    weights = ease.fit_ease(gram, EASE.regularization)
    summary["ease"] = evaluate(history, targets, items, None, weights)
    print(summary["ease"], flush=True)
    np.save(output / "ease.npy", weights)
    del weights

    prior = fit_prior(items)
    strengths = np.where(prior.known, EASE.prior_strength, EASE.regularization)
    weights = ease.fit_ease(gram, strengths, prior=prior.weights)
    summary["ease_mal"] = evaluate(history, targets, items, None, weights)
    np.save(output / "ease_mal.npy", weights)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (output / "metrics.json").write_text(report, encoding="utf-8")
    print(report)
    return summary


def compare_weights() -> dict:
    """Сравнивает три шкалы EASE с отталкиванием и без на сохранённом окне E23."""
    folder = config.PROCESSED / "ease_v1_window_b"
    if not (folder / "window.csv").exists():
        raise FileNotFoundError("Сначала выполни uv run python -m training.main candidates")
    table = pd.read_csv(folder / "window.csv", dtype={"r": "Int8"})
    history, positives, targets, _ = validation_groups(table)
    catalog = history.anime_id.unique()
    items = np.sort(catalog)
    results = []

    for mode in ("binary", "sqrt", "linear"):
        # Компенсируем изменение общего масштаба XᵀX, сохраняя относительные веса.
        matrix = weighted_matrix(positives, items, mode)
        gram = ease.gram_matrix(matrix)
        squared = np.square(matrix.data)
        mean_square = np.mean(squared, dtype=np.float64)
        scale = float(mean_square)
        regularization = EASE.regularization * scale
        weights = ease.fit_ease(gram, regularization)

        # Отталкивание меняет только запрос, поэтому переобучение не требуется.
        for penalty in (0.0, EASE.negative_weight):
            metrics = evaluate(history, targets, items, None, weights, mode, penalty)
            row = {
                "mode": mode,
                "alpha": EASE.alpha,
                "penalty": penalty,
                "reg": regularization,
                **metrics,
            }
            print(row, flush=True)
            results.append(row)
        del weights, gram

    table = pd.DataFrame(results)
    table.to_csv(folder / "e24.csv", index=False)
    return {f"{row['mode']}_{row['penalty']}": row for row in results}
