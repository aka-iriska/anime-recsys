import numpy as np
import pandas as pd

from core import config
from core.catalog.history import genre_features, load_anime_genres
from training.s1_protocol.timeline import temporal
from training.s2_candidates import temporal_eval
from training.s3_ranker import model
from training.s3_ranker.config import GRADED_LOSS, RANKING, TEMPORAL_ITERATIONS
from training.s3_ranker.timeline import temporal_groups

KEYS = ["user_id", "anime_id"]
USER = ["history_size", "user_mean", "drop_share"]
ITEM = ["popularity", "item_mean"]
CROSS = ["mean_gap", "genre_match", "theme_match", "studio_match"]
BASE = temporal_groups.FEATURES
FULL = BASE + USER + ITEM + CROSS


def aggregates(rows, history):
    """Считает статистики списка и тайтла на срезе, исключая нулевые оценки из средних."""
    if not history.part.eq("history").all():
        raise ValueError("В признаках обнаружены ответы окна")
    # Исключаем пропущенные оценки из средних, сохраняя события в истории.
    rated = history.score.where(history.score > 0)
    dropped = history.status.eq("dropped")
    stats = history.assign(rated=rated, dropped=dropped)
    users = stats.groupby("user_id").agg(
        history_size=("anime_id", "size"), user_mean=("rated", "mean"), drop_share=("dropped", "mean")
    )

    # Для популярности учитываем только положительную историю.
    item_groups = stats.groupby("anime_id")
    means = item_groups.rated.mean()
    items = means.to_frame("item_mean")
    positives = stats[stats.r > 0]
    counts = positives.groupby("anime_id").size()
    aligned = counts.reindex(items.index, fill_value=0)
    items["popularity"] = np.log1p(aligned)

    # Кандидат исключён из списка пользователя, его личной оценки здесь нет.
    profiles = rows.join(users, on="user_id")
    result = profiles.join(items, on="anime_id")
    result["mean_gap"] = result.item_mean - result.user_mean
    return result


def add_matches(rows, positives):
    """Сравнивает жанры, темы и студии кандидата с позитивной историей."""
    types = pd.read_csv(config.SOURCE / "genres.csv", usecols=["genre_id", "kind"])
    tags = load_anime_genres().merge(types, on="genre_id", validate="many_to_one")
    studios = pd.read_csv(config.SOURCE / "anime_studios.csv").rename(columns={"studio_id": "genre_id"})
    links = {"genre": tags[tags.kind == "genre"], "theme": tags[tags.kind == "theme"], "studio": studios}
    for kind, mapping in links.items():
        # Один алгоритм долей для каждого независимого набора атрибутов.
        pairs = mapping[["anime_id", "genre_id"]].drop_duplicates()
        match = genre_features(rows[KEYS], positives[KEYS], pairs)
        rows[kind + "_match"] = match.genre_match.to_numpy()
    return rows


def window_features(name, enrich=None):
    """Заново обучает EASE до границы окна и раскрывает ответы после расчёта признаков."""
    table, start, end = temporal.load_window(name)
    history, positives, targets, _ = temporal_eval.validation_groups(table)
    users = targets.user_id.unique()
    items, rows = temporal_groups.window_candidates(history, positives, users, name)
    row_count = len(rows)
    print(name, start, end, row_count, flush=True)

    # Профиль и статистики считаем в пределах доступного каталога.
    features = aggregates(rows, history)
    features = add_matches(features, positives)
    if enrich is not None:
        all_history = table[table.part == "history"]
        features, targets = enrich(features, all_history, start, targets)

    # Ответы присоединяем только после вычисления всех признаков.
    labeled = temporal_groups.label_candidates(features, table)
    labeled.attrs["window"] = {
        f"start_{name}": str(start), f"end_{name}": str(end),
        f"users_{name}": len(users), f"catalog_{name}": len(items), f"targets_{name}": len(targets),
    }
    return labeled, targets


def predict_order(train, valid, columns, loss):
    """Обучает на A без ранней остановки и возвращает ключ сортировки для B."""
    pool = model.make_pool(train, columns, partial=True)
    params = {
        "iterations": TEMPORAL_ITERATIONS,
        "loss_function": loss,
        "thread_count": 4,
        "eval_metric": "NDCG:top=10;type=Exp;denominator=LogPosition",
    }
    ranker = model.train_ranker(pool, params)
    return -ranker.predict(valid[columns])


def run() -> dict:
    """Сравнивает признаки и два режима YetiRank на фиксированной сотне EASE для B."""
    output = config.PROCESSED / "temporal_ranker_v1"
    output.mkdir(exist_ok=True)
    rows, _ = window_features("A")
    train = temporal_groups.training_rows(rows)
    valid, targets = window_features("B")
    train.to_csv(output / "train.csv", index=False)
    valid.to_csv(output / "valid.csv", index=False)

    # Промахи генератора остаются в знаменателе сквозной метрики.
    baseline = temporal_groups.score_groups(valid, targets).set_index("user_id")
    scores = baseline.rename(columns={"ndcg@10": "ease"})
    variants = [
        ("retrieval", BASE, RANKING.loss),
        ("aggregates", BASE + USER + ITEM, RANKING.loss),
        ("classic", FULL, RANKING.loss),
        ("ndcg", FULL, GRADED_LOSS),
    ]
    for name, columns, loss in variants:
        valid["order"] = predict_order(train, valid, columns, loss)
        result = temporal_groups.score_groups(valid, targets, "order")
        scores[name] = result.set_index("user_id")["ndcg@10"]
        average = scores[name].mean()
        print(name, average, flush=True)

    scores.to_csv(output / "scores.csv")
    averages = scores.mean()
    print(averages)
    params = rows.attrs["window"] | valid.attrs["window"]
    params.update({f"features_{name}": columns for name, columns, _ in variants})
    return {"ndcg@10": averages.to_dict(), "_params": params}
