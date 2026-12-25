import json

import numpy as np
import pandas as pd

from core import config
from training.s0_data.sources.shikimori import sha256


def freeze_cases(table, users, items):
    """Фиксирует ответы B до отбора кандидатов, сохраняя пользователей с промахами."""
    history = table[table.part == "history"]
    catalog = history.loc[history.eligible, "anime_id"].unique()
    if not np.array_equal(np.sort(catalog), items):
        raise ValueError("Каталог E23 не совпадает с историей B")
    targets = table[(table.part == "target") & table.eligible & (table.r > 0)]
    answers = targets.loc[targets.user_id.isin(users), ["user_id", "anime_id", "r"]]
    if set(answers.user_id) != set(users) or answers.duplicated(["user_id", "anime_id"]).any():
        raise ValueError("Ошибка состава ответов B")
    return answers.sort_values(["user_id", "anime_id"])


def run() -> None:
    """Сохраняет неизменяемые условия сравнения E27 на основе локальных артефактов v1."""
    folder = config.PROCESSED / "ease_v1_window_b"
    summary = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(config.PROCESSED / "temporal_ranker_v1" / "scores.csv")
    table = pd.read_csv(folder / "window.csv", dtype={"r": "Int8"})
    items = np.load(folder / "anime_ids.npy")
    answers = freeze_cases(table, scores.user_id, items)
    if len(answers) != summary["targets"] or len(scores) != summary["evaluated"]:
        raise ValueError("Размеры E23 и E25 расходятся")

    # Берём исходные границы из запусков A и B до расширения выборки.
    path_a = config.PROCESSED / "ranking_v1_window_a" / "summary.json"
    training = json.loads(path_a.read_text(encoding="utf-8"))
    if training["end"] != summary["start"]:
        raise ValueError("Изменились границы окон")
    manifest = {
        "start_a": training["start"], "start_b": summary["start"], "end_b": summary["end"],
        "users": len(scores), "catalog": len(items), "targets": len(answers),
        "source_sha256": sha256(config.SOURCE / "users.csv"),
    }

    # Повторный запуск проверяет уже сохранённые условия, не заменяя их.
    output = config.PROCESSED / "e27_reference"
    output.mkdir(exist_ok=True)
    files = {
        "manifest.json": json.dumps(manifest, indent=2),
        "catalog.csv": pd.DataFrame({"anime_id": items}).to_csv(index=False),
        "targets.csv": answers.to_csv(index=False),
    }
    for name, content in files.items():
        path = output / name
        if path.exists() and path.read_bytes() != content.encode("utf-8"):
            raise ValueError(f"Зафиксированные данные изменились: {name}")
        if not path.exists():
            path.write_bytes(content.encode("utf-8"))
    print(files["manifest.json"])
