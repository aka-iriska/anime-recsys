import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import config
from training.s0_data.sources.shikimori import sha256


def freeze_cases(table, users, items):
    """Фиксирует ответы B до отбора кандидатов, сохраняя пользователей с промахами."""
    history = table[table.part == "history"]
    catalog = history.loc[history.eligible, "anime_id"].unique()
    catalog = np.sort(catalog)
    if not np.array_equal(catalog, items):
        raise ValueError("Каталог E23 не совпадает с историей B")
    targets = table[(table.part == "target") & table.eligible & (table.r > 0)]
    answers = targets.loc[targets.user_id.isin(users), ["user_id", "anime_id", "r"]]
    if set(answers.user_id) != set(users) or answers.duplicated(["user_id", "anime_id"]).any():
        raise ValueError("Ошибка состава ответов B")
    return answers.sort_values(["user_id", "anime_id"])


def save_reference(output: Path, files: dict[str, str]) -> None:
    """Сохраняет условия сравнения, проверяя совпадение уже записанных файлов.

    :param output: Каталог эталонного среза.
    :param files: Содержимое файлов по именам.
    """
    output.mkdir(exist_ok=True)
    for name, content in files.items():
        path = output / name
        data = content.encode("utf-8")

        # Повторный запуск не должен менять зафиксированные данные.
        if not path.exists():
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError(f"Зафиксированные данные изменились: {name}")


def run() -> None:
    """Сохраняет неизменяемые условия сравнения E27 на основе локальных артефактов v1."""
    folder = config.PROCESSED / "ease_v1_window_b"
    metrics_path = folder / "metrics.json"
    with metrics_path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    scores = pd.read_csv(config.PROCESSED / "temporal_ranker_v1" / "scores.csv")
    table = pd.read_csv(folder / "window.csv", dtype={"r": "Int8"})
    items = np.load(folder / "anime_ids.npy")
    answers = freeze_cases(table, scores.user_id, items)
    if len(answers) != summary["targets"] or len(scores) != summary["evaluated"]:
        raise ValueError("Размеры E23 и E25 расходятся")

    # Берём исходные границы из запусков A и B до расширения выборки.
    path_a = config.PROCESSED / "ranking_v1_window_a" / "summary.json"
    with path_a.open(encoding="utf-8") as handle:
        training = json.load(handle)
    if training["end"] != summary["start"]:
        raise ValueError("Изменились границы окон")
    manifest = {
        "start_a": training["start"], "start_b": summary["start"], "end_b": summary["end"],
        "users": len(scores), "catalog": len(items), "targets": len(answers),
        "source_sha256": sha256(config.SOURCE / "users.csv"),
    }

    # Повторный запуск проверяет уже сохранённые условия, не заменяя их.
    output = config.PROCESSED / "e27_reference"
    catalog = pd.DataFrame({"anime_id": items})
    files = {
        "manifest.json": json.dumps(manifest, indent=2),
        "catalog.csv": catalog.to_csv(index=False),
        "targets.csv": answers.to_csv(index=False),
    }
    save_reference(output, files)
    print(files["manifest.json"])
