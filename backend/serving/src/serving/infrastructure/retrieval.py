from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from serving.domain.candidates import EASE, EaseParams, EaseRetrieval


def save_retrieval(path: Path, retrieval: EaseRetrieval, item_ids: np.ndarray, anime: pd.DataFrame, manifest: dict) -> None:
    """Сохраняет retrieval и справочник аниме для выдачи.

    Файлы: retrieval.json (какая модель и её параметры), item_ids.npy, anime.csv, manifest.json и
    массив модели: weights.npy (EASE, float32).

    :param path: Папка артефактов (создаётся, существующие файлы перезаписываются).
    :param retrieval: EaseRetrieval.
    :param item_ids: anime_id в порядке строк массива модели.
    :param anime: Справочник аниме каталога (anime_id, name, russian, kind, aired_on, episodes, genres,
        poster_url, poster_main_url).
    :param manifest: Сводка обучения (дата, число пользователей и т. п.).
    """
    path.mkdir(parents=True, exist_ok=True)

    # массив модели и её параметры
    weights = retrieval.weights.astype(np.float32, copy=False)
    np.save(path / "weights.npy", weights)
    description = {"model": retrieval.name, "params": asdict(retrieval.params)}

    # общее: порядок аниме, справочник, сводка
    ids = item_ids.astype(np.int64, copy=False)
    np.save(path / "item_ids.npy", ids)
    anime.to_csv(path / "anime.csv", index=False)
    with (path / "retrieval.json").open("w", encoding="utf-8") as handle:
        json.dump(description, handle, ensure_ascii=False, indent=2)
    with (path / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


def load_retrieval(path: Path) -> tuple[EaseRetrieval, np.ndarray, pd.DataFrame]:
    """Читает retrieval и справочник аниме.

    :param path: Папка артефактов.
    :returns: (retrieval, item_ids, справочник аниме).
    """
    with (path / "retrieval.json").open(encoding="utf-8") as handle:
        description = json.load(handle)
    model = description["model"]
    if model != EASE:
        raise ValueError(f"Unknown retrieval model in {path}: {model}")

    # модель по описанию
    weights = np.load(path / "weights.npy")
    params = EaseParams(**description["params"])
    retrieval = EaseRetrieval(weights, params)

    item_ids = np.load(path / "item_ids.npy")
    anime = pd.read_csv(path / "anime.csv")
    return retrieval, item_ids, anime
