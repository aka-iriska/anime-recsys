from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

EASE = "ease_mal"  # EASE с априором MAL: матрица весов «аниме → аниме»


@dataclass(frozen=True)
class EaseParams:
    """Параметры EASE, нужные выдаче.

    :cvar negative_weight: Во сколько раз аниме ниже средней оценки отталкивает кандидатов.
    """

    negative_weight: float


class EaseRetrieval:
    """Retrieval EASE: балл кандидата - сумма весов B[аниме истории, кандидат].

    :cvar name: EASE.
    """

    name = EASE

    def __init__(self, weights: np.ndarray, params: EaseParams):
        """Готовит матрицу весов и длины её строк (для близости аниме).

        :param weights: Матрица B (n_items, n_items) с нулевой диагональю.
        :param params: Параметры EASE.
        """
        self.weights = weights.astype(np.float32)
        self.params = params
        norms = np.linalg.norm(self.weights, axis=1)
        self.row_norms = np.where(norms > 0, norms, 1.0)

    def scores(self, positives: list[int], below_mean: list[int]) -> np.ndarray:
        """Баллы EASE: понравившееся притягивает, оценённое ниже средней отталкивает (правило E12).

        :param positives: Номера позитивов истории; оценённые ниже средней среди них не притягивают.
        :param below_mean: Номера аниме с оценкой ниже средней.
        :returns: Вектор формы (n_items,).
        """
        disliked = sorted(set(below_mean))
        liked = [column for column in positives if column not in set(disliked)]
        scores = self.weights[liked].sum(axis=0, dtype=np.float64)
        if disliked and self.params.negative_weight > 0:
            pushed = self.weights[disliked].sum(axis=0, dtype=np.float64)
            scores = scores - self.params.negative_weight * pushed
        return scores

    def similarity(self, rows: list[int], columns: list[int]) -> np.ndarray:
        """Косинус строк B: аниме близки, если «предсказывают» одно и то же.

        :param rows: Номера первых аниме.
        :param columns: Номера вторых аниме.
        :returns: Матрица (len(rows), len(columns)).
        """
        left = self.weights[rows] / self.row_norms[rows, None]
        right = self.weights[columns] / self.row_norms[columns, None]
        return (left @ right.T).astype(np.float64)

    def closest_source(self, history: list[int], candidate: int) -> int:
        """Аниме истории с наибольшим весом к кандидату: именно оно больше всех подняло его балл.

        :param history: Номера аниме истории.
        :param candidate: Номер кандидата.
        :returns: Позиция в history.
        """
        contribution = self.weights[history, candidate]
        return int(np.argmax(contribution))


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
    np.save(path / "weights.npy", retrieval.weights.astype(np.float32))
    description = {"model": retrieval.name, "params": asdict(retrieval.params)}

    # общее: порядок аниме, справочник, сводка
    np.save(path / "item_ids.npy", item_ids.astype(np.int64))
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
