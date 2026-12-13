from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

ALS = "ials"  # iALS: векторы аниме, вектор пользователя - fold-in
EASE = "ease_mal"  # EASE с априором MAL: матрица весов «аниме → аниме»
MODELS = (ALS, EASE)


class Retrieval(Protocol):
    """Стадия 1 выдачи: баллы всех аниме каталога по истории и близость аниме между собой.

    Номера аниме - номера столбцов каталога (порядок item_ids артефактов).
    """

    name: str

    def scores(self, positives: list[int], below_mean: list[int]) -> np.ndarray:
        """Баллы всех аниме каталога для пользователя.

        Как использовать оценки ниже средней, решает модель - так же, как при её обучении.

        :param positives: Номера позитивов истории (досмотрено без низкой оценки).
        :param below_mean: Номера аниме с оценкой ниже средней пользователя.
        :returns: Вектор формы (n_items,).
        """

    def similarity(self, rows: list[int], columns: list[int]) -> np.ndarray:
        """Косинусная близость аниме rows к аниме columns, от -1 до 1.

        :param rows: Номера первых аниме.
        :param columns: Номера вторых аниме.
        :returns: Матрица формы (len(rows), len(columns)).
        """

    def closest_source(self, history: list[int], candidate: int) -> int:
        """Какое аниме истории больше всего «привело» кандидата: для причины «похоже на».

        :param history: Номера аниме истории (не пусто).
        :param candidate: Номер кандидата.
        :returns: Позиция в history.
        """


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    """Строки матрицы, приведённые к длине 1 (нулевые строки остаются нулевыми).

    :param matrix: Матрица (n, k).
    :returns: Матрица той же формы.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms > 0, norms, 1.0)
    return matrix / safe


@dataclass(frozen=True)
class AlsParams:
    """Параметры iALS, нужные для вектора нового пользователя.

    :cvar alpha: Уверенность просмотра (в implicit: alpha · значение клетки).
    :cvar regularization: Штраф за размер вектора.
    :cvar factors: Длина векторов.
    """

    alpha: float
    regularization: float
    factors: int


class AlsRetrieval:
    """Retrieval iALS: балл - скалярное произведение вектора аниме и вектора пользователя.

    :cvar name: ALS.
    """

    name = ALS

    def __init__(self, item_factors: np.ndarray, params: AlsParams):
        """Готовит векторы аниме и общую часть системы уравнений YᵀY.

        :param item_factors: Векторы аниме iALS, форма (n_items, factors).
        :param params: Параметры iALS.
        """
        self.item_factors = item_factors.astype(np.float64)
        self.params = params
        self.yty = self.item_factors.T @ self.item_factors
        self.unit_factors = unit_rows(self.item_factors)

    def user_vector(self, liked: list[int]) -> np.ndarray:
        """Вектор пользователя: один шаг iALS при фиксированных векторах аниме.

        Решаем (YᵀY + (c − 1)·Y_hᵀY_h + λI)·x = c·Σ y_h, где c = alpha (уверенность
        просмотра, как в implicit), h - аниме истории.

        :param liked: Номера понравившихся аниме.
        :returns: Вектор формы (factors,); нулевой, если история пуста.
        """
        k = self.item_factors.shape[1]
        if not liked:
            return np.zeros(k)
        watched = self.item_factors[liked]
        c = self.params.alpha
        identity = np.eye(k)
        a = self.yty + (c - 1) * watched.T @ watched + self.params.regularization * identity
        b = c * watched.sum(axis=0)
        return np.linalg.solve(a, b)

    def scores(self, positives: list[int], below_mean: list[int]) -> np.ndarray:
        """Баллы iALS по всем позитивам: iALS учился на позитивах без деления по шкале пользователя.

        :param positives: Номера позитивов истории.
        :param below_mean: Не используется.
        :returns: Вектор формы (n_items,).
        """
        del below_mean
        vector = self.user_vector(positives)
        return self.item_factors @ vector

    def similarity(self, rows: list[int], columns: list[int]) -> np.ndarray:
        """Косинус векторов iALS.

        :param rows: Номера первых аниме.
        :param columns: Номера вторых аниме.
        :returns: Матрица (len(rows), len(columns)).
        """
        return self.unit_factors[rows] @ self.unit_factors[columns].T

    def closest_source(self, history: list[int], candidate: int) -> int:
        """Самое близкое к кандидату аниме истории по косинусу векторов.

        :param history: Номера аниме истории.
        :param candidate: Номер кандидата.
        :returns: Позиция в history.
        """
        closeness = self.unit_factors[history] @ self.unit_factors[candidate]
        return int(np.argmax(closeness))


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


def save_retrieval(path: Path, retrieval: Retrieval, item_ids: np.ndarray, anime: pd.DataFrame, manifest: dict) -> None:
    """Сохраняет retrieval и справочник аниме для выдачи.

    Файлы: retrieval.json (какая модель и её параметры), item_ids.npy, anime.csv, manifest.json и
    массив модели: item_factors.npy (iALS) или weights.npy (EASE, float32).

    :param path: Папка артефактов (создаётся, существующие файлы перезаписываются).
    :param retrieval: AlsRetrieval или EaseRetrieval.
    :param item_ids: anime_id в порядке строк массива модели.
    :param anime: Справочник аниме каталога (anime_id, name, russian, kind, aired_on, episodes, genres,
        poster_url, poster_main_url).
    :param manifest: Сводка обучения (дата, число пользователей и т. п.).
    """
    path.mkdir(parents=True, exist_ok=True)

    # массив модели и её параметры
    if isinstance(retrieval, EaseRetrieval):
        np.save(path / "weights.npy", retrieval.weights.astype(np.float32))
    else:
        np.save(path / "item_factors.npy", retrieval.item_factors.astype(np.float32))
    description = {"model": retrieval.name, "params": asdict(retrieval.params)}

    # общее: порядок аниме, справочник, сводка
    np.save(path / "item_ids.npy", item_ids.astype(np.int64))
    anime.to_csv(path / "anime.csv", index=False)
    with (path / "retrieval.json").open("w", encoding="utf-8") as handle:
        json.dump(description, handle, ensure_ascii=False, indent=2)
    with (path / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


def load_retrieval(path: Path) -> tuple[Retrieval, np.ndarray, pd.DataFrame]:
    """Читает retrieval и справочник аниме.

    :param path: Папка артефактов.
    :returns: (retrieval, item_ids, справочник аниме).
    """
    with (path / "retrieval.json").open(encoding="utf-8") as handle:
        description = json.load(handle)
    model = description["model"]
    if model not in MODELS:
        raise ValueError(f"Unknown retrieval model in {path}: {model}")

    # модель по описанию
    if model == EASE:
        weights = np.load(path / "weights.npy")
        params = EaseParams(**description["params"])
        retrieval = EaseRetrieval(weights, params)
    else:
        item_factors = np.load(path / "item_factors.npy")
        params = AlsParams(**description["params"])
        retrieval = AlsRetrieval(item_factors, params)

    item_ids = np.load(path / "item_ids.npy")
    anime = pd.read_csv(path / "anime.csv")
    return retrieval, item_ids, anime
