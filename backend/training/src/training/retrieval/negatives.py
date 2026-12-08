from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix

from core import logs
from core.feedback import DROPPED, below_mean_mask
from core.settings import FEEDBACK, PROTOCOL, RETRIEVAL
from training.evaluation import metrics, protocol, stats
from training.interactions import store
from training.retrieval import als

GROUP = "val"  # test не трогаем: E12 подбирает параметры
HIDDEN_FRACTION = 0.2  # доля негативов val-пользователя, которую прячем для проверки
CONFIDENCES = (2.0, 5.0, 10.0, 25.0)  # уверенность негатива; у позитива она RETRIEVAL.alpha = 5
MARGINS = (0.0, 1.0)  # насколько ниже средней оценки пользователя должна быть оценка

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Variant:
    """Как iALS обращается с негативами.

    :cvar name: Название в таблице результатов.
    :cvar margin: Отступ от средней оценки (below_mean_mask); None - негативов нет (как сейчас).
    :cvar confidence: Уверенность негатива c; 0 - негатив просто убран из позитивов.
    :cvar target: Цель негатива при fold-in: 0 (как в iALS) или -1 (отталкивание).
    :cvar with_dropped: Брошенное тоже негатив.
    """

    name: str
    margin: float | None = None
    confidence: float = 0.0
    target: float = 0.0
    with_dropped: bool = False

    @property
    def training_key(self) -> tuple:
        """Параметры, от которых зависит обучение (цель fold-in на него не влияет).

        :returns: Кортеж (margin, confidence, with_dropped).
        """
        return self.margin, self.confidence, self.with_dropped


def build_variants() -> list[Variant]:
    """Сетка вариантов E12: нынешний iALS, убранные негативы, негативы с уверенностью, отталкивание.

    :returns: Список Variant; первый - опорный (как сейчас в выдаче).
    """
    variants = [Variant("как сейчас")]
    for margin in MARGINS:
        variants.append(Variant(f"m={margin:g}: убраны из позитивов", margin=margin))
        for confidence in CONFIDENCES:
            variants.append(Variant(f"m={margin:g}: c={confidence:g}", margin=margin, confidence=confidence))
    for confidence in CONFIDENCES:
        variants.append(Variant(f"m=0: c={confidence:g}, цель -1", margin=0.0, confidence=confidence, target=-1.0))
    for confidence in (5.0, 10.0):
        variants.append(Variant(f"m=0 + брошено: c={confidence:g}", margin=0.0, confidence=confidence, with_dropped=True))
    return variants


def negative_mask(rows: pd.DataFrame, variant: Variant) -> pd.Series:
    """Какие строки - негативы для этого варианта.

    :param rows: Строки, известные модели (user_id, status, score).
    :param variant: Вариант.
    :returns: Булева маска; у опорного варианта все False.
    """
    if variant.margin is None:
        return pd.Series(False, index=rows.index)
    negative = below_mean_mask(rows["user_id"], rows["score"], variant.margin)
    if variant.with_dropped:
        negative = negative | rows["status"].eq(DROPPED)
    return negative


def split_signals(rows: pd.DataFrame, variant: Variant) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Делит известные строки на позитивы и негативы варианта; негатив важнее позитива.

    :param rows: Строки, известные модели (user_id, anime_id, status, score, is_positive).
    :param variant: Вариант.
    :returns: (позитивы, негативы); у варианта с confidence = 0 негативы пустые.
    """
    negative = negative_mask(rows, variant)
    positives = rows[rows["is_positive"] & ~negative]
    negatives = rows[negative]
    if variant.confidence == 0:
        negatives = negatives.iloc[:0]
    return positives, negatives


def signed_matrix(positives: pd.DataFrame, negatives: pd.DataFrame, item_ids: np.ndarray,
                  confidence: float) -> csr_matrix:
    """Матрица для implicit: позитив = 1, негатив = -confidence / alpha.

    implicit умножает клетку на alpha: позитив получает уверенность alpha, негатив - confidence
    с целью 0. Пустая клетка - уверенность 1 и цель 0.

    :param positives: Строки-позитивы train-пользователей.
    :param negatives: Строки-негативы train-пользователей.
    :param item_ids: Отсортированные anime_id каталога.
    :param confidence: Уверенность негатива.
    :returns: Разреженная матрица (n_users, n_items) типа float32.
    """
    # значения клеток: 1 у позитивов, отрицательные у негативов
    negative_value = -confidence / RETRIEVAL.alpha
    values = np.r_[np.ones(len(positives)), np.full(len(negatives), negative_value)]
    user_column = np.r_[positives["user_id"].to_numpy(), negatives["user_id"].to_numpy()]
    anime_column = np.r_[positives["anime_id"].to_numpy(), negatives["anime_id"].to_numpy()]

    # номера строк и столбцов
    user_ids = np.unique(user_column)
    rows = np.searchsorted(user_ids, user_column)
    columns = np.searchsorted(item_ids, anime_column)
    shape = (len(user_ids), len(item_ids))
    matrix = csr_matrix((values.astype(np.float32), (rows, columns)), shape=shape)
    logs.matrix(logger, "матрица iALS с негативами", matrix)
    return matrix


def fit_variant(train: pd.DataFrame, item_ids: np.ndarray, variant: Variant) -> AlternatingLeastSquares:
    """iALS на train-пользователях с позитивами и негативами варианта.

    :param train: Строки train-пользователей.
    :param item_ids: Отсортированные anime_id каталога.
    :param variant: Вариант.
    :returns: Обученная модель.
    """
    positives, negatives = split_signals(train, variant)
    matrix = signed_matrix(positives, negatives, item_ids, variant.confidence)
    return als.fit_als(matrix, RETRIEVAL.factors)


def fold_in(item_factors: np.ndarray, gram: np.ndarray, positives: np.ndarray, negatives: np.ndarray,
            variant: Variant) -> np.ndarray:
    """Вектор пользователя: один шаг iALS по его позитивам и негативам при фиксированных векторах аниме.

    Решаем (YᵀY + (alpha - 1)·Σ_pos y yᵀ + (c - 1)·Σ_neg y yᵀ + λI)·x = alpha·Σ_pos y + цель·c·Σ_neg y.
    При цели 0 это ровно шаг implicit; при цели -1 негативы ещё и тянут вектор от себя.

    :param item_factors: Векторы аниме (n_items, factors).
    :param gram: YᵀY, форма (factors, factors).
    :param positives: Номера столбцов позитивов.
    :param negatives: Номера столбцов негативов.
    :param variant: Вариант (уверенность и цель негатива).
    :returns: Вектор формы (factors,).
    """
    k = item_factors.shape[1]
    liked = item_factors[positives]
    disliked = item_factors[negatives]
    alpha = RETRIEVAL.alpha
    c = variant.confidence

    # левая часть: общий фон, вклад позитивов и негативов, регуляризация
    a = gram + (alpha - 1) * liked.T @ liked + RETRIEVAL.regularization * np.eye(k)
    if len(negatives) > 0:
        a = a + (c - 1) * disliked.T @ disliked

    # правая часть: позитивы тянут к себе, негативы с целью -1 - от себя
    b = alpha * liked.sum(axis=0)
    if len(negatives) > 0:
        b = b + variant.target * c * disliked.sum(axis=0)
    return np.linalg.solve(a, b)


def hide_negatives(inputs: pd.DataFrame) -> pd.Series:
    """Какие input-строки val-пользователей спрятать как проверочные негативы.

    Проверочный негатив - оценка ниже средней оценки пользователя (отступ 0) по всему его input;
    прячется HIDDEN_FRACTION таких строк (не меньше одной). Один и тот же набор для всех вариантов.

    :param inputs: input-строки val-пользователей.
    :returns: Булева маска спрятанных строк.
    """
    rng = np.random.default_rng(PROTOCOL.seed)
    negative = below_mean_mask(inputs["user_id"], inputs["score"])
    candidates = inputs[negative].sort_values(["user_id", "anime_id"])

    # для каждого пользователя - случайные HIDDEN_FRACTION его негативов
    hidden = pd.Series(False, index=inputs.index)
    for _, rows in candidates.groupby("user_id"):
        n_hidden = max(1, round(HIDDEN_FRACTION * len(rows)))
        chosen = rng.choice(rows.index.to_numpy(), size=n_hidden, replace=False)
        hidden.loc[chosen] = True
    return hidden


@dataclass(frozen=True)
class EvalData:
    """Что нужно для оценки E12 на val-пользователях.

    :cvar cases: {user_id: (seen, targets)}: seen без спрятанных негативов - они снова кандидаты.
    :cvar liked_targets: {user_id: target с оценкой не ниже средней пользователя или без оценки}.
    :cvar hidden: {user_id: спрятанные негативы}.
    :cvar visible: input-строки без спрятанных: из них строятся позитивы и негативы истории.
    """

    cases: dict[int, tuple[set[int], set[int]]]
    liked_targets: dict[int, set[int]]
    hidden: dict[int, set[int]]
    visible: pd.DataFrame


def liked_targets(table: pd.DataFrame, visible: pd.DataFrame) -> dict[int, set[int]]:
    """target, которые пользователю понравились и по его шкале: оценка не ниже средней или без оценки.

    :param table: Таблица взаимодействий.
    :param visible: input-строки без спрятанных негативов (по ним считается средняя).
    :returns: {user_id: anime_id}.
    """
    targets = table[table["split"] == f"{GROUP}_target"]

    # средняя явная оценка по известной части (у кого меньше 5 оценок - шкала неизвестна)
    explicit = visible["score"].where(visible["score"] > 0)
    means = explicit.groupby(visible["user_id"]).mean()
    counts = explicit.groupby(visible["user_id"]).count()
    means = means[counts >= FEEDBACK.min_explicit_for_mean]

    # без оценки или не ниже средней - понравилось
    user_mean = targets["user_id"].map(means)
    is_below = (targets["score"] > 0) & (targets["score"] < user_mean)
    kept = targets[~is_below]
    result = {}
    for user_id, rows in kept.groupby("user_id"):
        result[int(user_id)] = set(rows["anime_id"])
    return result


def build_eval_data(table: pd.DataFrame) -> EvalData:
    """Случаи val с ответами-позитивами и спрятанными негативами.

    :param table: Таблица взаимодействий.
    :returns: EvalData.
    """
    cases = protocol.build_cases(table, GROUP)
    inputs = table[table["split"] == f"{GROUP}_input"]
    hidden_mask = hide_negatives(inputs)
    hidden_rows = inputs[hidden_mask]
    visible = inputs[~hidden_mask]

    # спрятанные негативы - снова кандидаты: убираем их из seen
    hidden = {}
    for user_id, rows in hidden_rows.groupby("user_id"):
        hidden[int(user_id)] = set(rows["anime_id"])
    open_cases = {}
    for user_id, (seen, targets) in cases.items():
        user_hidden = hidden.get(user_id, set())
        open_cases[user_id] = (seen - user_hidden, targets)

    n_hidden = logs.num(len(hidden_rows))
    logger.info("спрятано негативов: %s у %d из %d val-пользователей", n_hidden, len(hidden), len(cases))
    liked = liked_targets(table, visible)
    return EvalData(cases=open_cases, liked_targets=liked, hidden=hidden, visible=visible)


def user_metrics(ranked: np.ndarray, targets: set[int], liked: set[int], hidden: set[int]) -> dict[str, float]:
    """Метрики одного списка: находит ли понравившееся и не поднимает ли спрятанные негативы.

    :param ranked: anime_id по убыванию балла.
    :param targets: Все спрятанные позитивы (протокол).
    :param liked: Спрятанные позитивы с оценкой не ниже средней пользователя.
    :param hidden: Спрятанные негативы.
    :returns: ndcg@10, recall@100, ndcg@10 по понравившимся, доля негативов в top-10 и top-100
        (NaN, если у пользователя таких нет).
    """
    result = {
        "ndcg@10": metrics.ndcg_at_k(ranked, targets, 10),
        "recall@100": metrics.recall_at_k(ranked, targets, 100),
        "ndcg@10 понравилось": metrics.ndcg_at_k(ranked, liked, 10) if liked else np.nan,
        "негативы в top-10": metrics.recall_at_k(ranked, hidden, 10) if hidden else np.nan,
        "негативы в top-100": metrics.recall_at_k(ranked, hidden, 100) if hidden else np.nan,
    }
    return result


def evaluate_variant(model: AlternatingLeastSquares, item_ids: np.ndarray, catalog: np.ndarray,
                     data: EvalData, variant: Variant) -> pd.DataFrame:
    """Метрики каждого val-пользователя для одного варианта.

    :param model: Результат fit_variant.
    :param item_ids: Отсортированные anime_id каталога (порядок векторов).
    :param catalog: anime_id каталога.
    :param data: Результат build_eval_data.
    :param variant: Вариант.
    :returns: DataFrame: индекс user_id, колонки user_metrics.
    """
    item_factors = np.asarray(model.item_factors, dtype=np.float64)
    gram = item_factors.T @ item_factors
    positives, negatives = split_signals(data.visible, variant)
    positive_by_user = positives.groupby("user_id")["anime_id"].apply(np.array)
    negative_by_user = negatives.groupby("user_id")["anime_id"].apply(np.array)
    empty = np.array([], dtype=int)

    def score_user(user_id: int) -> np.ndarray:
        # позитивы и негативы пользователя как номера столбцов
        liked = np.searchsorted(item_ids, positive_by_user.get(user_id, empty))
        disliked = np.searchsorted(item_ids, negative_by_user.get(user_id, empty))
        vector = fold_in(item_factors, gram, liked, disliked, variant)
        return item_factors @ vector

    # списки всех пользователей и метрики каждого
    ranker = protocol.make_score_ranker(score_user, item_ids)
    rankings = protocol.rank_users(ranker, data.cases, catalog)
    rows = {}
    for user_id, ranked in rankings.items():
        targets = data.cases[user_id][1]
        liked = data.liked_targets.get(user_id, set())
        hidden = data.hidden.get(user_id, set())
        rows[user_id] = user_metrics(ranked, targets, liked, hidden)
    return pd.DataFrame.from_dict(rows, orient="index")


def compare_to_reference(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Таблица вариантов: среднее каждой метрики и парная разница с опорным вариантом.

    :param results: {название варианта: результат evaluate_variant}; первый - опорный.
    :returns: DataFrame: строки - варианты, колонки - метрика и «Δ метрика [low; high]».
    """
    names = list(results)
    reference = results[names[0]]
    rows = []
    for name in names:
        row = {"вариант": name}
        for column in reference.columns:
            # пары пользователей, у которых метрика определена в обоих вариантах
            values = results[name][column].dropna()
            base = reference[column].reindex(values.index).dropna()
            values = values.reindex(base.index)
            comparison = stats.compare(values, base)
            row[column] = round(comparison.value.mean, 4)
            row[f"Δ {column}"] = f"{comparison.diff.mean:+.4f} [{comparison.diff.low:+.4f}; {comparison.diff.high:+.4f}]"
        rows.append(row)
    return pd.DataFrame(rows).set_index("вариант")


def run() -> pd.DataFrame:
    """E12 целиком: варианты обращения с негативами на одних и тех же val-пользователях.

    :returns: Результат compare_to_reference.
    """
    table, catalog = store.load_interactions()
    item_ids = np.sort(catalog)
    train = table[table["split"] == "train"]
    data = build_eval_data(table)

    # одна модель на каждый набор параметров обучения (цель fold-in на обучение не влияет)
    models = {}
    results = {}
    for variant in build_variants():
        key = variant.training_key
        if key not in models:
            models[key] = fit_variant(train, item_ids, variant)
        results[variant.name] = evaluate_variant(models[key], item_ids, catalog, data, variant)
        logger.info("готово: %s", variant.name)
    return compare_to_reference(results)


def main() -> None:
    """Печатает таблицу E12: средние метрики вариантов и разницы с нынешним iALS (95% bootstrap)."""
    table = run()
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        means = table[[column for column in table.columns if not column.startswith("Δ")]]
        print(means.to_string())
        print()
        diffs = table[[column for column in table.columns if column.startswith("Δ")]]
        print(diffs.to_string())


if __name__ == "__main__":
    # подробные логи по шагам; уровень - переменная окружения RECSYS_LOG_LEVEL (по умолчанию INFO, таблицы - DEBUG)
    logs.enable()
    main()
