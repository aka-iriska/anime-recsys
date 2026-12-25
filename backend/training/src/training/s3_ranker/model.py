from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from core import config, logs
from core.catalog import anime, franchise, history, pairs
from core.catalog.pairs import FEATURE_GROUPS, group_columns
from core.settings import PROTOCOL
from core.validation import require
from training.s1_protocol import metrics, stats
from training.s1_protocol.holdout import protocol, store
from training.s2_candidates.popularity import item_popularity
from training.s3_ranker import dataset as rd
from training.s3_ranker.config import RANKING

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RankingInputs:
    """Данные, из которых собираются признаки ranking.

    :cvar table: Таблица взаимодействий из config.INTERACTIONS.
    :cvar item_ids: anime_id каталога по порядку.
    :cvar candidates: Кандидаты из config.RANKING_DATA.
    :cvar users: Результат rd.split_train_users (те же части, что при сборке датасета).
    """

    table: pd.DataFrame
    item_ids: np.ndarray
    candidates: pd.DataFrame
    users: dict[int, rd.UserSplit]


@dataclass(frozen=True)
class ValEvaluation:
    """Метрики итогового списка на val по каждому пользователю.

    :cvar baseline: Порядок iALS (опорная линия).
    :cvar catboost: Порядок модели.
    """

    baseline: pd.DataFrame
    catboost: pd.DataFrame


@dataclass(frozen=True)
class RunResult:
    """Результат run: модель, её данные, метрики на val и важность признаков.

    :cvar model: Обученная модель.
    :cvar data: Результат prepare.
    :cvar columns: Колонки-признаки.
    :cvar evaluation: Метрики на val (evaluate_on_val).
    :cvar importance: Важность признаков по убыванию.
    """

    model: CatBoostRanker
    data: pd.DataFrame
    columns: list[str]
    evaluation: ValEvaluation
    importance: pd.Series


def popularity_by_fold(table: pd.DataFrame, users: dict[int, rd.UserSplit]) -> pd.DataFrame:
    """log(1 + число train-зрителей аниме) отдельно для каждой части без её пользователей.

    Для train-пользователей части f популярность считается по всем train-пользователям, кроме
    части f (их спрятанные просмотры иначе попали бы в признак). Для val (fold = -1) - по всем
    train-пользователям. Только пользователи сайта ленты (store.feed_rows).

    :param table: Таблица взаимодействий из config.INTERACTIONS.
    :param users: Результат rd.split_train_users (у кого какая часть).
    :returns: DataFrame с колонками fold, anime_id, popularity.
    """
    # все досмотренные train-пользователями сайта ленты аниме (без MAL, как в выдаче)
    is_train_completed = (table["split"] == "train") & (table["status"] == "completed")
    completed = store.feed_rows(table[is_train_completed])

    # часть каждого просмотра: часть его пользователя, -1 - пользователь не попал в части
    fold_of_user = {user_id: user.fold for user_id, user in users.items()}
    mapped = completed["user_id"].map(fold_of_user)
    folds = mapped.fillna(-1)
    user_fold = folds.astype(int)

    frames = []
    for fold in [-1, *range(RANKING.n_folds)]:
        # для val считаем по всем, для части f - без её пользователей
        if fold == -1:
            rows = completed
        else:
            rows = completed[user_fold != fold]

        # популярность - то же определение, что у baseline и штрафа в выдаче
        popularity = item_popularity(rows)
        frame = pd.DataFrame({"fold": fold, "anime_id": popularity.index, "popularity": popularity.to_numpy()})
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    logs.table(logger, "популярность по частям: log(1 + зрителей), fold = -1 - для val", result)
    return result


def build_features(candidates: pd.DataFrame, item_features: pd.DataFrame, popularity: pd.DataFrame) -> pd.DataFrame:
    """Таблица признаков: кандидаты + популярность (по своей части) + признаки аниме.

    :param candidates: Кандидаты из config.RANKING_DATA (group, fold, user_id, anime_id, retrieval_score, ...).
    :param item_features: Результат anime_features, индекс anime_id.
    :param popularity: Результат popularity_by_fold.
    :returns: Кандидаты с добавленными колонками-признаками, тот же порядок строк.
    """
    # популярность берём из своей части: для train - без своих пользователей, для val - по всем
    out = candidates.merge(popularity, on=["fold", "anime_id"], how="left")

    # аниме без train-зрителей в своей части: популярность 0
    out["popularity"] = out["popularity"].fillna(0.0)

    # признаки аниме одинаковы для всех пользователей
    out = out.merge(item_features, left_on="anime_id", right_index=True, how="left")
    return out


def load_favourites() -> pd.DataFrame:
    """Избранные аниме пользователей из снимка данных.

    :returns: DataFrame с колонками user_id, anime_id (в таблице есть и персонажи, люди, манга -
        они отброшены).
    """
    favourites = pd.read_csv(config.SOURCE / "user_favourites.csv")
    favourites = favourites[favourites["category"] == "animes"]
    favourites = favourites.rename(columns={"target_id": "anime_id"})
    return favourites[["user_id", "anime_id"]]


def make_pool(data: pd.DataFrame, columns: list[str], partial: bool = False) -> Pool:
    """Pool CatBoost: строки одного пользователя идут подряд, group_id - пользователь.

    По умолчанию требует полный набор признаков из FEATURE_GROUPS: так CatBoost нельзя
    случайно обучить или применить без признаков пары (франшиза, жанры, профиль, избранное).

    :param data: Таблица признаков с колонками group, user_id, retrieval_rank и label.
    :param columns: Колонки-признаки, обычно все: group_columns(list(FEATURE_GROUPS)).
    :param partial: True - разрешить неполный набор; только для сравнений (ablation, шаг 2).
    :returns: Pool для обучения CatBoostRanker.
    """
    # каких признаков из полного набора не хватает; без явного partial=True это ошибка
    groups = list(FEATURE_GROUPS)
    full = group_columns(groups)
    missing = [c for c in full if c not in columns]
    if missing and not partial:
        raise ValueError(f"CatBoost без признаков {missing}; для сравнения урезанных наборов передайте partial=True")

    # CatBoost требует, чтобы строки одного списка (пользователя) шли подряд
    data = data.sort_values(["group", "user_id", "retrieval_rank"])
    features = anime.categorical_as_text(data[columns])

    # идентификатор списка: группа и пользователь (train и val не смешиваются)
    group_id = data["group"] + "_" + data["user_id"].astype(str)
    cat_features = [c for c in columns if c in anime.CATEGORICAL_FEATURES]
    list_count = group_id.nunique()
    n_rows = logs.num(data.shape[0])
    n_lists = logs.num(list_count)
    logger.debug("Pool: %s строк, %s списков (пользователей), %d признаков, из них категориальных %d",
                 n_rows, n_lists, len(columns), len(cat_features))
    return Pool(features, label=data["label"], group_id=group_id, cat_features=cat_features)


def train_ranker(train_pool: Pool, params: dict | None = None, eval_pool: Pool | None = None) -> CatBoostRanker:
    """Обучает CatBoostRanker на кандидатах train-пользователей.

    :param train_pool: Pool из make_pool по строкам group == "train".
    :param params: Параметры CatBoost (iterations, learning_rate, depth, l2_leaf_reg,
        random_seed, ...); None - значения по умолчанию из констант модуля.
    :param eval_pool: Pool для ранней остановки по NDCG@10; None - без ранней остановки.
    :returns: Обученная модель.
    """
    # значения по умолчанию, поверх них - переданные параметры
    defaults = {"iterations": RANKING.iterations, "learning_rate": RANKING.learning_rate, "depth": RANKING.depth, "random_seed": PROTOCOL.seed}
    overrides = params or {}
    params = {**defaults, **overrides}

    # Разделяем функцию потерь и метрику для контроля качества.
    loss = params.pop("loss_function", RANKING.loss)
    metric = params.pop("eval_metric", "NDCG:top=10")
    model = CatBoostRanker(
        loss_function=loss,
        eval_metric=metric,
        verbose=False,
        allow_writing_files=False,  # не создавать папку catboost_info с логами
        **params,
    )
    logger.info("обучение CatBoost: %s", params)
    if eval_pool is None:
        model.fit(train_pool)
    else:
        # остановка, если NDCG@10 на проверочной части 50 итераций не растёт; берём лучшую итерацию
        model.fit(train_pool, eval_set=eval_pool, use_best_model=True, early_stopping_rounds=50)
    return model


def list_metrics(scored: pd.DataFrame, score_column: str, cases: dict, ks=(10, 20)) -> pd.DataFrame:
    """Метрики итогового списка по каждому пользователю при порядке кандидатов по score_column.

    Спрятанные ответы берутся целиком (из cases), включая не попавшие в кандидаты, поэтому
    значения сравнимы с метриками retrieval.

    :param scored: Кандидаты одной группы (обычно val) с колонкой score_column.
    :param score_column: Колонка, по убыванию которой упорядочиваем кандидатов.
    :param cases: Результат protocol.build_cases: {user_id: (seen, targets)}.
    :param ks: Значения k для метрик.
    :returns: DataFrame: индекс user_id, колонки recall@k, hit_rate@k, ndcg@k.
    """
    rows = {}
    for user_id, group in scored.groupby("user_id"):
        # лента пользователя: кандидаты по убыванию балла
        ordered = group.sort_values(score_column, ascending=False, kind="stable")
        ranked = ordered["anime_id"].to_numpy()

        # метрики по спрятанным ответам пользователя при каждом k
        hidden = cases[user_id][1]
        rows[user_id] = metrics.ranked_metrics(ranked, hidden, ks)
    return pd.DataFrame.from_dict(rows, orient="index")


def load_ranking_inputs() -> RankingInputs:
    """Данные, из которых собираются признаки: протокол, кандидаты и части train-пользователей.

    :returns: RankingInputs.
    """
    table, catalog = store.load_interactions()
    candidates = pd.read_csv(rd.OUTPUT / "candidates.csv")

    # train-пользователи в порядке строк матрицы (как в build_train_matrix)
    is_train_positive = (table["split"] == "train") & table["is_positive"]
    train_user_ids = table.loc[is_train_positive, "user_id"].unique()
    matrix_users = np.sort(train_user_ids)
    item_ids = np.sort(catalog)

    # те же части train-пользователей, что при сборке датасета
    users = rd.split_train_users(table, item_ids, matrix_users)
    return RankingInputs(table=table, item_ids=item_ids, candidates=candidates, users=users)


def assemble_features(candidates: pd.DataFrame, table: pd.DataFrame, item_ids: np.ndarray,
                      users: dict[int, rd.UserSplit], group: str = "val") -> pd.DataFrame:
    """Кандидаты со всеми признаками: популярность по своей части, признаки аниме и пары.

    :param candidates: Кандидаты (group, fold, user_id, anime_id, retrieval_score, ...).
    :param table: Таблица взаимодействий из config.INTERACTIONS.
    :param item_ids: anime_id каталога по порядку.
    :param users: Результат rd.split_train_users.
    :param group: Проверочная группа, для которой берутся input-истории: "val" или "test".
    :returns: Кандидаты с колонками всех групп FEATURE_GROUPS.
    """
    # популярность без пользователей своей части (иначе утечка)
    popularity = popularity_by_fold(table, users)

    # признаки аниме только для каталога
    raw_anime = anime.load_anime()
    item_features = anime.anime_features(raw_anime)
    item_features = item_features[item_features.index.isin(item_ids)]

    # общая таблица: каждый кандидат с признаками аниме и популярностью
    data = build_features(candidates, item_features, popularity)

    # признаки пары по тому, что модель «знает» о пользователе (input без спрятанных ответов)
    histories = rd.input_histories(table, item_ids, users, group)
    favourites = load_favourites()
    links = franchise.load_anime_links()
    genres = history.load_anime_genres()
    by_pair = pairs.pair_features(candidates, histories, favourites, item_features, links, genres)
    data = data.merge(by_pair, on=["user_id", "anime_id"], how="left")

    # признаки франшизы посчитаны для каждой пары (нет связей - 0); NaN значит, что пара не нашлась
    missing = data[franchise.FEATURES].isna().any(axis=1)
    n_missing = int(missing.sum())
    require(n_missing == 0, f"У {n_missing} кандидатов не посчитаны признаки пары")
    return data


def prepare() -> tuple[pd.DataFrame, list[str]]:
    """Кандидаты из config.RANKING_DATA со всеми признаками: iALS, популярность, аниме и признаки пары.

    :returns: (data, columns): таблица всех кандидатов (train и val) с признаками и список
        всех колонок-признаков (все группы FEATURE_GROUPS).
    """
    inputs = load_ranking_inputs()
    data = assemble_features(inputs.candidates, inputs.table, inputs.item_ids, inputs.users)
    logs.table(logger, "итоговая таблица для CatBoost: кандидат + все признаки + label", data)
    logs.counts(logger, "строки по группам", data["group"])

    # все признаки всех групп: модель по умолчанию учится только на полном наборе
    groups = list(FEATURE_GROUPS)
    columns = group_columns(groups)
    return data, columns


def val_cases(group: str = "val") -> dict:
    """Спрятанные ответы проверочных пользователей (protocol.build_cases по данным протокола).

    :param group: "val" или "test".
    :returns: {user_id: (seen, targets)}.
    """
    table, _ = store.load_interactions()
    return protocol.build_cases(table, group)


def baseline_metrics(data: pd.DataFrame, cases: dict, group: str = "val") -> pd.DataFrame:
    """Метрики опорной линии: порядок кандидатов у iALS.

    :param data: Результат prepare (или признаки test-кандидатов).
    :param cases: Результат val_cases для той же группы.
    :param group: "val" или "test".
    :returns: Метрики по каждому пользователю группы (как list_metrics).
    """
    val = data[data["group"] == group].copy()

    # чем меньше место у iALS, тем выше балл
    val["baseline_score"] = -val["retrieval_rank"]
    return list_metrics(val, "baseline_score", cases)


def score_split(model, data: pd.DataFrame, columns: list[str], group: str = "val") -> pd.DataFrame:
    """Кандидаты одной группы с баллом модели - общий шаг для оценки ranking и re-ranking.

    :param model: Обученная модель (CatBoostRanker): у неё есть predict.
    :param data: Результат prepare.
    :param columns: Колонки-признаки, на которых обучена модель.
    :param group: "train" или "val".
    :returns: Строки группы (копия) с колонкой score.
    """
    rows = data[data["group"] == group].copy()
    features = anime.categorical_as_text(rows[columns])
    rows["score"] = model.predict(features)
    return rows


def evaluate_on_val(model: CatBoostRanker, data: pd.DataFrame, columns: list[str],
                    cases: dict | None = None, group: str = "val") -> ValEvaluation:
    """Метрики итогового списка на проверочной группе: CatBoost против порядка iALS.

    :param model: Обученная модель.
    :param data: Результат prepare (или признаки test-кандидатов).
    :param columns: Колонки-признаки.
    :param cases: Результат val_cases той же группы; None - прочитать данные протокола (это
        несколько секунд, поэтому при многих вызовах подряд лучше передать готовые).
    :param group: "val" (по умолчанию) или "test" - только для финальной проверки.
    :returns: ValEvaluation - метрики по каждому пользователю группы для iALS и модели.
    """
    # спрятанные ответы пользователей группы
    if cases is None:
        cases = val_cases(group)

    # кандидаты группы и баллы модели для них
    val = score_split(model, data, columns, group)

    # как CatBoost переставил кандидатов первого val-пользователя (только для отладки)
    if logger.isEnabledFor(logging.DEBUG):
        first_id = val["user_id"].iloc[0]
        first_user = val[val["user_id"] == first_id]
        first_user = first_user.sort_values("score", ascending=False)
        shown = first_user[["user_id", "anime_id", "retrieval_rank", "score", "label"]]
        logs.table(logger, "val: кандидаты одного пользователя по баллу CatBoost", shown, rows=10)

    baseline = baseline_metrics(data, cases, group)
    catboost = list_metrics(val, "score", cases)
    return ValEvaluation(baseline=baseline, catboost=catboost)


def run(params: dict | None = None) -> RunResult:
    """Собирает признаки, обучает модель на всех train-пользователях и считает метрики на val.

    :param params: Параметры CatBoost (например, study.best_params); None - по умолчанию.
    :returns: RunResult.
    """
    # признаки всех кандидатов
    data, columns = prepare()

    # обучение на всех train-кандидатах
    train = data[data["group"] == "train"]
    train_pool = make_pool(train, columns)
    model = train_ranker(train_pool, params)

    # оценка на val против порядка iALS
    evaluation = evaluate_on_val(model, data, columns)

    # важность признаков: для ранжирующей модели считается по изменению функции потерь на train
    values = model.get_feature_importance(data=train_pool)
    importance = pd.Series(values, index=columns)
    importance = importance.sort_values(ascending=False)
    return RunResult(model=model, data=data, columns=columns, evaluation=evaluation, importance=importance)


def report(evaluation: ValEvaluation) -> pd.DataFrame:
    """Средние, 95% интервалы и парная разница CatBoost с опорной линией.

    :param evaluation: Результат evaluate_on_val.
    :returns: DataFrame: строки - метрики, колонки - средние, интервалы и разница.
    """
    rows = {}
    for metric in ("ndcg@10", "hit_rate@10", "recall@10"):
        baseline = evaluation.baseline[metric]
        catboost = evaluation.catboost[metric]

        # среднее и интервал опорной линии
        base = stats.summarize(baseline)

        # среднее и интервал CatBoost и его парная разница с опорной линией
        model = stats.compare(catboost, baseline)
        rows[metric] = {"baseline": base.mean, "baseline_low": base.low, "baseline_high": base.high,
                        "catboost": model.value.mean, "catboost_low": model.value.low, "catboost_high": model.value.high,
                        "diff": model.diff.mean, "diff_low": model.diff.low, "diff_high": model.diff.high}
    return pd.DataFrame(rows).T


def train_and_report() -> None:
    """Обучает CatBoost с параметрами по умолчанию и печатает метрики на val и важность признаков."""
    result = run()
    table = report(result.evaluation)
    rounded = table.round(4)
    print(rounded.to_string())
    print()
    print("важность признаков:")
    importance = result.importance.round(2)
    print(importance.to_string())
