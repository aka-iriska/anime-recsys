import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from core import config
from core.catalog import franchise
from training.s1_protocol.timeline.windows import NEGATIVE
from training.s2_candidates.config import SBERT_REVISION
from training.s2_candidates.text import embeddings
from training.s3_ranker.config import RANKING, RECENT_DAYS
from training.s3_ranker.timeline import recency, temporal_groups, temporal_ranker

FEATURES = ["positive_max", "negative_max", "recent_cosine"]
BASE = temporal_ranker.FULL + franchise.FEATURES + recency.RECENCY


def matching_positions(
    items: np.ndarray,
    texts: pd.Series,
    cached_ids: pd.Index,
    cached_texts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Находит пары позиций с одинаковыми ID и непустыми описаниями.

    :param items: ID текущего каталога.
    :param texts: Описания в порядке текущего каталога.
    :param cached_ids: Индекс тайтлов в кеше.
    :param cached_texts: Описания при построении кеша.
    :returns: Соответствующие позиции в текущем каталоге и в кеше.
    """
    # Исключаем отсутствующие ID до индексации, иначе -1 укажет на последнюю строку.
    positions = cached_ids.get_indexer(items)
    descriptions = texts.to_numpy()
    known = np.flatnonzero((positions >= 0) & (descriptions != ""))

    # Переиспользуем только неизменившиеся описания.
    previous = positions[known]
    unchanged = cached_texts[previous] == descriptions[known]
    return known[unchanged], previous[unchanged]


def aligned_vectors(items: np.ndarray) -> pd.DataFrame:
    """Подбирает векторы по ID и тексту независимо от состава каталога B.

    :param items: ID доступных тайтлов текущего среза.
    :returns: Матрица с индексом anime_id, пропуски описаний обозначены нулевыми строками.
    """
    # Сопоставляем тексты по ID, не переносим позиции тайтлов между окнами.
    path = config.PROCESSED / "e28_1" / "vectors.npz"
    texts = embeddings.descriptions(items)
    vectors = np.zeros((len(items), 384), dtype=np.float32)
    missing = texts.ne("").to_numpy(copy=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if not np.array_equal(cache["revision"], SBERT_REVISION):
                raise ValueError("Обновите кеш командой python -m training.main sbert")

            cached_ids = pd.Index(cache["items"])
            cached_texts = np.asarray(cache["texts"])
            reuse, previous = matching_positions(items, texts, cached_ids, cached_texts)

            # Переносим совпавшие векторы в порядок текущего каталога.
            if reuse.size:
                cached_vectors = np.asarray(cache["vectors"])
                vectors[reuse] = cached_vectors[previous]
                missing[reuse] = False

    # Досчитываем только отсутствующие или изменившиеся описания.
    if missing.any():
        vectors[missing] = embeddings.encode(texts[missing])
    item_count = len(items)
    missing_count = missing.sum()
    empty = texts.eq("")
    empty_count = empty.sum()
    print(f"Тайтлов: {item_count}, новых текстов: {missing_count}, без описаний: {empty_count}")
    return pd.DataFrame(vectors, index=items)


def profile_features(
    candidates: np.ndarray, watched: np.ndarray, labels: np.ndarray, days: np.ndarray
) -> np.ndarray:
    """Считает три сходства кандидатов с историей одного пользователя.

    :param candidates: Нормированные векторы кандидатов в порядке EASE.
    :param watched: Нормированные векторы записей списка на дату среза.
    :param labels: Метки истории, ноль для неизвестных.
    :param days: Дни с последнего события каждой записи, NaN при отсутствии даты.
    :returns: Три столбца в порядке FEATURES, NaN при отсутствии сигнала.
    """
    # Исключаем пустые описания, чтобы ноль не вытеснял отрицательный косинус.
    present = watched.any(axis=1)
    positive = present & (labels > 0)
    negative = present & (labels == NEGATIVE)
    result = np.full((len(candidates), len(FEATURES)), np.nan, dtype=np.float32)

    # Сравниваем только сотню EASE с позитивами и негативами данного пользователя.
    for column, mask in enumerate((positive, negative)):
        if mask.any():
            similarity = candidates @ watched[mask].T
            result[:, column] = similarity.max(axis=1)

    # Нормируем сумму недавних позитивов, сохраняя NaN при пустом профиле.
    recent = positive & (days >= 0) & (days <= RECENT_DAYS)
    total = watched[recent].sum(axis=0)
    length = np.linalg.norm(total)
    if length > 0:
        direction = total / length
        result[:, 2] = candidates @ direction

    # Для тайтла без текста все три признака неизвестны.
    result[~candidates.any(axis=1)] = np.nan
    return result


def add_features(rows: pd.DataFrame, history: pd.DataFrame, vectors: pd.DataFrame) -> pd.DataFrame:
    """Добавляет сходства, сохраняя исходные позиции кандидатов.

    :param rows: Пары пользователь-кандидат с признаками E26.
    :param history: История каталога со столбцами r и days.
    :param vectors: Векторы описаний по anime_id.
    :returns: Копия таблицы кандидатов с тремя новыми столбцами.
    """
    if not history.part.eq("history").all():
        raise ValueError("В профиль попали ответы окна")

    # Индексируем историю один раз и обрабатываем запросы по отдельности.
    profiles = history.groupby("user_id").indices
    values = np.full((len(rows), len(FEATURES)), np.nan, dtype=np.float32)
    for user, indices in rows.groupby("user_id").indices.items():
        profile = history.iloc[profiles[user]]
        candidates = vectors.loc[rows.iloc[indices].anime_id].to_numpy()
        watched = vectors.loc[profile.anime_id].to_numpy()
        labels = profile.r.fillna(0).to_numpy(dtype=int)
        days = profile.days.to_numpy(dtype=float)
        values[indices] = profile_features(candidates, watched, labels, days)

    # Присваиваем по позициям, даже если индекс таблицы не последовательный.
    result = rows.copy()
    result[FEATURES] = values
    return result


def enrich(
    rows: pd.DataFrame, history: pd.DataFrame, start: pd.Timestamp, targets: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Дополняет E26 семантикой на том же временном срезе.

    :param rows: Кандидаты EASE с базовыми признаками.
    :param history: Состояние списков до начала окна.
    :param start: Начало окна A или B.
    :param targets: Ответы для последующей оценки.
    :returns: Признаки кандидатов и отдельная таблица ответов.
    """
    # Один и тот же срез событий обслуживает признаки E26 и E28.2.
    ages = recency.load_ages(start)
    base, answers = recency.enrich(rows, history, start, targets, ages)
    catalog = history.loc[history.eligible].join(ages, on=recency.KEYS)
    items = catalog.anime_id.unique()
    vectors = aligned_vectors(items)

    # Малые матричные произведения выполняем без распараллеливания BLAS.
    with threadpool_limits(limits=1, user_api="blas"):
        features = add_features(base, catalog, vectors)
    return features, answers


def run() -> dict:
    """Сравнивает E26 с каждым новым признаком отдельно и со всеми тремя вместе."""
    # Формируем неизменные группы A и сохраняем все запросы B, включая промахи.
    rows, _ = temporal_ranker.window_features("A", enrich)
    train = temporal_groups.training_rows(rows)
    valid, targets = temporal_ranker.window_features("B", enrich)
    outside = targets[~targets.familiar]

    # Сохраняем входы для разбора конкретных рекомендаций.
    folder = config.PROCESSED / "e28_2"
    folder.mkdir(exist_ok=True)
    train.to_csv(folder / "train.csv", index=False)
    valid.to_csv(folder / "valid.csv", index=False)

    # Меняем только список признаков, сохраняя параметры YetiRank Classic.
    variants = {"e26": []}
    variants.update({name: [name] for name in FEATURES})
    variants["all"] = FEATURES
    params = rows.attrs["window"] | valid.attrs["window"]
    results = {"_params": params}
    for name, extra in variants.items():
        columns = BASE + extra
        params[f"features_{name}"] = columns
        valid["order"] = temporal_ranker.predict_order(train, valid, columns, RANKING.loss)
        scores = recency.measure(valid, targets, outside)
        scores.to_csv(folder / f"{name}.csv")
        means = scores.mean()
        summary = means.to_dict()
        results[name] = summary
        print(name, summary, flush=True)
    return results
