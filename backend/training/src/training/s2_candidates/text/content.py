import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from core import config
from training.s2_candidates import temporal_eval
from training.s2_candidates.config import CONTENT_SLOTS
from training.s2_candidates.text import embeddings


def load_tags() -> pd.DataFrame:
    """Собирает жанры, темы и студии с независимыми идентификаторами признаков.

    :returns: Таблица пар anime_id и tag.
    """
    # Отделяем жанры и темы от демографии.
    kinds = pd.read_csv(config.SOURCE / "genres.csv", usecols=["genre_id", "kind"])
    links = pd.read_csv(config.SOURCE / "anime_genres.csv")
    genres = links.merge(kinds, on="genre_id", validate="many_to_one")
    selected = genres.kind.isin(["genre", "theme"])
    genres = genres[selected].copy()
    genres["tag"] = genres.kind + ":" + genres.genre_id.astype(str)

    # Префикс отличает студию от жанра с тем же номером.
    studios = pd.read_csv(config.SOURCE / "anime_studios.csv")
    studios["tag"] = "studio:" + studios.studio_id.astype(str)
    columns = ["anime_id", "tag"]
    return pd.concat([genres[columns], studios[columns]], ignore_index=True)


def binary_tags(items: np.ndarray, tags: pd.DataFrame) -> csr_matrix:
    """Кодирует наличие признака единицей независимо от числа повторов.

    :param items: Отсортированные ID тайтлов каталога.
    :param tags: Связи anime_id и tag.
    :returns: Разреженная матрица тайтлов и признаков в порядке items.
    """
    # Учитываем только связи внутри текущего каталога.
    eligible = tags.anime_id.isin(items)
    pairs = tags.loc[eligible, ["anime_id", "tag"]].drop_duplicates()

    # Переводим ID тайтлов и названия тегов в координаты матрицы.
    rows = pd.Index(items).get_indexer(pairs.anime_id)
    columns, vocabulary = pd.factorize(pairs.tag, sort=True)
    shape = (len(items), len(vocabulary))
    values = np.ones(len(rows))
    return csr_matrix((values, (rows, columns)), shape=shape)


def tfidf_vectors(binary: csr_matrix) -> csr_matrix:
    """Взвешивает признаки по редкости и нормирует каждый ненулевой вектор.

    :param binary: Бинарная матрица тайтлов и тегов.
    :returns: Матрица TF-IDF той же формы с единичной длиной непустых строк.
    """
    # Частота тега считается только по каталогу окна.
    frequency = binary.getnnz(axis=0)
    ratio = (1 + binary.shape[0]) / (1 + frequency)
    idf = 1 + np.log(ratio)
    weighted = binary.multiply(idf)

    # Для тайтла без признаков оставляем нулевую строку.
    squared = weighted.power(2).sum(axis=1)
    squared_norms = np.asarray(squared)
    flat = squared_norms.ravel()
    norms = np.sqrt(flat)
    norms[norms == 0] = 1
    normalized = weighted.multiply(1 / norms[:, None])
    return normalized.tocsr()


def cosine_scores(vectors: csr_matrix | np.ndarray, liked: np.ndarray) -> np.ndarray:
    """Сравнивает тайтлы с направлением суммы позитивных векторов.

    :param vectors: Нормированные строки TF-IDF или Sentence-BERT.
    :param liked: Индексы позитивных тайтлов в каталоге.
    :returns: Косинусные сходства или минус бесконечность для пустого профиля.
    """
    # Все позитивы имеют одинаковый вес.
    total = vectors[liked].sum(axis=0)
    profile = np.asarray(total).ravel()
    norm = np.linalg.norm(profile)
    if norm == 0:
        return np.full(vectors.shape[0], -np.inf)

    # Скалярное произведение единичных векторов даёт косинус.
    direction = profile / norm
    return vectors @ direction


def jaccard_scores(binary: csr_matrix, liked: np.ndarray) -> np.ndarray:
    """Усредняет сходство Жаккара с каждым позитивом, у которого известны теги.

    :param binary: Бинарная матрица тайтлов и тегов.
    :param liked: Индексы позитивных тайтлов в каталоге.
    :returns: Средние сходства по каталогу или минус бесконечность без профиля.
    """
    # Отбрасываем пустые строки истории до подсчёта среднего.
    sizes = binary.getnnz(axis=1)
    usable = liked[sizes[liked] > 0]
    if len(usable) == 0:
        return np.full(binary.shape[0], -np.inf)

    # Произведение бинарных строк равно числу общих тегов.
    profile = binary[usable]
    overlaps = binary @ profile.T
    shared = overlaps.tocoo()

    # Для непересекающихся пар вклад равен нулю, но они остаются в знаменателе.
    pair_sizes = sizes[shared.row] + sizes[usable[shared.col]]
    union = pair_sizes - shared.data
    similarities = shared.data / union
    totals = np.bincount(shared.row, weights=similarities, minlength=binary.shape[0])
    return totals / len(usable)


def hybrid(ease_top: np.ndarray, content_top: np.ndarray, slots: int = CONTENT_SLOTS) -> list[int]:
    """Дополняет начало EASE уникальными тайтлами и при нехватке возвращает хвост EASE.

    :param ease_top: Упорядоченные ID от EASE.
    :param content_top: Упорядоченные ID контентной модели.
    :param slots: Число мест для контентной модели.
    :returns: Список без дублей длиной не больше исходной выдачи EASE.
    """
    # Сохраняем приоритет начала EASE при удалении дублей.
    limit = len(ease_top)
    keep = max(0, limit - slots)
    ordered = [*ease_top[:keep], *content_top, *ease_top[keep:]]
    unique = dict.fromkeys(ordered)
    return list(unique)[:limit]


def candidate_lists(
    profile: pd.DataFrame,
    items: np.ndarray,
    weights: np.ndarray,
    binary: csr_matrix,
    vectors: csr_matrix,
    semantic: np.ndarray | None = None,
) -> dict[str, list[int]]:
    """Генерирует пять списков без доступа к ответам окна.

    :param profile: История одного пользователя на начало окна.
    :param items: Упорядоченные ID каталога.
    :param weights: Матрица EASE из E23.
    :param binary: Бинарные теги каталога.
    :param vectors: Нормированные TF-IDF признаки.
    :param semantic: Векторы описаний для E28.1, в E28 сравниваем с Жаккаром.
    :returns: ID кандидатов по моделям.
    """
    # Только позитивы формируют профиль, весь известный список исключается.
    known = np.searchsorted(items, profile.anime_id)
    labels = profile.r.fillna(0).to_numpy(dtype=int)
    liked = known[labels > 0]

    # Обе контентные модели используют те же тайтлы, что и EASE.
    scores = {
        "ease": weights[liked].sum(axis=0),
        "content": cosine_scores(vectors, liked),
    }
    if semantic is None:
        alternative = "jaccard"
        scores[alternative] = jaccard_scores(binary, liked)
    else:
        # У пустого описания нет сходства даже при отрицательных баллах других тайтлов.
        alternative = "sbert"
        values = cosine_scores(semantic, liked)
        values[~semantic.any(axis=1)] = -np.inf
        scores[alternative] = values

    # Одинаково исключаем историю и разрешаем ничьи.
    lists = {}
    for name, values in scores.items():
        positions = temporal_eval.unseen_top(values, known)
        lists[name] = items[positions]

    # Для обоих гибридов фиксируем один бюджет кандидатов.
    base = lists["ease"]
    mixed = hybrid(base, lists["content"])
    mixed_alternative = hybrid(base, lists[alternative])
    result = {name: top.tolist() for name, top in lists.items()}
    result["hybrid"] = mixed
    result[f"hybrid_{alternative}"] = mixed_alternative
    return result


def compare_hits(lists: dict[str, list[int]], relevant: set[int]) -> list[dict]:
    """Считает изменения попаданий относительно EASE у одного пользователя.

    :param lists: Упорядоченные кандидаты каждого генератора.
    :param relevant: Все доступные позитивные ответы пользователя.
    :returns: По одной строке метрик на модель.
    """
    # Сравниваем найденные пары и отдельно переходы между промахом и попаданием.
    original = relevant.intersection(lists["ease"])
    records = []
    for name, top in lists.items():
        hits = relevant.intersection(top)
        row = {
            "model": name,
            "recall": len(hits) / len(relevant),
            "hit": bool(hits),
            "added": len(hits - original),
            "lost": len(original - hits),
            "rescued": bool(hits) and not original,
            "missed": bool(original) and not hits,
            "candidates": top,
        }
        records.append(row)
    return records


def evaluate(
    history: pd.DataFrame,
    targets: pd.DataFrame,
    items: np.ndarray,
    weights: np.ndarray,
    binary: csr_matrix,
    semantic: np.ndarray | None = None,
) -> pd.DataFrame:
    """Оценивает генераторы на одних пользователях и ответах B.

    :param history: Известные на срезе записи каталога.
    :param targets: Положительные ответы окна.
    :param items: Отсортированные ID каталога.
    :param weights: Матрица EASE в порядке items.
    :param binary: Матрица тегов в том же порядке.
    :param semantic: Матрица описаний в порядке items для эксперимента E28.1.
    :returns: Метрики каждой пары пользователь-модель.
    """
    # Индексируем историю и вычисляем IDF один раз для всех пользователей.
    profiles = history.groupby("user_id").indices
    vectors = tfidf_vectors(binary)
    records = []

    # Сначала замораживаем выдачу, затем раскрываем ответы.
    for user, answers in targets.groupby("user_id"):
        profile = history.iloc[profiles[user]]
        lists = candidate_lists(profile, items, weights, binary, vectors, semantic)
        relevant = set(answers.anime_id)
        comparisons = compare_hits(lists, relevant)
        user_rows = [{"user_id": user, **row} for row in comparisons]
        records.extend(user_rows)
    return pd.DataFrame(records)


def summarize(results: pd.DataFrame, catalog_size: int) -> pd.DataFrame:
    """Усредняет метрики по пользователям и считает охват каталога.

    :param results: Результат evaluate.
    :param catalog_size: Число доступных тайтлов.
    :returns: Итоговая таблица по генераторам.
    """
    # Каждый пользователь вносит одинаковый вклад в среднюю полноту.
    groups = results.groupby("model")
    summary = groups.agg(
        recall=("recall", "mean"),
        hit_rate=("hit", "mean"),
        hits=("hit", "sum"),
        added=("added", "sum"),
        lost=("lost", "sum"),
        rescued=("rescued", "sum"),
        missed=("missed", "sum"),
    )

    # Для покрытия каждый тайтл учитываем один раз за весь эксперимент.
    shown = results.explode("candidates")
    summary["coverage"] = shown.groupby("model").candidates.nunique() / catalog_size
    sizes = results.candidates.str.len()
    summary["min_size"] = sizes.groupby(results.model).min()
    return summary


def run_comparison(use_sbert: bool) -> dict:
    """Запускает сравнение на фиксированном окне B.

    :param use_sbert: Заменить Жаккара на Sentence-BERT и сохранить отдельный отчёт E28.1.
    """
    # Проверяем согласованность весов E23 с каталогом E27.
    folder = config.PROCESSED / "ease_v1_window_b"
    reference = config.PROCESSED / "e27_reference"
    items = np.load(folder / "anime_ids.npy")
    weights = np.load(folder / "ease.npy", mmap_mode="r")
    catalog = pd.read_csv(reference / "catalog.csv")
    expected_shape = (len(items), len(items))
    if not np.array_equal(items, catalog.anime_id) or weights.shape != expected_shape:
        raise ValueError("Каталог EASE расходится с зафиксированным каталогом B")

    # Разделяем известную историю и ответы до запуска генераторов.
    table = pd.read_csv(folder / "window.csv", dtype={"r": "Int8"})
    history = table[(table.part == "history") & table.eligible]
    targets = pd.read_csv(reference / "targets.csv")
    tags = load_tags()
    binary = binary_tags(items, tags)

    # Разделяем артефакты разных экспериментов.
    experiment = "e28_1" if use_sbert else "e28"
    output = config.PROCESSED / experiment
    output.mkdir(exist_ok=True)
    semantic = embeddings.catalog_vectors(items, output) if use_sbert else None

    # Не создаём пул потоков BLAS для каждого пользовательского профиля.
    with threadpool_limits(limits=1, user_api="blas"):
        results = evaluate(history, targets, items, weights, binary, semantic)
    summary = summarize(results, len(items))

    # Записываем индивидуальные результаты и сводку отдельно.
    results.drop(columns="candidates").to_csv(output / "users.csv", index=False)
    summary.to_csv(output / "metrics.csv")
    print(summary.to_string())
    return summary.to_dict(orient="index")


def run() -> dict:
    """Сравнивает EASE, TF-IDF, Жаккара и два гибрида в E28."""
    return run_comparison(use_sbert=False)


def run_sbert() -> dict:
    """Сравнивает EASE, TF-IDF, Sentence-BERT и два гибрида в E28.1."""
    return run_comparison(use_sbert=True)
