import pandas as pd

from core import config
from core.catalog import franchise
from core.catalog.history import genre_features, load_anime_genres
from core.labels import FINISHED
from training.s1_protocol.timeline import windows
from training.s3_ranker.config import RANKING, RECENT_DAYS
from training.s3_ranker.timeline import temporal_groups, temporal_ranker

KEYS = temporal_ranker.KEYS
RECENCY = ["user_days", "item_days", "recent_positive_users", "recent_genre_match"]


def event_ages(events, start):
    """Считает дни с последнего события пары до среза, исключая массовый импорт."""
    past = events[events.event_at < start].copy()
    imports = windows.import_day_dates(past)
    days = pd.MultiIndex.from_arrays([past.user_id, past.event_at.dt.date])
    if imports:
        past = past[~days.isin(imports)]
    last = past.groupby(KEYS).event_at.max()
    return ((start - last) / pd.Timedelta(days=1)).rename("days")


def add_recency(rows, history, ages, genres):
    """Добавляет давность активности и профиль жанров недавних позитивов."""
    dated = history.join(ages, on=KEYS)
    positive = dated[dated.r > 0]
    recent = positive[positive.days <= RECENT_DAYS]

    # Пользовательская активность и последний позитивный отклик на тайтл.
    user_days = dated.groupby("user_id").days.min()
    item_days = positive.groupby("anime_id").days.min()
    user_days.name = "user_days"
    item_days.name = "item_days"
    rows = rows.join(user_days, on="user_id")
    rows = rows.join(item_days, on="anime_id")
    counts = recent.groupby("anime_id").size()
    rows["recent_positive_users"] = rows.anime_id.map(counts).fillna(0)

    # При отсутствии недавней истории сохраняем неизвестное совпадение.
    match = genre_features(rows[KEYS], recent[KEYS], genres)
    rows["recent_genre_match"] = match.genre_match.to_numpy()
    return rows


def mark_familiar(rows, known, names):
    """Помечает знакомые франшизы без изменения порядка строк."""
    keys = ["user_id", "franchise"]
    pairs = rows.join(names, on="anime_id")
    index = pd.MultiIndex.from_frame(pairs[keys])
    familiar = index.isin(known)
    return rows.assign(familiar=familiar)


def load_ages(start: pd.Timestamp) -> pd.Series:
    """Возвращает давность событий пар пользователь-аниме строго до начала окна."""
    columns = KEYS + ["event_at"]
    events = pd.read_csv(config.SOURCE / "user_anime_history.csv", usecols=columns)
    events["event_at"] = pd.to_datetime(events.event_at, utc=True)
    return event_ages(events, start)


def enrich(
    rows: pd.DataFrame,
    history: pd.DataFrame,
    start: pd.Timestamp,
    targets: pd.DataFrame,
    ages: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Добавляет признаки E26 и отметку знакомой франшизы для диагностики.

    :param rows: Кандидаты EASE с признаками E25.
    :param history: Записи списка до среза.
    :param start: Левая граница окна.
    :param targets: Ответы для расчёта метрик.
    :param ages: Давность на тот же срез, если уже рассчитана.
    :returns: Кандидаты и ответы с отметкой знакомой франшизы.
    """
    # Проверяем вход перед построением связей с досмотренными тайтлами.
    if not history.part.eq("history").all():
        raise ValueError("В истории есть будущие ответы")
    completed = history.loc[history.status.isin(FINISHED), KEYS]
    links = franchise.load_anime_links()
    features = franchise.franchise_features(rows[KEYS], completed, links)
    result = rows.merge(features, on=KEYS, validate="one_to_one")

    # Для диагностики знакомой считаем франшизу любого тайтла списка, включая планы.
    names = franchise.load_franchise_names()
    known = history.join(names, on="anime_id").dropna(subset=["franchise"])
    unique_pairs = known[["user_id", "franchise"]].drop_duplicates()
    pairs = pd.MultiIndex.from_frame(unique_pairs)
    result = mark_familiar(result, pairs, names)
    targets = mark_familiar(targets, pairs, names)

    # Используем только события до среза. Жанры отделяем от тем и демографии.
    if ages is None:
        ages = load_ages(start)
    kinds = pd.read_csv(config.SOURCE / "genres.csv")
    genres = load_anime_genres()
    genre_ids = kinds.loc[kinds.kind == "genre", "genre_id"]
    genres = genres[genres.genre_id.isin(genre_ids)]
    result = add_recency(result, history, ages, genres)
    return result, targets


def measure(rows, targets, outside):
    """Считает метрики полного списка, сохраняя исходные позиции для новых франшиз."""
    scores = temporal_groups.score_groups(rows, targets, "order").set_index("user_id")
    novel = temporal_groups.score_groups(rows, outside, "order").set_index("user_id")
    scores["outside"] = novel["ndcg@10"]

    # Считаем состав первой десятки после сортировки ранкером.
    ordered = rows.sort_values("order", kind="stable")
    top = ordered.groupby("user_id").head(10)
    grouped = top.groupby("user_id")
    scores["hit"] = grouped.label.max().gt(0)
    sequel = top.prequel_completed.gt(0)
    scores["sequel"] = sequel.groupby(top.user_id).mean()
    scores["familiar"] = grouped.familiar.mean()
    return scores


def run():
    """Сравнивает на B четыре набора признаков после обучения на A."""
    folder = config.PROCESSED / "e26"
    folder.mkdir(exist_ok=True)
    rows, _ = temporal_ranker.window_features("A", enrich)
    train = temporal_groups.training_rows(rows)
    valid, targets = temporal_ranker.window_features("B", enrich)
    outside = targets[~targets.familiar]

    # Сравниваем с E25, не меняя кандидатов, настройки CatBoost и разбиение.
    variants = {"base": [], "franchise": franchise.FEATURES, "recency": RECENCY,
                "both": franchise.FEATURES + RECENCY}
    params = rows.attrs["window"] | valid.attrs["window"]
    results = {"_params": params}
    for name, extra in variants.items():
        columns = temporal_ranker.FULL + extra
        params[f"features_{name}"] = columns
        valid["order"] = temporal_ranker.predict_order(train, valid, columns, RANKING.loss)
        scores = measure(valid, targets, outside)
        scores.to_csv(folder / f"{name}.csv")
        means = scores.mean()
        summary = means.to_dict()
        results[name] = summary
        print(name, summary, flush=True)
    return results
