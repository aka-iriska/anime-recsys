from __future__ import annotations

import logging
from functools import lru_cache

import pandas as pd

from core import config, logs

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


def sequel_pairs(relations: pd.DataFrame) -> pd.DataFrame:
    """Пары «аниме → его прямое продолжение» из связей между аниме.

    Связи в данных несимметричны: часть пар записана только как «приквел» со стороны
    продолжения. Поэтому берём и строки sequel, и развёрнутые строки prequel.

    :param relations: Строки anime_relations.csv со связями аниме → аниме
        (anime_id, target_id, relation_kind).
    :returns: DataFrame с колонками source, anime_id без повторов: anime_id - продолжение source.
    """
    # строка (A, sequel, B): B - продолжение A
    sequel_rows = relations[relations["relation_kind"] == "sequel"]
    forward = sequel_rows.rename(columns={"anime_id": "source", "target_id": "anime_id"})[["source", "anime_id"]]

    # строка (B, prequel, A): A - приквел B, то есть B - продолжение A
    prequel_rows = relations[relations["relation_kind"] == "prequel"]
    backward = prequel_rows.rename(columns={"target_id": "source"})[["source", "anime_id"]]
    pairs = pd.concat([forward, backward], ignore_index=True)
    return pairs.drop_duplicates(ignore_index=True)


@lru_cache(maxsize=1)
def _load_anime_relations() -> pd.DataFrame:
    """Связи аниме → аниме из anime_relations.csv; читаются один раз за процесс.

    Не меняйте результат на месте: его разделяют все вызовы.

    :returns: Строки anime_relations.csv с target_type == "Anime".
    """
    relations = pd.read_csv(config.SOURCE / "anime_relations.csv")
    return relations[relations["target_type"] == "Anime"]


def _franchise_links(chronology: pd.DataFrame) -> pd.DataFrame:
    """Строит направленные связи между разными тайтлами одной хронологии.

    :param chronology: Таблица с колонками seed_anime_id и anime_id.
    :returns: Строки source, anime_id и link для общей франшизы.
    """
    # Для каждой хронологии получаем все пары её участников.
    members = chronology[["seed_anime_id", "anime_id"]]
    sources = members.rename(columns={"anime_id": "source"})
    pairs = sources.merge(members, on="seed_anime_id")

    # Сам тайтл не должен увеличивать число совпадений.
    distinct = pairs["source"] != pairs["anime_id"]
    links = pairs.loc[distinct, ["source", "anime_id"]]
    return links.assign(link="franchise")


def load_anime_links() -> pd.DataFrame:
    """Связи между аниме: продолжение, любая прямая связь, общая франшиза.

    Это данные каталога, а не пользователей: в момент рекомендации они уже известны,
    поэтому утечки здесь нет. Связь направленная: «если досмотрено source, то anime_id связано с ним».

    :returns: DataFrame с колонками source, anime_id, link, где link:
        "sequel" - anime_id является продолжением source;
        "related" - у source есть любая прямая связь с anime_id (сиквел, приквел, спин-офф, ...);
        "franchise" - source и anime_id стоят в одной хронологии франшизы.
    """

    # прямые связи между аниме (связи с мангой не нужны)
    relations = _load_anime_relations()

    # продолжения: anime_id - сиквел source (то же определение, что в протоколе оценки)
    sequels = sequel_pairs(relations)
    sequels = sequels.assign(link="sequel")

    # любая прямая связь
    direct = relations.rename(columns={"anime_id": "source", "target_id": "anime_id"})
    related = direct[["source", "anime_id"]].assign(link="related")

    # франшиза: все пары аниме из одной хронологии, кроме пары аниме с самим собой
    chronology = pd.read_csv(config.SOURCE / "anime_chronology.csv")
    franchise = _franchise_links(chronology)

    # одна пара может встретиться в нескольких хронологиях - оставляем один раз
    links = pd.concat([sequels, related, franchise], ignore_index=True)
    links = links.drop_duplicates(ignore_index=True)
    logs.table(logger, "связи между аниме", links)
    logs.counts(logger, "связи по видам", links["link"])
    return links


def _load_sequel_pairs() -> pd.DataFrame:
    """Пары «аниме → его прямое продолжение» из anime_relations.csv (см. sequel_pairs).

    :returns: DataFrame с колонками source, anime_id: anime_id - продолжение source.
    """
    relations = _load_anime_relations()
    return sequel_pairs(relations)


def load_sequels() -> dict[int, set[int]]:
    """Прямые продолжения каждого аниме: anime_id → множество anime_id его сиквелов.

    :returns: Словарь только для аниме, у которых есть хотя бы одно продолжение.
    """
    pairs = _load_sequel_pairs()
    grouped = pairs.groupby("source")["anime_id"]
    sequels = grouped.apply(set)
    return sequels.to_dict()


def load_prequels(catalog: set[int] | None = None) -> dict[int, set[int]]:
    """Прямые приквелы каждого аниме: anime_id → аниме, продолжением которых оно является.

    :param catalog: Если задан, оставляем только аниме, все приквелы которых в каталоге.
        Приквел вне каталога пользователь в наших данных «досмотреть» не может: проверить
        правило «сначала приквел» для такого аниме нельзя, поэтому оно его не блокирует.
    :returns: Словарь только для аниме, у которых есть хотя бы один приквел.
    """
    # пары «продолжение → приквел»
    pairs = _load_sequel_pairs()
    grouped = pairs.groupby("anime_id")["source"]
    sources = grouped.apply(set)
    prequels = sources.to_dict()
    if catalog is None:
        return prequels

    # аниме с приквелом вне каталога правило не проверяет
    return {anime_id: own for anime_id, own in prequels.items() if own <= catalog}


def load_franchise_names() -> pd.Series:
    """Франшиза каждого аниме (поле franchise в anime.csv) для ограничения франшиз в ленте.

    :returns: Series с индексом anime_id; у аниме без франшизы - своё имя "anime_<id>", то есть
        оно ни с чем не группируется.
    """
    anime = pd.read_csv(config.SOURCE / "anime.csv", usecols=["anime_id", "franchise"])

    # аниме без франшизы - сама себе франшиза
    own = "anime_" + anime["anime_id"].astype(str)
    names = anime["franchise"].fillna(own)
    anime_ids = anime["anime_id"].to_numpy()
    values = names.to_numpy()
    return pd.Series(values, index=anime_ids, name="franchise")


def _link_counts(linked: pd.DataFrame) -> pd.DataFrame:
    """Подсчитывает связи с историей по каждому виду для пар пользователь-аниме."""
    # Одна строка соответствует связи кандидата с тайтлом истории.
    grouped = linked.groupby(["user_id", "anime_id", "link"])
    counts = grouped.size()
    logs.table(logger, "шаг 3а: число связей по пользователю, кандидату и виду", counts)

    # Отсутствующий вид связи тоже должен иметь колонку для модели.
    wide = counts.unstack("link", fill_value=0)
    kinds = list(LINK_FEATURES)
    aligned = wide.reindex(columns=kinds, fill_value=0)
    features = aligned.rename(columns=LINK_FEATURES)
    logs.table(logger, "шаг 3б: число связей каждого вида в отдельных колонках", features)
    return features


def franchise_features(pairs: pd.DataFrame, history: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Признаки пары «пользователь - кандидат» по связям кандидата с историей пользователя.

    Для каждой пары считается, сколько аниме из истории пользователя связано с кандидатом
    каждым видом связи из links. Например, prequel_completed = 2 значит, что пользователь
    досмотрел два аниме, продолжением которых является кандидат.

    :param pairs: Пары (user_id, anime_id), для которых нужны признаки: кандидаты.
    :param history: Что пользователь досмотрел и модель «знает» (user_id, anime_id): для
        датасета - input, без спрятанных ответов; в продукте - вся история.
    :param links: Результат load_anime_links (source, anime_id, link).
    :returns: DataFrame с колонками user_id, anime_id, prequel_completed, n_related,
        n_franchise; строки в том же порядке, что pairs; где связей нет - 0.
    """
    # для каждого досмотренного аниме - все аниме, связанные с ним: (user_id, anime_id, link)
    watched = history.rename(columns={"anime_id": "source"})
    linked = watched.merge(links, on="source")
    logs.table(logger, "шаг 1: досмотренное (source) и связанные с ним аниме", linked)

    # оставляем только связи, которые ведут к кандидатам
    asked = pairs[["user_id", "anime_id"]].drop_duplicates()
    linked = linked.merge(asked, on=["user_id", "anime_id"])
    logs.table(logger, "шаг 2: только связи, ведущие к кандидатам", linked)

    # Возвращаем нули для кандидатов без связей, сохраняя порядок строк.
    counts = _link_counts(linked)
    keys = ["user_id", "anime_id"]
    out = pairs[keys].merge(counts, left_on=keys, right_index=True, how="left")
    values = out[FEATURES].fillna(0)
    out[FEATURES] = values.astype(int)
    logs.table(logger, "итог: признаки франшизы для каждой пары (нет связей - 0)", out)
    return out


# вид связи → название признака
LINK_FEATURES: dict[str, str] = {"sequel": "prequel_completed", "related": "n_related", "franchise": "n_franchise"}
FEATURES: list[str] = [*LINK_FEATURES.values()]
