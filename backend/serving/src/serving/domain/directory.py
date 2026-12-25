from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class AnimeCard:
    """Сведения об аниме для ленты, карточки и поиска.

    :cvar anime_id: Идентификатор аниме на Shikimori.
    :cvar name: Название латиницей.
    :cvar russian: Русское название, если есть.
    :cvar kind: Тип: tv, movie, ova, ...
    :cvar year: Год начала показа, если известен.
    :cvar episodes: Число серий, если известно.
    :cvar genres: Жанры через запятую.
    :cvar poster_url: Маленький постер (для ленты), если есть.
    :cvar poster_main_url: Крупный постер (для карточки), если есть.
    """

    anime_id: int
    name: str
    russian: str | None
    kind: str | None
    year: int | None
    episodes: int | None
    genres: str | None
    poster_url: str | None
    poster_main_url: str | None

    @property
    def title(self) -> str:
        """Название для показа: русское, если есть, иначе латиницей."""
        return self.russian or self.name


def text_or_none(value) -> str | None:
    """Значение ячейки как строка; пропуск (NaN) - None.

    :param value: Значение из DataFrame.
    :returns: Строка или None.
    """
    if pd.isna(value):
        return None
    return str(value)


def int_or_none(value) -> int | None:
    """Значение ячейки как целое; пропуск и 0 («нет данных» в источнике) - None.

    :param value: Значение из DataFrame.
    :returns: Целое или None.
    """
    if pd.isna(value) or int(value) == 0:
        return None
    return int(value)


def search_names(titles: pd.Series) -> pd.Series:
    """Приводит названия к нижнему регистру и порядку строк справочника."""
    filled = titles.fillna("")
    normalized = filled.str.lower()
    return normalized.reset_index(drop=True)


def optional_text(row, field: str) -> str | None:
    """Читает текстовое поле, которое может отсутствовать в версии справочника."""
    value = getattr(row, field, None)
    return text_or_none(value)


class AnimeDirectory:
    """Справочник аниме каталога: карточка по id и поиск по названию.

    Поиск - подстрока в латинском или русском названии без учёта регистра; первыми идут
    названия, которые начинаются с запроса, затем - более популярные.
    """

    def __init__(self, anime: pd.DataFrame, popularity: pd.Series):
        """Строит карточки и строки для поиска.

        :param anime: Справочник из models/retrieval_v0/anime.csv (anime_id, name, russian, kind,
            aired_on, episodes, genres, poster_url, poster_main_url).
        :param popularity: anime_id → популярность (для порядка результатов поиска).
        """
        self.cards = {}
        for row in anime.itertuples(index=False):
            card = self.make_card(row)
            self.cards[card.anime_id] = card

        # строки поиска: оба названия в нижнем регистре
        self.ids = anime["anime_id"].to_numpy()
        self.names = search_names(anime["name"])
        self.russian = search_names(anime["russian"])
        self.popularity = popularity.reindex(self.ids, fill_value=0.0).to_numpy()

    @staticmethod
    def make_card(row) -> AnimeCard:
        """Карточка из строки справочника.

        :param row: Строка anime.itertuples() с полями справочника.
        :returns: AnimeCard.
        """
        # В старых справочниках дата и количество серий могут отсутствовать.
        aired_on = optional_text(row, "aired_on")
        year = int(aired_on[:4]) if aired_on and aired_on[:4].isdigit() else None
        raw_episodes = getattr(row, "episodes", None)
        episodes = int_or_none(raw_episodes)

        # Нормализуем пропуски перед созданием карточки.
        anime_id = int(row.anime_id)
        name = str(row.name)
        russian = text_or_none(row.russian)
        kind = optional_text(row, "kind")
        genres = optional_text(row, "genres")
        poster_url = optional_text(row, "poster_url")
        poster_main_url = optional_text(row, "poster_main_url")
        return AnimeCard(
            anime_id=anime_id,
            name=name,
            russian=russian,
            kind=kind,
            year=year,
            episodes=episodes,
            genres=genres,
            poster_url=poster_url,
            poster_main_url=poster_main_url,
        )

    def card(self, anime_id: int) -> AnimeCard | None:
        """Карточка аниме каталога.

        :param anime_id: Идентификатор аниме.
        :returns: AnimeCard или None, если аниме нет в каталоге.
        """
        key = int(anime_id)
        return self.cards.get(key)

    def search(self, query: str, limit: int = 20) -> list[AnimeCard]:
        """Аниме каталога, в названии которых есть запрос.

        :param query: Часть названия (латиницей или по-русски).
        :param limit: Сколько результатов вернуть.
        :returns: Карточки: сначала названия, начинающиеся с запроса, затем по популярности.
        """
        text = query.strip().lower()
        if not text:
            return []

        # запрос где-то в названии и запрос в начале названия
        contains = self.names.str.contains(text, regex=False) | self.russian.str.contains(text, regex=False)
        starts = self.names.str.startswith(text) | self.russian.str.startswith(text)
        found = contains.to_numpy().nonzero()[0]

        # порядок: сначала совпадения с начала, внутри - по убыванию популярности
        order = pd.DataFrame({"starts": starts.to_numpy()[found], "popularity": self.popularity[found]})
        order = order.sort_values(["starts", "popularity"], ascending=False, kind="stable")
        positions = order.index.to_numpy()[:limit]
        top = found[positions]
        return [self.cards[int(self.ids[i])] for i in top]
