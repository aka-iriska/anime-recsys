from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["watching", "planned", "completed", "on_hold", "dropped", "rewatching"]


class EntryIn(BaseModel):
    """Запись списка пользователя в запросе ленты.

    :cvar anime_id: Аниме.
    :cvar status: Статус как на Shikimori.
    :cvar score: Оценка 1-10; 0 - оценки нет.
    :cvar favourite: Аниме в избранном.
    """

    anime_id: int
    status: Status
    score: int = Field(default=0, ge=0, le=10)
    favourite: bool = False


class FeedRequest(BaseModel):
    """Запрос ленты: список пользователя со статусами и оценками.

    Записи entries раскладываются по политике меток core.labels: позитивы строят вектор и
    признаки, негативы понижают похожее, остальное только не показывается. Поля history,
    exclude и favourites - простой вариант без статусов (ссылка ?history=..., старые клиенты).

    :cvar entries: Записи списка.
    :cvar history: anime_id позитивов без статуса.
    :cvar exclude: anime_id, которые нельзя показывать (скрытые).
    :cvar favourites: anime_id избранного (учитывается то, что есть среди позитивов).
    :cvar k: Длина ленты; не задана - принятая длина из настроек правил.
    :cvar shown: anime_id, уже показанные на прошлых страницах ленты (бесконечная прокрутка).
    """

    entries: list[EntryIn] = Field(default_factory=list, max_length=5000)
    history: list[int] = Field(default_factory=list, max_length=5000)
    exclude: list[int] = Field(default_factory=list, max_length=5000)
    favourites: list[int] = Field(default_factory=list, max_length=500)
    k: int | None = Field(default=None, ge=1, le=100)
    shown: list[int] = Field(default_factory=list, max_length=1000)


class ImportedEntryOut(BaseModel):
    """Запись списка, импортированная с Shikimori.

    :cvar anime_id: Аниме.
    :cvar title: Название для показа.
    :cvar status: Статус как на Shikimori.
    :cvar score: Оценка 0-10.
    :cvar favourite: Аниме в избранном.
    :cvar in_catalog: Есть в каталоге модели (иначе только не показывается в ленте).
    """

    anime_id: int
    title: str
    status: Status
    score: int
    favourite: bool
    in_catalog: bool


class ImportResponse(BaseModel):
    """Импортированный список пользователя.

    :cvar nickname: Ник на Shikimori.
    :cvar entries: Записи списка.
    """

    nickname: str
    entries: list[ImportedEntryOut]


class AnimeOut(BaseModel):
    """Аниме для показа: название, постер, жанры.

    :cvar anime_id: Идентификатор аниме на Shikimori.
    :cvar title: Название для показа (русское, иначе латиницей).
    :cvar name: Название латиницей.
    :cvar russian: Русское название, если есть.
    :cvar kind: Тип: tv, movie, ova, ...
    :cvar year: Год начала показа.
    :cvar episodes: Число серий.
    :cvar genres: Жанры через запятую.
    :cvar poster_url: Маленький постер.
    :cvar poster_main_url: Крупный постер.
    :cvar url: Страница аниме на Shikimori.
    """

    anime_id: int
    title: str
    name: str
    russian: str | None
    kind: str | None
    year: int | None
    episodes: int | None
    genres: str | None
    poster_url: str | None
    poster_main_url: str | None
    url: str


class FeedItemOut(BaseModel):
    """Позиция ленты.

    :cvar anime: Аниме.
    :cvar score: Балл модели (у популярной ленты - популярность).
    :cvar reason: Почему аниме в ленте.
    :cvar reason_anime_id: Аниме из истории, на которое ссылается причина.
    """

    anime: AnimeOut
    score: float
    reason: str
    reason_anime_id: int | None


class FeedResponse(BaseModel):
    """Лента.

    :cvar items: Позиции по порядку показа.
    :cvar strategy: "personal" (retrieval → CatBoost → правила) или "popular" (истории в каталоге нет).
    :cvar history_used: Сколько аниме истории нашлось в каталоге.
    """

    items: list[FeedItemOut]
    strategy: str
    history_used: int
