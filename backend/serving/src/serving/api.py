from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from core import feedback, logs
from serving import shikimori
from serving.directory import AnimeCard
from serving.recommender import Recommender
from serving.settings import ServerSettings

settings = ServerSettings()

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

    Записи entries раскладываются по политике меток core.feedback: позитивы строят вектор и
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


def anime_out(card: AnimeCard) -> AnimeOut:
    """Карточка аниме в формате ответа API.

    :param card: Карточка из справочника.
    :returns: AnimeOut со ссылкой на страницу Shikimori.
    """
    url = f"https://shikimori.io/animes/{card.anime_id}"
    return AnimeOut(anime_id=card.anime_id, title=card.title, name=card.name, russian=card.russian,
                    kind=card.kind, year=card.year, episodes=card.episodes, genres=card.genres,
                    poster_url=card.poster_url, poster_main_url=card.poster_main_url, url=url)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Загружает артефакты моделей один раз при старте сервиса.

    :param application: Приложение FastAPI.
    """
    logs.enable()
    application.state.recommender = Recommender.load()
    yield


app = FastAPI(title="Shikimori anime recommender", lifespan=lifespan)
# фронтенд открыт на другом адресе (порт 3000), поэтому браузеру нужно разрешение CORS
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/health")
def health() -> dict[str, str]:
    """Проверка, что сервис жив и модели загружены.

    :returns: {"status": "ok"}.
    """
    return {"status": "ok"}


@app.get("/info")
def info() -> dict:
    """Версии моделей и данных: manifest.json каждой папки артефактов и настройки ленты.

    :returns: {"artifacts": {папка: manifest}, "rerank": настройки правил}.
    """
    recommender = app.state.recommender
    return {"artifacts": recommender.manifests, "rerank": recommender.rules.settings}


def request_signals(request: FeedRequest) -> feedback.UserSignals:
    """Сигналы пользователя из запроса: записи по политике меток плюс поля без статусов.

    :param request: Запрос ленты.
    :returns: UserSignals: позитивы, негативы, всё, что не показывать, избранное.
    """
    entries = [feedback.ListEntry(e.anime_id, e.status, e.score, e.favourite) for e in request.entries]
    signals = feedback.split_entries(entries)

    # поля без статусов: history - позитивы, exclude - только не показывать
    positives = signals.positives + [a for a in request.history if a not in signals.seen]
    seen = signals.seen | set(request.history) | set(request.exclude)
    favourites = signals.favourites + list(request.favourites)
    return feedback.UserSignals(positives=positives, negatives=signals.negatives, seen=seen, favourites=favourites,
                                below_mean=signals.below_mean)


@app.post("/feed")
def feed(request: FeedRequest) -> FeedResponse:
    """Страница ленты по истории пользователя: retrieval (EASE или iALS) → CatBoost → правила ленты, с причинами.

    Следующая страница - тот же запрос с shown: всё, что уже показано в этом заходе.

    :param request: Список пользователя, исключения, избранное, длина страницы и уже показанное.
    :returns: FeedResponse.
    """
    signals = request_signals(request)
    result = app.state.recommender.feed(signals.positives, exclude=signals.seen, favourites=signals.favourites,
                                        k=request.k, negatives=signals.negatives, below_mean=signals.below_mean,
                                        shown=request.shown)
    items = []
    for item in result.items:
        out = FeedItemOut(anime=anime_out(item.card), score=item.score, reason=item.reason,
                          reason_anime_id=item.reason_anime_id)
        items.append(out)
    return FeedResponse(items=items, strategy=result.strategy, history_used=result.history_used)


# /anime/search объявлен раньше /anime/{anime_id}, иначе "search" разбирался бы как id
@app.get("/anime/search")
def search(q: str = Query(min_length=1, max_length=100), limit: int = Query(default=10, ge=1)) -> list[AnimeOut]:
    """Поиск аниме каталога по названию - чтобы собрать историю на фронтенде.

    :param q: Часть названия латиницей или по-русски.
    :param limit: Сколько результатов вернуть (не больше ServerSettings.search_limit).
    :returns: Карточки: сначала названия, начинающиеся с запроса, затем по популярности.
    """
    limit = min(limit, settings.search_limit)
    cards = app.state.recommender.directory.search(q, limit)
    return [anime_out(card) for card in cards]


@app.get("/anime/{anime_id}")
def anime(anime_id: int) -> AnimeOut:
    """Карточка аниме каталога.

    :param anime_id: Идентификатор аниме на Shikimori.
    :returns: AnimeOut; 404, если аниме нет в каталоге.
    """
    card = app.state.recommender.directory.card(anime_id)
    if card is None:
        raise HTTPException(status_code=404, detail=f"Аниме {anime_id} нет в каталоге рекомендаций")
    return anime_out(card)


def imported_entry(rate: shikimori.ImportedRate, favourites: set[int]) -> ImportedEntryOut:
    """Запись импортированного списка с названием из справочника, если аниме в каталоге.

    :param rate: Запись списка с Shikimori.
    :param favourites: anime_id избранного пользователя.
    :returns: ImportedEntryOut.
    """
    card = app.state.recommender.directory.card(rate.anime_id)
    title = card.title if card is not None else rate.title
    return ImportedEntryOut(anime_id=rate.anime_id, title=title, status=rate.status, score=rate.score,
                            favourite=rate.anime_id in favourites, in_catalog=rate.anime_id in app.state.recommender.column_of)


@app.get("/shikimori/{nickname}/list")
def import_list(nickname: str) -> ImportResponse:
    """Публичный список аниме и избранное пользователя Shikimori - чтобы не набирать историю вручную.

    :param nickname: Ник на Shikimori.
    :returns: ImportResponse; 404 - пользователя нет или список закрыт, 502 - Shikimori недоступен.
    """
    try:
        rates = shikimori.user_rates(nickname, settings)
        favourites = shikimori.favourite_anime(nickname, settings)
    except shikimori.UserNotFound as error:
        raise HTTPException(status_code=404, detail=f"На Shikimori нет открытого списка у «{nickname}»") from error
    except shikimori.ShikimoriUnavailable as error:
        raise HTTPException(status_code=502, detail=f"Shikimori не ответил: {error}") from error

    entries = [imported_entry(rate, favourites) for rate in rates]
    return ImportResponse(nickname=nickname, entries=entries)
