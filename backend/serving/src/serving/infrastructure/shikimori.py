from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from core.labels import STATUSES
from serving.infrastructure.settings import ServerSettings


class UserNotFound(Exception):
    """На Shikimori нет пользователя с таким ником (или его список закрыт)."""


class ShikimoriUnavailable(Exception):
    """Shikimori не ответил или ответил ошибкой."""


@dataclass(frozen=True)
class ImportedRate:
    """Запись публичного списка пользователя на Shikimori.

    :cvar anime_id: Аниме.
    :cvar title: Русское название, иначе латиницей.
    :cvar status: Один из core.labels.STATUSES.
    :cvar score: Оценка 0-10.
    """

    anime_id: int
    title: str
    status: str
    score: int


def fetch_json(path: str, settings: ServerSettings) -> object:
    """GET-запрос к API Shikimori с обязательным User-Agent.

    :param path: Путь с параметрами, например /api/users/nick/anime_rates?is_nickname=1.
    :param settings: Настройки сервера (адрес, User-Agent, таймаут).
    :returns: Разобранный JSON ответа.
    """
    # Shikimori требует идентификатор клиента в заголовке каждого запроса.
    url = settings.shikimori_url + path
    headers = {"User-Agent": settings.shikimori_user_agent}
    request = urllib.request.Request(url, headers=headers)

    # Различаем закрытый список и сбой внешнего сервиса.
    try:
        with urllib.request.urlopen(request, timeout=settings.shikimori_timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        if error.code in (403, 404):
            raise UserNotFound(path) from error
        raise ShikimoriUnavailable(f"HTTP {error.code}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        detail = str(error)
        raise ShikimoriUnavailable(detail) from error

    return json.loads(body)


def user_path(nickname: str, resource: str, query: str = "") -> str:
    """Путь к ресурсу пользователя по нику.

    :param nickname: Ник на Shikimori (может содержать пробелы и кириллицу).
    :param resource: anime_rates или favourites.
    :param query: Дополнительные параметры запроса без «&» в начале.
    :returns: Путь вида /api/users/<ник>/<ресурс>?is_nickname=1&....
    """
    quoted = urllib.parse.quote(nickname, safe="")
    extra = f"&{query}" if query else ""
    return f"/api/users/{quoted}/{resource}?is_nickname=1{extra}"


def parse_rate(row: dict) -> ImportedRate | None:
    """Запись списка из ответа anime_rates.

    :param row: Элемент ответа API.
    :returns: ImportedRate; None, если статус неизвестен.
    """
    # Пропускаем статусы, которые не поддерживает политика меток.
    status = row.get("status")
    if status not in STATUSES:
        return None

    # Если название отсутствует, показываем исходный идентификатор.
    anime = row["anime"]
    anime_id = int(anime["id"])
    title = anime.get("russian") or anime.get("name") or str(anime["id"])
    raw_score = row.get("score") or 0
    score = int(raw_score)
    return ImportedRate(anime_id=anime_id, title=title, status=status, score=score)


def user_rates(nickname: str, settings: ServerSettings) -> list[ImportedRate]:
    """Публичный список аниме пользователя (до 5000 записей за один запрос).

    :param nickname: Ник на Shikimori.
    :param settings: Настройки сервера.
    :returns: Записи списка в порядке ответа API.
    """
    path = user_path(nickname, "anime_rates", "limit=5000")
    rows = fetch_json(path, settings)

    # записи с известным статусом
    rates = []
    for row in rows:
        rate = parse_rate(row)
        if rate is not None:
            rates.append(rate)
    return rates


def favourite_anime(nickname: str, settings: ServerSettings) -> set[int]:
    """anime_id избранного пользователя.

    :param nickname: Ник на Shikimori.
    :param settings: Настройки сервера.
    :returns: Множество anime_id.
    """
    path = user_path(nickname, "favourites")
    favourites = fetch_json(path, settings)
    return {int(anime["id"]) for anime in favourites.get("animes", [])}
