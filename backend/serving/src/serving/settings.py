from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerSettings(BaseSettings):
    """Настройки сервера выдачи из переменных окружения с префиксом RECSYS_.

    Пути к данным и моделям - в core.config (RECSYS_ROOT, RECSYS_MODELS), уровень логов -
    RECSYS_LOG_LEVEL (core.logs.enable), решения о модели -
    в артефактах (params.json, settings.json); здесь только то, что касается самого сервера.

    :cvar cors_origins: Адреса фронтенда, которым можно обращаться к API
        (RECSYS_CORS_ORIGINS='["http://localhost:3000"]'); "*" - любым.
    :cvar search_limit: Наибольшее число результатов поиска.
    :cvar shikimori_url: Адрес Shikimori для импорта списка по нику.
    :cvar shikimori_user_agent: Имя приложения в заголовке User-Agent: Shikimori требует его от клиентов API.
    :cvar shikimori_timeout: Сколько секунд ждать ответа Shikimori.
    """

    model_config = SettingsConfigDict(env_prefix="RECSYS_")

    cors_origins: list[str] = ["*"]
    search_limit: int = 20
    shikimori_url: str = "https://shikimori.io"
    shikimori_user_agent: str = "anime-feed-recsys"
    shikimori_timeout: float = 10.0
