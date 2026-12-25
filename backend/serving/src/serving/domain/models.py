from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

from core.settings import RerankSettings


class Ranker(Protocol):
    """Модель, которая оценивает кандидатов по признакам пары."""

    def predict(self, features: pd.DataFrame, /) -> np.ndarray:
        """Возвращает по одному баллу на каждую строку признаков."""
        ...


@dataclass(frozen=True)
class RerankRules:
    """Данные каталога и настройки правил ленты в том виде, в каком их ждёт serving.domain.rerank.rerank.

    :cvar prequels: anime_id → его прямые приквелы.
    :cvar franchise_of: anime_id → франшиза.
    :cvar popularity: anime_id → log(1 + число зрителей) по всем пользователям.
    :cvar settings: Принятые настройки правил (длина ленты, лимит франшизы, штраф).
    :cvar theme_of: anime_id → его темы Shikimori (для лимита одной темы); аниме без тем здесь нет.
    """

    prequels: dict[int, set[int]]
    franchise_of: pd.Series
    popularity: pd.Series
    settings: RerankSettings
    theme_of: dict[int, frozenset[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class RankerArtifacts:
    """Всё, что нужно ranking в выдаче: модель, порядок признаков и данные каталога для признаков.

    :cvar model: Обученный CatBoostRanker.
    :cvar columns: Колонки-признаки в том порядке, в котором модель их ждёт.
    :cvar item_features: Признаки аниме каталога (anime.anime_features), индекс anime_id.
    :cvar popularity: anime_id → log(1 + число train-зрителей) - признак в том же масштабе,
        что при обучении и оценке модели.
    :cvar links: Связи аниме каталога (franchise.load_anime_links): source, anime_id, link.
    :cvar genres: Жанры аниме каталога (history.load_anime_genres): anime_id, genre_id.
    """

    model: Ranker
    columns: list[str]
    item_features: pd.DataFrame
    popularity: pd.Series
    links: pd.DataFrame
    genres: pd.DataFrame
