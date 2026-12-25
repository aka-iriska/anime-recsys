from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path

import pandas as pd
from catboost import CatBoostRanker

from core import config
from core.catalog import anime as anime_catalog
from core.settings import RerankSettings
from serving.domain.models import RankerArtifacts, RerankRules

RETRIEVAL_ARTIFACTS = config.MODELS / "retrieval_v0"  # retrieval (iALS или EASE) и справочник аниме для выдачи
RERANK_ARTIFACTS = config.MODELS / "rerank_v0"  # данные и настройки правил ленты (serving.domain.rerank)
RANKER_ARTIFACTS = config.MODELS / "ranker_v0"  # CatBoost и данные каталога для признаков пары


def save_anime_values(path: Path, values: pd.Series, column: str) -> None:
    """Сохраняет признак аниме в CSV с явной колонкой идентификатора.

    :param path: Путь к файлу.
    :param values: Значения признака с индексом по аниме.
    :param column: Название признака в файле.
    """
    indexed = values.rename_axis("anime_id")
    table = indexed.reset_index(name=column)
    table.to_csv(path, index=False)


def save_rerank(path: Path, prequels: dict[int, set[int]], franchise_of: pd.Series, popularity: pd.Series,
                themes: pd.DataFrame, settings: RerankSettings, manifest: dict) -> None:
    """Сохраняет данные каталога и настройки, нужные правилам ленты в выдаче.

    :param path: Папка артефактов (создаётся, существующие файлы перезаписываются).
    :param prequels: anime_id → его прямые приквелы (franchise.load_prequels(catalog)).
    :param franchise_of: anime_id → франшиза для аниме каталога.
    :param popularity: anime_id → log(1 + число зрителей).
    :param themes: Темы аниме каталога (anime.load_anime_themes): anime_id, theme_id.
    :param settings: Принятые настройки правил.
    :param manifest: Сводка сборки (дата, версия данных и т. п.).
    """
    path.mkdir(parents=True, exist_ok=True)

    # приквелы - по строке на пару «аниме, его приквел»
    pairs = [(anime_id, prequel) for anime_id, own in prequels.items() for prequel in sorted(own)]
    prequel_table = pd.DataFrame(pairs, columns=["anime_id", "prequel_id"])
    prequel_table.to_csv(path / "prequels.csv", index=False)

    # Сохраняем признаки для ограничений и штрафов при выдаче.
    save_anime_values(path / "franchise.csv", franchise_of, "franchise")
    save_anime_values(path / "popularity.csv", popularity, "popularity")
    themes.to_csv(path / "themes.csv", index=False)
    with (path / "settings.json").open("w", encoding="utf-8") as handle:
        settings_dict = asdict(settings)
        json.dump(settings_dict, handle, ensure_ascii=False, indent=2)
    with (path / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


def load_rerank(path: Path) -> RerankRules:
    """Читает данные и настройки правил ленты.

    :param path: Папка артефактов.
    :returns: RerankRules.
    """
    pairs = pd.read_csv(path / "prequels.csv")
    groups = pairs.groupby("anime_id")["prequel_id"]
    prequel_sets = groups.apply(set)
    prequels = prequel_sets.to_dict()

    franchise_table = pd.read_csv(path / "franchise.csv")
    franchise_of = franchise_table.set_index("anime_id")["franchise"]
    popularity_table = pd.read_csv(path / "popularity.csv")
    popularity = popularity_table.set_index("anime_id")["popularity"]
    with (path / "settings.json").open(encoding="utf-8") as handle:
        stored = json.load(handle)

    # старый settings.json может хранить убранные с тех пор поля - лишние ключи пропускаем
    known_fields = {settings_field.name for settings_field in fields(RerankSettings)}
    stored = {key: value for key, value in stored.items() if key in known_fields}
    settings = RerankSettings(**stored)

    # темы - по строке на пару «аниме, тема»
    theme_table = pd.read_csv(path / "themes.csv")
    theme_sets = theme_table.groupby("anime_id")["theme_id"].apply(frozenset)
    theme_of = {int(anime_id): themes for anime_id, themes in theme_sets.items()}
    return RerankRules(prequels=prequels, franchise_of=franchise_of, popularity=popularity, settings=settings,
                       theme_of=theme_of)


def save_ranker(path: Path, ranker: RankerArtifacts, manifest: dict) -> None:
    """Сохраняет CatBoost вместе с порядком признаков и данными каталога для признаков пары.

    :param path: Папка артефактов (создаётся, существующие файлы перезаписываются).
    :param ranker: Модель и данные (RankerArtifacts).
    :param manifest: Сводка обучения (дата, версия данных, метрики и т. п.).
    """
    path.mkdir(parents=True, exist_ok=True)
    if not isinstance(ranker.model, CatBoostRanker):
        raise TypeError("Для экспорта нужен CatBoostRanker")
    model_path = str(path / "ranker.cbm")
    ranker.model.save_model(model_path)

    # порядок признаков: модель применяется к колонкам строго в этом порядке
    categorical = [c for c in ranker.columns if c in anime_catalog.CATEGORICAL_FEATURES]
    features = {"columns": ranker.columns, "categorical": categorical}
    with (path / "features.json").open("w", encoding="utf-8") as handle:
        json.dump(features, handle, ensure_ascii=False, indent=2)
    ranker.item_features.to_csv(path / "item_features.csv")
    save_anime_values(path / "popularity.csv", ranker.popularity, "popularity")
    ranker.links.to_csv(path / "links.csv", index=False)
    ranker.genres.to_csv(path / "genres.csv", index=False)
    with (path / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


def load_ranker(path: Path) -> RankerArtifacts:
    """Читает CatBoost и данные для его признаков.

    :param path: Папка артефактов.
    :returns: RankerArtifacts.
    """
    model = CatBoostRanker()
    model_path = str(path / "ranker.cbm")
    model.load_model(model_path)
    with (path / "features.json").open(encoding="utf-8") as handle:
        features = json.load(handle)

    # категории - строки как при обучении: "123" (студия) не должна стать числом, "none" - пропуском
    text_columns = {c: str for c in features["categorical"]}
    item_features = pd.read_csv(path / "item_features.csv", index_col="anime_id", dtype=text_columns,
                                keep_default_na=False, na_values=[""])
    item_features = anime_catalog.categorical_as_text(item_features)
    popularity_table = pd.read_csv(path / "popularity.csv")
    popularity = popularity_table.set_index("anime_id")["popularity"]
    links = pd.read_csv(path / "links.csv")
    genres = pd.read_csv(path / "genres.csv")
    return RankerArtifacts(model=model, columns=features["columns"], item_features=item_features,
                           popularity=popularity, links=links, genres=genres)


def load_manifest(path: Path) -> dict:
    """Сводка сборки артефактов (manifest.json) - для ответа /info.

    :param path: Папка артефактов.
    :returns: Содержимое manifest.json.
    """
    with (path / "manifest.json").open(encoding="utf-8") as handle:
        return json.load(handle)
