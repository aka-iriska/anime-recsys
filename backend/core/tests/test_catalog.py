import pandas as pd

from core.catalog import anime, franchise, history, pairs, rules
from core.settings import PROTOCOL


def test_catalog_requires_kind_and_completed_threshold() -> None:
    """В каталог попадают разрешённые типы с достаточным числом досмотров."""
    titles = pd.DataFrame({"anime_id": [1, 2, 3], "kind": ["tv", "music", "movie"]})
    threshold = PROTOCOL.min_completed_per_anime
    rates = pd.DataFrame(
        {
            "anime_id": [1] * threshold + [2] * threshold + [3] * threshold,
            "status": ["completed"] * (3 * threshold - 1) + ["watching"],
        }
    )

    catalog = rules.build_catalog(titles, rates)
    selected = rules.restrict_to_catalog(rates, catalog)
    assert catalog == {1}
    assert selected.anime_id.tolist() == [1] * threshold


def test_anime_features_keep_row_alignment() -> None:
    """Смена индекса на anime_id сохраняет порядок, нули длительности становятся пропусками."""
    source = pd.DataFrame(
        {
            "anime_id": [20, 10],
            "aired_on": ["2014-04-01", None],
            "episodes": [12, 0],
            "duration": [24, 0],
            "kind": ["tv", "movie"],
            "rating": [None, "pg"],
            "origin": ["manga", None],
            "studio_id": [42, None],
        },
        index=[7, 3],
    )

    features = anime.anime_features(source)
    assert features.index.tolist() == [20, 10]
    assert features.loc[20, "total_minutes"] == 288
    assert features.loc[20, "year"] == 2014
    assert features.loc[20, "rating"] == "unknown"
    assert features.studio.tolist() == ["42", "unknown"]
    missing = features.loc[10, ["episodes", "duration", "total_minutes", "year"]]
    assert missing.isna().all()


def test_sequels_combine_both_directions_once() -> None:
    """Обратное описание приквела дополняет связи без двойного учёта."""
    relations = pd.DataFrame(
        {
            "anime_id": [1, 2, 3, 4],
            "target_id": [2, 1, 2, 1],
            "relation_kind": ["sequel", "prequel", "prequel", "other"],
        }
    )
    result = franchise.sequel_pairs(relations)
    assert result.values.tolist() == [[1, 2], [2, 3]]


def test_genre_features_distinguish_unknown_from_no_match() -> None:
    """Без истории или жанров сходство неизвестно, при несовпадении оно нулевое."""
    candidates = pd.DataFrame({"user_id": [7, 8, 7, 7, 7], "anime_id": [3, 3, 4, 5, 3]})
    watched = pd.DataFrame({"user_id": [7, 7], "anime_id": [1, 2]})
    genres = pd.DataFrame({"anime_id": [1, 3, 3, 4], "genre_id": [10, 10, 20, 20]})

    # Жанр 10 встречается в половине истории, жанр 20 не встречается.
    result = history.genre_features(candidates, watched, genres)
    assert result.anime_id.tolist() == candidates.anime_id.tolist()
    assert result.genre_match.iloc[[0, 2, 4]].tolist() == [0.25, 0.0, 0.25]
    assert result.genre_max.iloc[0] == 0.5
    unknown = result.genre_match.iloc[[1, 3]]
    assert unknown.isna().all()


def test_pair_features_exclude_hidden_favourites() -> None:
    """Скрытый тайтл из избранного не влияет на признаки кандидатов."""
    candidates = pd.DataFrame({"user_id": [7, 7, 7], "anime_id": [4, 3, 4]})
    watched = pd.DataFrame({"user_id": [7, 7], "anime_id": [1, 2]})
    favourites = pd.DataFrame({"user_id": [7, 7, 7], "anime_id": [1, 1, 5]})
    items = pd.DataFrame({"year": [2000, 2010, 2020, 2022], "kind": ["tv", "movie", "tv", "ova"]}, index=[1, 2, 3, 4])
    links = pd.DataFrame({"source": [1, 5], "anime_id": [3, 4], "link": ["sequel", "sequel"]})
    genres = pd.DataFrame({"anime_id": [1, 3, 4, 5], "genre_id": [10, 10, 20, 20]})

    # Из трёх записей избранного известна только одна уникальная пара.
    result = pairs.pair_features(candidates, watched, favourites, items, links, genres)
    assert result.anime_id.tolist() == [4, 3]
    assert result.fav_prequel_completed.tolist() == [0, 1]
    assert result.fav_genre_match.tolist() == [0.0, 1.0]
    assert result.history_size.tolist() == [2, 2]
    assert result.year_gap.tolist() == [17, 15]
    assert result.kind_share.tolist() == [0.0, 0.5]

    # Контракт порядка признаков общий для обучения и выдачи.
    groups = ["franchise", "genres", "profile", "favourites"]
    expected = pairs.group_columns(groups)
    assert result.columns.tolist() == ["user_id", "anime_id", *expected]
