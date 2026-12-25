from pathlib import Path

import pandas as pd
import pytest

from training.s0_data.sources import mramazan


def test_mapping_uses_mal_url() -> None:
    """Внешний ID не используется как локальный, несовпадения сохраняются."""
    external = pd.DataFrame({
        "animeID": [2, 3],
        "mal_url": ["https://myanimelist.net/anime/1535", "https://myanimelist.net/anime/4"],
    })
    local = pd.DataFrame({"anime_id": [7], "mal_id": [1535]})

    mapping = mramazan.catalog_mapping(external, local)
    assert mapping.anime_id.iloc[0] == 7
    assert pd.isna(mapping.anime_id.iloc[1])

    # Две внешние записи одной страницы создают неоднозначность.
    external.loc[1, "mal_url"] = external.loc[0, "mal_url"]
    with pytest.raises(ValueError, match="Повтор внешнего"):
        mramazan.catalog_mapping(external, local)


def test_duplicates_across_chunks(tmp_path: Path) -> None:
    """Повтор на границе блоков считается, ноль остаётся отдельной оценкой."""
    path = tmp_path / "ratings.csv"
    path.write_text("userID,animeID,rating\n1,2,0\n1,3,7\n1,3,8\n2,3,10\n")
    mapping = pd.DataFrame({"animeID": [2, 3], "anime_id": [7, None]})

    # Один и тот же список растянут на три чтения.
    blocks = mramazan.user_blocks(path, size=1)
    counts = mramazan.audit_ratings(blocks, mapping)
    assert counts["rows"] == 4
    assert counts["users"] == 2
    assert counts["duplicate_rows"] == 1
    assert counts["rating_counts"][0] == 1
    assert counts["matched_users"] == counts["matched_rows"] == 1


@pytest.mark.parametrize("record", ["1,2,11", "1,2,-1", "1,3,7", "1,2,", "0,2,7", "1,2,7.5"])
def test_reject_invalid_ratings(tmp_path: Path, record: str) -> None:
    """Неверные ID, пропуски и некорректные оценки останавливают аудит."""
    path = tmp_path / "ratings.csv"
    path.write_text(f"userID,animeID,rating\n{record}\n")
    mapping = pd.DataFrame({"animeID": [2], "anime_id": [7]})

    blocks = mramazan.user_blocks(path)
    with pytest.raises(ValueError):
        mramazan.audit_ratings(blocks, mapping)


def test_unsorted_chunks(tmp_path: Path) -> None:
    """Повтор после другого пользователя учитывается даже при несортированном входе."""
    path = tmp_path / "ratings.csv"
    path.write_text("userID,animeID,rating\n2,2,7\n1,2,8\n2,2,9\n")
    mapping = pd.DataFrame({"animeID": [2], "anime_id": [7]})

    blocks = mramazan.user_blocks(path, size=1)
    counts = mramazan.audit_ratings(blocks, mapping)
    assert counts["users"] == counts["matched_users"] == 2
    assert counts["duplicate_rows"] == 1


def test_split_pairs() -> None:
    """Результат разрешения повторов не зависит от порядка входных строк."""
    block = pd.DataFrame({
        "userID": [1, 1, 1, 1, 1, 2, 2, 2, 2],
        "animeID": [5, 5, 5, 6, 6, 5, 5, 5, 5],
        "rating": [0, 8, 8, 0, 0, 6, 9, 0, 9],
    })

    # У второго пользователя обе явные оценки остаются в отдельной таблице.
    for rows in (block, block.iloc[::-1]):
        clean, disputed = mramazan.split_pairs(rows)
        assert sorted(clean.values.tolist()) == [[1, 5, 8], [1, 6, 0]]
        assert sorted(disputed.values.tolist()) == [[2, 5, 6], [2, 5, 9]]
