import zipfile

import pandas as pd

from training.s0_data.sources import mal

ANIME_ROW = {"anime_id": 1, "title": "A", "type": "TV", "source_type": "Manga", "num_episodes": 12,
             "status": "Finished Airing", "start_date": "2020-01-01", "end_date": "2020-03-01",
             "studios": "['S']", "genres": "['Action']", "score": 8.0, "members_count": 10}


def rate(user_id, anime_id, score=0, status="completed"):
    """Одна строка части user_anime."""
    return {"user_id": user_id, "anime_id": anime_id, "favorite": 0, "review_id": None, "score": score,
            "status": status, "progress": 12, "last_interaction_date": "2021-05-01 10:00:00"}


def make_archive(path):
    """Архив как на Kaggle: табуляция, файлы во вложенной папке, пользователь u1 - в двух частях."""
    users = pd.DataFrame({
        "user_id": ["u1", "u2", "u3"],
        "user_url": ["https://example/u1", "https://example/u2", "https://example/u3"],
        "num_completed": [6, 7, 1],
        "num_dropped": [0, 1, 0],
        "mean_score": [8.0, 7.0, 0.0],
    })
    part_a = pd.DataFrame([rate("u1", 1, 9), rate("u2", 1), rate("u3", 1)])
    part_b = pd.DataFrame([rate("u1", 2, 5, "dropped")])
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data/user.csv", users.to_csv(index=False, sep="	"))
        archive.writestr("data/anime.csv", pd.DataFrame([ANIME_ROW]).to_csv(index=False, sep="	"))
        archive.writestr("data/user_anime000000000000.csv", part_a.to_csv(index=False, sep="	"))
        archive.writestr("data/user_anime000000000001.csv", part_b.to_csv(index=False, sep="	"))


def test_build_collects_sampled_users_across_parts(tmp_path, monkeypatch):
    """Берутся только пользователи с >= 5 досмотренными, их строки из всех частей, без исходных id и ссылок."""
    archive_path = tmp_path / "archive.zip"
    make_archive(archive_path)
    monkeypatch.setattr(mal, "OUTPUT", tmp_path / "mal_v1")

    stats = mal.build(archive_path)

    users = pd.read_csv(tmp_path / "mal_v1" / "users.csv")
    rates = pd.read_csv(tmp_path / "mal_v1" / "user_anime_rates.csv")
    assert stats["users"] == 2
    assert "user_url" not in users.columns
    assert sorted(users["user_id"]) == [0, 1]
    assert len(rates) == 3
    assert not rates["user_id"].astype(str).str.startswith("u").any()

    # у u1 (новый номер 0) обе записи из разных частей
    first = rates[rates["user_id"] == 0]
    assert sorted(first["anime_id"]) == [1, 2]
