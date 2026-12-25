import json

import pytest

from training.s0_data import cohort, snapshot, snapshot_rows
from training.s0_data.sources.shikimori import rows, sha256


def save(path, text):
    """Пишет тестовый CSV или JSON с фиксированной кодировкой."""
    path.write_text(text, encoding="utf-8")


@pytest.fixture(name="sources")
def make_sources(tmp_path_factory):
    """Создаёт минимальный снимок и экспорт с открытыми и закрытыми данными."""
    tmp_path = tmp_path_factory.mktemp("s")
    base = tmp_path / "v1"
    raw = tmp_path / "raw"
    base.mkdir()
    raw.mkdir()
    fields = "user_id,rates_access,rates_http_status,history_access,history_http_status,favourites_access,favourites_http_status"
    save(base / "users.csv", fields + "\n1,available,200,available,200,available,200\n")
    for name in snapshot.CATALOG:
        save(base / name, "anime_id\n10\n")
    for kind, name in snapshot_rows.OUTPUTS.items():
        header = ",".join(snapshot_rows.FIELDS[kind])
        save(base / name, header + "\n")
    save(base / "user_anime_history.csv", "event_id,user_id,event_at,description,anime_id\n7,1,2025-01-01T10:00:00Z,x,10\n")
    counts = {name: snapshot.count_rows(base / name) for name in snapshot.TABLES}
    save(base / "manifest.json", json.dumps({"tables": counts}))

    # Вторая группа содержит одного нового пользователя.
    manifest = {"user_ids": ["1", "2"], "original_users": 1, "target_users": 2, "source_sha256": sha256(base / "users.csv")}
    save(raw / "cohort_manifest.json", json.dumps(manifest))
    save(raw / "export_mode.json", '{"new_only":true}')
    for kind in cohort.TABLES:
        folder = raw / f"{kind}_users"
        folder.mkdir()
        denied = kind == "favourites"
        status = "unavailable,403" if denied else "available,200"
        save(raw / f"{kind}_access.csv", f"user_id,access,http_status\n2,{status}\n")
        part = "2.unavailable.json" if denied else "2.json"
        save(folder / part, '{"data":[{}]}')

    # Поля соответствуют выгрузке parse_expanded_users.
    header = "id,user_id,target_id,target_type,score,status,rewatches,episodes,volumes,chapters,text,text_html,created_at,updated_at"
    save(raw / "users_rates.csv", header + "\n5,2,10,Anime,0,watching,0,3,0,0,,,,\n")
    save(raw / "users_history.csv", "id,user_id,created_at,description,anime_id\n8,2,2026-01-01T10:00:00Z,x,10\n")
    save(raw / "user_favourites.csv", "user_id,category,target_id,position\n")
    return base, raw, tmp_path / "v2"


def test_reproducible_snapshot(sources):
    """Повторная сборка воспроизводима и сохраняет ключи, статусы и границы источников."""
    base, raw, output = sources
    manifest = snapshot.build(base, raw, output, (1, 1))
    other = snapshot.build(base, raw, output.parent / "other", (1, 1))
    assert manifest == other
    assert len(manifest["output_sha256"]) == 11
    for name, digest in manifest["output_sha256"].items():
        assert sha256(output / name) == digest
    assert manifest["v1_prefix_rows"]["user_anime_history.csv"] == 1
    events = list(rows(output / "user_anime_history.csv"))
    assert [event["event_id"] for event in events] == ["7", "8"]
    users = list(rows(output / "users.csv"))
    assert list(users[0]) == [
        "user_id", "rates_access", "rates_http_status", "history_access",
        "history_http_status", "favourites_access", "favourites_http_status",
    ]
    assert users[1]["favourites_access"] == "unavailable"
    rates = list(rows(output / "user_anime_rates.csv"))
    assert rates[0]["score"] == "0" and rates[0]["episodes"] == "3"
    assert list(rates[0]) == snapshot_rows.FIELDS["rates"]
    with pytest.raises(FileExistsError):
        snapshot.build(base, raw, output, (1, 1))


@pytest.mark.parametrize("old,new", [
    ("8,2,", "7,2,"),
    ("8,2,", "8,1,"),
    ("description", "invalid"),
    ("Anime,0", "Anime,11"),
    ("5,2,10,Anime,0,watching,0,3,0,0,,,,\n", ""),
])
def test_bad_export_never_published(sources, old, new):
    """Дубль, чужой пользователь, смена схемы, плохая оценка и обрыв экспорта блокируют сборку."""
    base, raw, output = sources
    for name in cohort.TABLES.values():
        path = raw / name
        text = path.read_text(encoding="utf-8")
        save(path, text.replace(old, new))
    with pytest.raises(ValueError):
        snapshot.build(base, raw, output, (1, 1))
    assert not output.exists()


def test_unknown_anime_reported(sources):
    """Событие отсутствующего тайтла попадает в отчёт о пропусках."""
    base, raw, output = sources
    path = raw / "users_history.csv"
    text = path.read_text(encoding="utf-8")
    save(path, text.replace(",x,10", ",x,99"))
    result = snapshot.build(base, raw, output, (1, 1))
    assert result["skipped_by_anime_id"]["user_anime_history.csv"] == {"99": 1}
    assert result["tables"]["user_anime_history.csv"] == 1
