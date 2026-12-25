import csv
import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path

from training.s0_data import cohort
from training.s0_data.sources.shikimori import access, writer

OUTPUTS = {"rates": "user_anime_rates.csv", "history": "user_anime_history.csv", "favourites": "user_favourites.csv"}
RENAMES = {
    "rates": {"id": "rate_id", "target_id": "anime_id"},
    "history": {"id": "event_id", "created_at": "event_at"},
    "favourites": {},
}
FIELDS = {
    "rates": "rate_id user_id anime_id target_type score status rewatches episodes volumes chapters text text_html created_at updated_at".split(),
    "history": "event_id user_id event_at description anime_id".split(),
    "favourites": "user_id category target_id position".split(),
}


def users_from_export(raw: Path, expected: set[str]) -> dict:
    """Объединяет таблицы доступности по ID в стабильном порядке."""
    users = {uid: {"user_id": uid} for uid in sorted(expected, key=int)}
    for kind in OUTPUTS:
        statuses = access(raw / f"{kind}_access.csv")
        for uid, user in users.items():
            user[f"{kind}_access"] = statuses[uid]["access"]
            user[f"{kind}_http_status"] = statuses[uid]["http_status"]
    return users


def write_users(path: Path, original: dict, added: dict) -> None:
    """Сохраняет доступность списков без переноса старого деления на когорты."""
    fields = ["user_id"]
    for kind in OUTPUTS:
        fields.extend([f"{kind}_access", f"{kind}_http_status"])

    handle, table = writer(path, fields)
    with handle:
        for user in (*original.values(), *added.values()):
            record = {field: user[field] for field in fields}
            for kind in OUTPUTS:
                if record[f"{kind}_access"] not in {"available", "unavailable"}:
                    raise ValueError(f"Некорректный доступ к {kind}")
            table.writerow(record)


def records(path: Path, kind: str, raw: bool):
    """Проверяет схему даже для пустого CSV и приводит имена полей к схеме снимка."""
    aliases = RENAMES[kind] if raw else {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        columns = [aliases.get(name, name) for name in header]
        if sorted(columns) != sorted(FIELDS[kind]):
            raise ValueError(f"Неожиданная схема {path}")
        for values in reader:
            yield dict(zip(columns, values, strict=True))


def check_rate(db: sqlite3.Connection, row: dict) -> str:
    """Проверяет оценку и уникальность записи и пары пользователь-аниме."""
    if row["target_type"] != "Anime" or not 0 <= int(row["score"]) <= 10:
        raise ValueError("Некорректный тип или оценка")
    if row["status"] not in {"planned", "watching", "rewatching", "completed", "on_hold", "dropped"}:
        raise ValueError("Неизвестный статус просмотра")
    if not row["rate_id"] or not row["anime_id"] or int(row["episodes"]) < 0:
        raise ValueError("Некорректный ID или прогресс просмотра")
    key = row["rate_id"], row["user_id"], row["anime_id"]
    db.execute("INSERT INTO rates VALUES (?, ?, ?)", key)
    return row["anime_id"]


def check_history(db: sqlite3.Connection, row: dict) -> str:
    """Проверяет время и уникальность события, сохраняя повторные действия с одним аниме."""
    timestamp = datetime.fromisoformat(row["event_at"])
    if not row["event_id"] or timestamp.tzinfo is None:
        raise ValueError("У события нет ID или часового пояса")
    db.execute("INSERT INTO events VALUES (?)", (row["event_id"],))
    return row["anime_id"]


def check_favourite(db: sqlite3.Connection, row: dict) -> str | None:
    """Проверяет позицию избранного и выделяет только ссылки на аниме."""
    if not row["category"] or not row["target_id"] or int(row["position"]) < 1:
        raise ValueError("Некорректная запись избранного")
    key = row["user_id"], row["category"], int(row["position"])
    db.execute("INSERT INTO favourites VALUES (?, ?, ?)", key)
    return row["target_id"] if row["category"] == "animes" else None


CHECKS = {"rates": check_rate, "history": check_history, "favourites": check_favourite}


def check_lengths(raw: Path, kind: str, counts: Counter, users: dict) -> None:
    """Сверяет число строк CSV с сохранёнными ответами парсера по каждому пользователю."""
    for uid, user in users.items():
        if user[f"{kind}_access"] != "available":
            continue
        path = raw / f"{kind}_users" / f"{uid}.json"
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)["data"]
        expected = len(payload)
        if kind == "favourites":
            expected = sum(len(items) for items in payload.values())
        if counts[uid] != expected:
            raise ValueError(f"Число строк {kind} расходится с ответом для {uid}")


def append_rows(db, table, path, kind, users, catalog, raw):
    """Пишет одну часть таблицы и учитывает ссылки за пределами каталога."""
    counts = Counter()
    unknown = Counter()
    check = CHECKS[kind]
    for number, row in enumerate(records(path, kind, raw), start=1):
        uid = row["user_id"]
        if uid not in users or users[uid][f"{kind}_access"] != "available":
            raise ValueError(f"{path.name}, запись {number}: нет доступа для {uid}")

        # Проверяем ключи до исключения неизвестных тайтлов.
        try:
            anime_id = check(db, row)
        except (ValueError, sqlite3.IntegrityError) as error:
            raise ValueError(f"{path.name}, запись {number}: {error}") from error
        counts[uid] += 1
        if anime_id is not None and anime_id not in catalog:
            unknown[anime_id] += 1
            continue
        table.writerow(row)

    # Считаем также строки, которые не попали в снимок.
    if raw:
        check_lengths(path.parent, kind, counts, users)
    return counts.total() - unknown.total(), dict(unknown)


def merge_table(kind, base, raw, output, original, added, catalog):
    """Проверяет уникальность ключей обеих частей на диске и сохраняет границу источников."""
    name = OUTPUTS[kind]
    index = output / "keys.sqlite"
    with closing(sqlite3.connect(index)) as db:
        db.execute("CREATE TABLE rates (id INTEGER PRIMARY KEY, uid INTEGER, anime INTEGER, UNIQUE(uid, anime))")
        db.execute("CREATE TABLE events (id INTEGER PRIMARY KEY)")
        db.execute("CREATE TABLE favourites (uid INTEGER, category TEXT, pos INTEGER, PRIMARY KEY(uid, category, pos))")

        # Сначала сохраняем исходные строки v1, затем новые записи в порядке экспорта.
        handle, table = writer(output / name, FIELDS[kind])
        with handle:
            first, missing = append_rows(db, table, base / name, kind, original, catalog, False)
            if missing:
                raise ValueError(f"Повреждены ссылки на каталог v1 в {name}")
            source = raw / cohort.TABLES[kind]
            second, skipped = append_rows(db, table, source, kind, added, catalog, True)
        db.commit()
    index.unlink()
    return first, second, skipped
