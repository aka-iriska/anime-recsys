import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from training.s0_data import cohort
from training.s0_data.sources.shikimori import USER_FIELDS, access, writer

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
    """Сохраняет ID и доступность данных по общей схеме Shikimori."""
    fields = list(USER_FIELDS)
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


def remember(keys: set, key: int | tuple) -> None:
    """Обнаруживает повторы ключей текущей таблицы в обеих частях снимка."""
    if key in keys:
        raise ValueError("Повтор ключа в снимке")
    keys.add(key)


def check_rate(keys: set, row: dict) -> str:
    """Проверяет оценку и уникальность записи и пары пользователь-аниме."""
    if row["target_type"] != "Anime" or not 0 <= int(row["score"]) <= 10:
        raise ValueError("Некорректный тип или оценка")
    if row["status"] not in {"planned", "watching", "rewatching", "completed", "on_hold", "dropped"}:
        raise ValueError("Неизвестный статус просмотра")
    if not row["rate_id"] or not row["anime_id"] or int(row["episodes"]) < 0:
        raise ValueError("Некорректный ID или прогресс просмотра")

    # ID записи и пара пользователь-аниме должны быть уникальны независимо.
    rate_id = int(row["rate_id"])
    pair = int(row["user_id"]), int(row["anime_id"])
    remember(keys, rate_id)
    remember(keys, pair)
    return row["anime_id"]


def check_history(keys: set, row: dict) -> str:
    """Проверяет время и уникальность события, сохраняя повторные действия с одним аниме."""
    timestamp = datetime.fromisoformat(row["event_at"])
    if not row["event_id"] or timestamp.tzinfo is None:
        raise ValueError("У события нет ID или часового пояса")

    event_id = int(row["event_id"])
    remember(keys, event_id)
    return row["anime_id"]


def check_favourite(keys: set, row: dict) -> str | None:
    """Проверяет позицию избранного и выделяет только ссылки на аниме."""
    if not row["category"] or not row["target_id"] or int(row["position"]) < 1:
        raise ValueError("Некорректная запись избранного")
    key = row["user_id"], row["category"], int(row["position"])
    remember(keys, key)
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


def append_rows(keys, table, path, kind, users, catalog, raw):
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
            anime_id = check(keys, row)
        except ValueError as error:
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
    """Объединяет части снимка, удерживая в памяти ключи одной таблицы."""
    name = OUTPUTS[kind]
    keys = set()
    handle, table = writer(output / name, FIELDS[kind])
    with handle:
        # Сохраняем исходную часть и проверяем ссылки на каталог.
        first, missing = append_rows(keys, table, base / name, kind, original, catalog, False)
        if missing:
            raise ValueError(f"Повреждены ссылки на каталог v1 в {name}")

        # Проверяем новые записи также на совпадения с исходной частью.
        source = raw / cohort.TABLES[kind]
        second, skipped = append_rows(keys, table, source, kind, added, catalog, True)
    return first, second, skipped
