import csv
import subprocess
from pathlib import Path

from core import config

KEYS = {
    "anime": ("anime_id",),
    "anime_chronology": ("seed_anime_id", "position"),
    "anime_genres": ("anime_id", "genre_id"),
    "anime_relations": ("anime_id", "target_type", "target_id", "relation_kind"),
    "anime_studios": ("anime_id", "studio_id"),
    "genres": ("genre_id",),
    "studios": ("studio_id",),
    "user_anime_history": ("event_id",),
    "user_anime_rates": ("user_id", "anime_id"),
    "user_favourites": ("user_id", "category", "target_id"),
    "users": ("user_id",),
}

PSQL = [
    "docker", "compose", "-f", "compose.tracking.yml", "exec", "-T", "postgres",
    "psql", "-X", "-U", "dataset_loader", "-d", "shikimori", "-v", "ON_ERROR_STOP=1", "-1",
]


def identifier(name: str) -> str:
    """Экранирует имя PostgreSQL и запрещает усечение длинных имён."""
    if not name or len(name.encode("utf-8")) > 63 or "\x00" in name:
        raise ValueError(f"Недопустимое имя PostgreSQL: {name!r}")

    escaped = name.replace('"', '""')
    return f'"{escaped}"'


def csv_files(dataset: str | None) -> list[Path]:
    """По умолчанию выбирает последний объединённый снимок Shikimori."""
    roots = [config.RAW.resolve(), config.PROCESSED.resolve()]
    if not dataset:
        version = "shikimori_v2" if (roots[1] / "shikimori_v2").is_dir() else "shikimori_v1"
        dataset = f"processed/{version}"

    # Сырые выгрузки сначала проходят нормализацию.
    folder = (config.DATA / dataset).resolve()
    if not any(folder.is_relative_to(root) for root in roots):
        raise ValueError("Разрешены только каталоги raw и processed")
    if folder == roots[0] or folder.name.startswith("shikimori") and folder.parent != roots[1]:
        raise ValueError("Выберите обработанный снимок Shikimori или отдельный внешний источник")

    # Исключаем символьные ссылки на файлы за пределами выбранного каталога.
    files = [
        path for path in folder.glob("*.csv")
        if path.is_file() and path.resolve().is_relative_to(folder)
    ]
    if not files:
        raise ValueError("CSV для загрузки не найдены")

    return sorted(files)


def columns(path: Path) -> list[str]:
    """Читает заголовок без загрузки данных и сохраняет регистр имён колонок."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream, strict=True), [])

    if not header or len(header) != len(set(header)):
        raise ValueError(f"Пустой или повторяющийся заголовок в {path}")

    return [identifier(name) for name in header]


def conflict_action(name: str, fields: list[str], keys: list[str]) -> str:
    """Обновляет изменившиеся строки и защищает оценки от устаревших выгрузок."""
    mutable = [field for field in fields if field not in keys]
    if not mutable or name == "user_anime_history":
        return "DO NOTHING"

    # Сравниваем даты с учётом часового пояса источника.
    if name == "user_anime_rates":
        condition = "dest.updated_at IS NULL OR EXCLUDED.updated_at::timestamptz > dest.updated_at::timestamptz"
    else:
        condition = "dest.* IS DISTINCT FROM EXCLUDED.*"

    assignments = ", ".join(f"{field} = EXCLUDED.{field}" for field in mutable)
    return f"DO UPDATE SET {assignments} WHERE {condition}"


def upsert_statements(path: Path) -> list[str]:
    """Переносит нормализованные строки в общую таблицу по естественному ключу."""
    name = path.stem
    header = columns(path)
    keys = [identifier(key) for key in KEYS[name]]
    fields = [field for field in header if field != '"cohort"']
    if not set(keys).issubset(fields):
        raise ValueError(f"Отсутствует ключ {keys} в {path}")

    # Временная таблица принимает старый заголовок CSV целиком.
    staging = ", ".join(f"{field} text" for field in header)
    definitions = ", ".join(f"{field} text" for field in fields)
    table = "public." + identifier(name)

    # PostgreSQL проверяет уникальность при переносе из временной таблицы.
    selected = ", ".join(fields)
    primary = ", ".join(keys)
    action = conflict_action(name, fields, keys)
    return [
        f"CREATE TABLE IF NOT EXISTS {table} ({definitions}, PRIMARY KEY ({primary}))",
        f"CREATE TEMP TABLE incoming ({staging}) ON COMMIT DROP",
        "COPY incoming FROM STDIN WITH (FORMAT csv, HEADER MATCH, ENCODING 'UTF8')",
        f"INSERT INTO {table} AS dest ({selected}) SELECT {selected} FROM incoming "
        f"ON CONFLICT ({primary}) {action}",
    ]


def external_statements(path: Path) -> list[str]:
    """Заменяет отдельно выбранную таблицу внешнего источника."""
    relative = path.parent.relative_to(config.DATA.resolve())
    schema = identifier("csv_" + "__".join(relative.parts))
    name = identifier(path.stem)
    table = f"{schema}.{name}"

    # В слое загрузки сохраняем исходный текст, включая ID с ведущими нулями.
    fields = columns(path)
    definitions = ", ".join(f"{field} text" for field in fields)
    return [
        f"CREATE SCHEMA IF NOT EXISTS {schema}",
        f"CREATE TABLE IF NOT EXISTS {table} ({definitions})",
        f"TRUNCATE TABLE {table}",
        f"COPY {table} FROM STDIN WITH (FORMAT csv, HEADER MATCH, ENCODING 'UTF8')",
    ]


def copy_command(path: Path) -> list[str]:
    """Готовит одну транзакцию на файл с откатом при ошибке."""
    if path.parent.name.startswith("shikimori"):
        if path.stem not in KEYS:
            raise ValueError(f"Неизвестная таблица Shikimori: {path}")
        statements = upsert_statements(path)
    else:
        statements = external_statements(path)

    # Каждый SQL-запрос передаётся отдельно, стандартный ввод занят только CSV.
    command = PSQL.copy()
    for statement in statements:
        command.extend(["-c", statement])
    return command


def run(dataset: str | None = None) -> None:
    """Загружает выбранные таблицы через psql внутри контейнера PostgreSQL.

    :param dataset: Папка относительно data, по умолчанию объединённый снимок Shikimori.
    """
    files = csv_files(dataset)
    commands = [(path, copy_command(path)) for path in files]

    # Поток передаётся без shell и без промежуточного SQL-файла.
    for path, command in commands:
        print(f"PostgreSQL: {path}", flush=True)
        with path.open("rb") as stream:
            subprocess.run(command, cwd=config.BACKEND, stdin=stream, check=True)
