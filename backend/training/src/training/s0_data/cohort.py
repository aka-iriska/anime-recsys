import json
from pathlib import Path

from core import config
from training.s0_data.sources.shikimori import access, rows, sha256

TABLES = {"rates": "users_rates.csv", "history": "users_history.csv", "favourites": "user_favourites.csv"}


def valid_user_id(uid: object) -> bool:
    """Проверяет десятичную запись ID без ведущих нулей."""
    if not isinstance(uid, str) or not uid.isdecimal():
        return False
    value = int(uid)
    return str(value) == uid


def new_users(folder: Path, source: Path) -> set[str]:
    """Проверяет исходный список и возвращает только новые уникальные ID."""
    # Сверяем источник и режим текущей выгрузки.
    manifest_path = folder / "cohort_manifest.json"
    mode_path = folder / "export_mode.json"
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    with mode_path.open(encoding="utf-8") as handle:
        mode = json.load(handle)
    if mode.get("new_only") is not True or manifest["source_sha256"] != sha256(source):
        raise ValueError("Режим сбора или контрольная сумма v1 не совпадают")

    # Исходные пользователи должны идти в начале списка без перестановок.
    original = [row["user_id"] for row in rows(source)]
    users = manifest["user_ids"]
    if manifest["original_users"] != len(original) or users[:len(original)] != original:
        raise ValueError("Состав исходной выборки изменился")

    # Проверяем размер и уникальность выборки до выделения новых пользователей.
    unique_users = set(users)
    size = len(users)
    if size != manifest["target_users"] or len(unique_users) != size:
        raise ValueError("Размер выборки не совпадает с манифестом или есть повторы")
    if not all(valid_user_id(uid) for uid in users):
        raise ValueError("Некорректный ID пользователя")
    return set(users[len(original):])


def part_status(folder: Path, kind: str, expected: set[str]):
    """Считает атомарно сохранённые ответы и отдельные маркеры недоступности."""
    directory = folder / f"{kind}_users"
    parts = {path.stem for path in directory.glob("*.json")}
    denied = {name.removesuffix(".unavailable") for name in parts if name.endswith(".unavailable")}
    saved = {name for name in parts if not name.endswith(".unavailable")}
    done = saved | denied
    if saved & denied or not done <= expected:
        raise ValueError(f"{kind}: конфликт ответов или посторонние ID")
    return done, denied


def check_export(path: Path, expected: set[str], done: set[str], denied: set[str]) -> None:
    """Сверяет таблицу доступа с выборкой и маркерами парсера.

    :param path: Путь к итоговой таблице доступа.
    :param expected: Все пользователи выборки.
    :param done: Пользователи, обработанные парсером.
    :param denied: Пользователи с закрытыми данными.
    """
    # Итоговая таблица должна покрывать всю выборку.
    status = access(path)
    kind = path.stem.removesuffix("_access")
    if set(status) != expected or done != expected:
        raise ValueError(f"{kind}: неполный экспорт")

    # Для каждого пользователя сверяем значение с маркером недоступности.
    for uid, row in status.items():
        required = "unavailable" if uid in denied else "available"
        if row["access"] != required:
            raise ValueError(f"{kind}: таблица доступа расходится с ответами")


def audit(folder: Path, expected: set[str]) -> dict:
    """Проверяет покрытие выборки и согласованность итоговых таблиц доступа."""
    report = {"expected": len(expected)}
    complete = expected.copy()
    exported = True
    for kind, filename in TABLES.items():
        done, denied = part_status(folder, kind, expected)
        complete &= done
        saved = done - denied
        pending = expected - done
        report[kind] = {"saved": len(saved), "unavailable": len(denied), "pending": len(pending)}

        # Парсер записывает итоговые CSV только после обработки всей выборки.
        path = folder / f"{kind}_access.csv"
        if not path.exists() or not (folder / filename).is_file():
            exported = False
            continue
        check_export(path, expected, done, denied)

    report["processed"] = len(complete)
    report["exported"] = exported and complete == expected
    return report


def run() -> None:
    """Показывает прогресс сбора v2 без обращения к API и изменения сырых файлов."""
    folder = config.RAW / "shikimori_v2"
    expected = new_users(folder, config.SOURCE / "users.csv")
    report = audit(folder, expected)
    summary = json.dumps(report, indent=2)
    print(summary)
