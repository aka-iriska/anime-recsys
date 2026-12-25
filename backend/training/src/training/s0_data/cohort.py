import json
from pathlib import Path

from core import config
from training.s0_data.sources.shikimori import access, rows, sha256

TABLES = {"rates": "users_rates.csv", "history": "users_history.csv", "favourites": "user_favourites.csv"}


def new_users(folder: Path, source: Path) -> set[str]:
    """Проверяет исходный список и возвращает только новые уникальные ID."""
    manifest = json.loads((folder / "cohort_manifest.json").read_text(encoding="utf-8"))
    mode = json.loads((folder / "export_mode.json").read_text(encoding="utf-8"))
    if mode.get("new_only") is not True or manifest["source_sha256"] != sha256(source):
        raise ValueError("Режим сбора или контрольная сумма v1 не совпадают")

    original = [row["user_id"] for row in rows(source)]
    users = manifest["user_ids"]
    if manifest["original_users"] != len(original) or users[:len(original)] != original:
        raise ValueError("Состав исходной выборки изменился")
    if len(users) != manifest["target_users"] or len(set(users)) != len(users):
        raise ValueError("Размер выборки не совпадает с манифестом или есть повторы")
    if not all(isinstance(uid, str) and uid.isdecimal() and str(int(uid)) == uid for uid in users):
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


def audit(folder: Path, expected: set[str]) -> dict:
    """Проверяет покрытие выборки и согласованность итоговых таблиц доступа."""
    report = {"expected": len(expected)}
    complete = expected.copy()
    exported = True
    for kind, filename in TABLES.items():
        done, denied = part_status(folder, kind, expected)
        complete &= done
        report[kind] = dict(saved=len(done - denied), unavailable=len(denied), pending=len(expected - done))

        # Парсер записывает итоговые CSV только после обработки всей выборки.
        path = folder / f"{kind}_access.csv"
        if not path.exists() or not (folder / filename).is_file():
            exported = False
            continue
        status = access(path)
        if set(status) != expected or done != expected:
            raise ValueError(f"{kind}: неполный экспорт")
        for uid, row in status.items():
            required = "unavailable" if uid in denied else "available"
            if row["access"] != required:
                raise ValueError(f"{kind}: таблица доступа расходится с ответами")
    report["processed"] = len(complete)
    report["exported"] = exported and complete == expected
    return report


def run() -> None:
    """Показывает прогресс сбора v2 без обращения к API и изменения сырых файлов."""
    folder = config.RAW / "shikimori_v2"
    expected = new_users(folder, config.SOURCE / "users.csv")
    print(json.dumps(audit(folder, expected), indent=2))
