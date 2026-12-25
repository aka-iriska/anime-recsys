import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from core import config
from training.s0_data import cohort, snapshot_rows
from training.s0_data.sources.shikimori import access, count_rows, rows, sha256

CATALOG = (
    "anime.csv", "genres.csv", "studios.csv", "anime_genres.csv", "anime_studios.csv",
    "anime_relations.csv", "anime_chronology.csv",
)
TABLES = (*CATALOG, "users.csv", *snapshot_rows.OUTPUTS.values())


def fingerprints(base: Path, raw: Path) -> dict[str, str]:
    """Фиксирует версии входов по относительным путям и содержимому."""
    sources = [base / name for name in (*TABLES, "manifest.json")]
    sources.extend([raw / "cohort_manifest.json", raw / "export_mode.json"])
    for kind, name in cohort.TABLES.items():
        sources.extend([raw / name, raw / f"{kind}_access.csv"])
    return {f"{path.parent.parent.name}/{path.parent.name}/{path.name}": sha256(path) for path in sources}


def copy_catalog(base: Path, output: Path, counts: dict) -> set[str]:
    """Сохраняет каталог v1 и проверяет размеры таблиц и уникальность аниме."""
    for name in CATALOG:
        source = base / name
        counts[name] = count_rows(source)
        shutil.copyfile(source, output / name)

    anime_ids = {row["anime_id"] for row in rows(output / "anime.csv")}
    if not anime_ids or "" in anime_ids or len(anime_ids) != counts["anime.csv"]:
        raise ValueError("Пустой каталог, пропуск или дубль anime_id")
    return anime_ids


def assemble(base: Path, raw: Path, output: Path, expected: set[str]) -> dict:
    """Собирает таблицы и записывает число первых строк из v1 для каждой таблицы."""
    original = access(base / "users.csv")
    added = snapshot_rows.users_from_export(raw, expected)
    snapshot_rows.write_users(output / "users.csv", original, added)
    boundaries = {"users.csv": len(original)}
    catalog = copy_catalog(base, output, boundaries)

    # Считаем каждый источник отдельно до проверки манифеста исходной версии.
    counts = dict(boundaries)
    counts["users.csv"] += len(added)
    skipped = {}
    for kind, name in snapshot_rows.OUTPUTS.items():
        first, second, unknown = snapshot_rows.merge_table(kind, base, raw, output, original, added, catalog)
        boundaries[name] = first
        counts[name] = first + second
        skipped[name] = unknown

    # Оборванная таблица v1 не должна стать основой новой версии.
    with (base / "manifest.json").open(encoding="utf-8") as handle:
        previous = json.load(handle)
    if previous["tables"] != boundaries:
        raise ValueError("Состав или размеры таблиц расходятся с манифестом v1")
    return {"tables": counts, "v1_prefix_rows": boundaries, "skipped_by_anime_id": skipped}


def build(base: Path, raw: Path, destination: Path, sizes: tuple[int, int]) -> dict:
    """Публикует полный снимок одним переименованием после проверки обоих источников.

    :param base: Нормализованный снимок v1.
    :param raw: Завершённый экспорт только новых пользователей.
    :param destination: Новый каталог снимка v2.
    :param sizes: Ожидаемые размеры исходной и добавленной групп.
    :returns: Манифест версии.
    """
    if destination.exists():
        raise FileExistsError(f"Снимок уже существует: {destination}")

    # Проверяем режим экспорта и соответствие исходного списка манифесту.
    users = base / "users.csv"
    expected = cohort.new_users(raw, users)
    if (count_rows(users), len(expected)) != sizes:
        raise ValueError("Размеры групп не соответствуют плану E27")
    report = cohort.audit(raw, expected)
    if not report["exported"]:
        raise ValueError("Экспорт ещё не готов. Проверьте uv run python -m training.main collection")

    # Временный каталог на том же диске исключает публикацию частичной версии.
    inputs = fingerprints(base, raw)
    with TemporaryDirectory(dir=destination.parent) as temp:
        output = Path(temp) / "snapshot"
        output.mkdir()
        manifest = assemble(base, raw, output, expected)
        if inputs != fingerprints(base, raw):
            raise ValueError("Во время сборки изменились входные файлы")

        # Манифест детерминирован для одних и тех же входных CSV и параметров.
        manifest.update({
            "schema_version": 2,
            "dataset": "shikimori_v2",
            "source_sha256": inputs,
            "output_sha256": {name: sha256(output / name) for name in TABLES},
            "collection": report,
            "user_sources": [f"{kind}_access.csv" for kind in cohort.TABLES],
            "new_sources": {name: cohort.TABLES[kind] for kind, name in snapshot_rows.OUTPUTS.items()},
        })
        content = json.dumps(manifest, indent=2, sort_keys=True)
        (output / "manifest.json").write_text(content + "\n", encoding="utf-8", newline="\n")
        output.rename(destination)
    return manifest


def run() -> None:
    """Собирает версию E27 без переключения источника обучения."""
    base = config.PROCESSED / "shikimori_v1"
    raw = config.RAW / "shikimori_v2"
    destination = config.PROCESSED / "shikimori_v2"
    try:
        manifest = build(base, raw, destination, (2000, 8000))
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    summary = json.dumps(manifest["tables"], indent=2)
    print(summary)
    print(f"Снимок сохранён в {destination}")
