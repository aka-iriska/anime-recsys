from __future__ import annotations

import json
import logging
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from core import config, logs
from core.settings import PROTOCOL
from core.validation import require

ARCHIVE_DIR = config.RAW / "mal_svanoo_2022-03-27"  # ZIP с Kaggle (svanoo/myanimelist-dataset, версия 2), не меняется
OUTPUT = config.PROCESSED / "mal_v1"  # выборка пользователей без ссылок на профили
N_USERS = 50_000  # сколько пользователей MAL берём (решено 8.12.2026)
CHUNK_ROWS = 2_000_000  # строк за раз при чтении частей user_anime
SEP = "\t"  # файлы архива разделены табуляцией, а не запятой

USER_COLUMNS = ["user_id", "num_completed", "num_dropped", "mean_score"]  # без user_url
RATE_COLUMNS = ["user_id", "anime_id", "score", "status", "progress", "favorite", "last_interaction_date"]
STATUS_TO_SHIKIMORI = {"plan_to_watch": "planned"}  # остальные статусы называются так же
ANIME_COLUMNS = ["anime_id", "title", "type", "source_type", "num_episodes", "status", "start_date", "end_date",
                 "studios", "genres", "score", "members_count"]

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


def find_archive(folder: Path) -> Path:
    """Единственный ZIP-архив в папке.

    :param folder: Папка, куда положен архив с Kaggle.
    :returns: Путь к архиву; ValueError, если архивов нет или их несколько.
    """
    archives = sorted(folder.glob("*.zip"))
    require(len(archives) == 1, f"Expected exactly one .zip in {folder}, found {len(archives)}")
    return archives[0]


def members(archive: zipfile.ZipFile) -> dict[str, str]:
    """Файлы архива по короткому имени: архив может хранить их во вложенной папке.

    :param archive: Открытый ZIP.
    :returns: {имя файла: путь внутри архива}.
    """
    result = {}
    for name in archive.namelist():
        short = PurePosixPath(name).name
        if short:
            result[short] = name
    return result


def rate_parts(names: dict[str, str]) -> list[str]:
    """Пути частей user_anime*.csv внутри архива по порядку.

    :param names: Результат members.
    :returns: Список путей; ValueError, если частей нет.
    """
    parts = [path for short, path in sorted(names.items()) if short.startswith("user_anime") and short.endswith(".csv")]
    require(len(parts) > 0, "No user_anime*.csv parts in the archive")
    return parts


def sample_users(users: pd.DataFrame, n_users: int, seed: int) -> pd.DataFrame:
    """Случайные n_users пользователей с не меньше чем PROTOCOL.min_positives_per_user досмотренными.

    :param users: Таблица user.csv (USER_COLUMNS).
    :param n_users: Сколько взять (меньше, если подходящих меньше).
    :param seed: Зерно случайности.
    :returns: Выбранные строки, отсортированные по исходному user_id, с колонкой mal_user_id 0..n-1.
    """
    # подходящие: достаточно досмотренного, чтобы было что прятать и на чём учить
    eligible = users[users["num_completed"] >= PROTOCOL.min_positives_per_user]
    eligible = eligible.drop_duplicates("user_id").sort_values("user_id")

    # случайная выборка без возвращения
    rng = np.random.default_rng(seed)
    n_taken = min(n_users, len(eligible))
    chosen = rng.choice(len(eligible), size=n_taken, replace=False)
    sample = eligible.iloc[np.sort(chosen)].copy()

    # новый номер вместо исходного id: в выходных файлах исходного id нет
    sample["mal_user_id"] = np.arange(len(sample))
    return sample


def read_users(archive: zipfile.ZipFile, names: dict[str, str]) -> pd.DataFrame:
    """Читает user.csv без ссылок на профили.

    :param archive: Открытый ZIP.
    :param names: Результат members.
    :returns: DataFrame с USER_COLUMNS.
    """
    with archive.open(names["user.csv"]) as handle:
        return pd.read_csv(handle, sep=SEP, usecols=USER_COLUMNS)


def read_anime(archive: zipfile.ZipFile, names: dict[str, str]) -> pd.DataFrame:
    """Читает anime.csv: только колонки, нужные для сопоставления с каталогом и аудита.

    :param archive: Открытый ZIP.
    :param names: Результат members.
    :returns: DataFrame с ANIME_COLUMNS.
    """
    with archive.open(names["anime.csv"]) as handle:
        return pd.read_csv(handle, sep=SEP, usecols=ANIME_COLUMNS)


def filter_part(archive: zipfile.ZipFile, path: str, id_map: pd.Series) -> pd.DataFrame:
    """Строки одной части user_anime, принадлежащие выбранным пользователям.

    Пользователь может быть в нескольких частях: части - это выгрузка BigQuery, а не разбиение
    по пользователям. Часть читается потоком по CHUNK_ROWS строк, в памяти - только отобранное.

    :param archive: Открытый ZIP.
    :param path: Путь части внутри архива.
    :param id_map: Series: индекс - исходный user_id, значение - mal_user_id.
    :returns: DataFrame с RATE_COLUMNS, где user_id заменён на mal_user_id.
    """
    frames = []
    with archive.open(path) as handle:
        for chunk in pd.read_csv(handle, sep=SEP, usecols=RATE_COLUMNS, chunksize=CHUNK_ROWS):
            # только выбранные пользователи, их id - новые номера
            chosen = chunk[chunk["user_id"].isin(id_map.index)].copy()
            chosen["user_id"] = chosen["user_id"].map(id_map)
            frames.append(chosen)
    return pd.concat(frames, ignore_index=True)


def collect_rates(archive: zipfile.ZipFile, parts: list[str], id_map: pd.Series) -> pd.DataFrame:
    """Строки всех частей для выбранных пользователей.

    :param archive: Открытый ZIP.
    :param parts: Результат rate_parts.
    :param id_map: Series: исходный user_id → mal_user_id.
    :returns: DataFrame с RATE_COLUMNS, отсортированный по user_id, anime_id.
    """
    frames = []
    for number, path in enumerate(parts, start=1):
        part = filter_part(archive, path, id_map)
        frames.append(part)
        part_size = len(part)
        selected = logs.num(part_size)
        logger.info("часть %d из %d: отобрано строк %s", number, len(parts), selected)
    rates = pd.concat(frames, ignore_index=True)
    return rates.sort_values(["user_id", "anime_id"], ignore_index=True)


def summary(users: pd.DataFrame, rates: pd.DataFrame, anime: pd.DataFrame) -> dict:
    """Сводка выборки для manifest.json и печати.

    :param users: Выбранные пользователи.
    :param rates: Их записи.
    :param anime: Таблица аниме.
    :returns: Словарь с числами.
    """
    status_counts = rates["status"].value_counts()
    duplicates = rates.duplicated(["user_id", "anime_id"]).sum()
    rated = rates["score"] > 0
    rated_count = rated.sum()
    return {
        "users": len(users),
        "users_with_rows": int(rates["user_id"].nunique()),
        "rows": len(rates),
        "rows_with_score": int(rated_count),
        "duplicate_user_anime_pairs": int(duplicates),
        "anime_in_rates": int(rates["anime_id"].nunique()),
        "anime_rows": len(anime),
        "status_counts": {str(key): int(value) for key, value in status_counts.items()},
    }


def write_outputs(users: pd.DataFrame, rates: pd.DataFrame, anime: pd.DataFrame, archive_path: Path,
                  parts: list[str], stats: dict) -> None:
    """Записывает users.csv, user_anime_rates.csv, anime.csv и manifest.json в OUTPUT.

    :param users: Выбранные пользователи (без исходного user_id).
    :param rates: Их записи.
    :param anime: Таблица аниме.
    :param archive_path: Путь к исходному архиву.
    :param parts: Прочитанные части.
    :param stats: Результат summary.
    """
    OUTPUT.mkdir(parents=True)
    users.to_csv(OUTPUT / "users.csv", index=False)
    rates.to_csv(OUTPUT / "user_anime_rates.csv", index=False)
    anime.to_csv(OUTPUT / "anime.csv", index=False)
    manifest = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "kaggle svanoo/myanimelist-dataset v2 (CC0), snapshot 2022-03-27",
        "archive": archive_path.name,
        "archive_bytes": archive_path.stat().st_size,
        "parts": len(parts),
        "n_users_requested": N_USERS,
        "min_completed": PROTOCOL.min_positives_per_user,
        "seed": PROTOCOL.seed,
        "summary": stats,
    }
    with (OUTPUT / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def build(archive_path: Path) -> dict:
    """Выборка N_USERS пользователей MAL из архива: пользователи, их записи и аниме.

    Стоимость: один проход по всем частям архива (около 14 ГБ CSV), в памяти - только
    отобранные строки (около 10 млн при 50 тысячах пользователей).

    :param archive_path: Путь к ZIP с Kaggle.
    :returns: Результат summary.
    """
    with zipfile.ZipFile(archive_path) as archive:
        names = members(archive)
        parts = rate_parts(names)

        # пользователи: выборка и замена id на новые номера
        all_users = read_users(archive, names)
        sample = sample_users(all_users, N_USERS, PROTOCOL.seed)
        id_map = sample.set_index("user_id")["mal_user_id"]
        total = logs.num(all_users.shape[0])
        selected = logs.num(sample.shape[0])
        logger.info("пользователей MAL: %s, подходящих выбрано: %s", total, selected)

        # записи выбранных пользователей и таблица аниме
        rates = collect_rates(archive, parts, id_map)
        anime = read_anime(archive, names)

    users = sample.drop(columns=["user_id"]).rename(columns={"mal_user_id": "user_id"})
    users = users[["user_id"] + [column for column in USER_COLUMNS if column != "user_id"]]
    stats = summary(users, rates, anime)
    write_outputs(users, rates, anime, archive_path, parts, stats)
    return stats


def shared_schema(rates: pd.DataFrame, user_offset: int) -> pd.DataFrame:
    """Записи MAL в схеме таблиц Shikimori: user_id, anime_id, score, status, episodes.

    :param rates: user_anime_rates.csv из OUTPUT.
    :param user_offset: Сдвиг user_id, чтобы не пересечься с id Shikimori.
    :returns: Новый DataFrame; статусы переименованы по STATUS_TO_SHIKIMORI.
    """
    status = rates["status"].replace(STATUS_TO_SHIKIMORI)
    scores = rates["score"].fillna(0)
    scores = scores.astype(int)
    return pd.DataFrame({
        "user_id": rates["user_id"] + user_offset,
        "anime_id": rates["anime_id"],
        "score": scores,
        "status": status,
        "episodes": rates["progress"],
    })


def build_dataset() -> None:
    """Собирает OUTPUT из архива в ARCHIVE_DIR (не перезаписывает)."""
    if OUTPUT.exists():
        raise FileExistsError(f"Output already exists; nothing was overwritten: {OUTPUT}")
    archive_path = find_archive(ARCHIVE_DIR)
    stats = build(archive_path)
    report = json.dumps(stats, ensure_ascii=False, indent=2)
    print(report)
    print(f"Built {OUTPUT}")
