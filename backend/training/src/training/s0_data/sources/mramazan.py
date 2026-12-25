import json
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from core import config
from core.validation import require
from training.s0_data.sources.shikimori import sha256

REVISION = "6d0f78003440a90ca9a417389f13c47387f0c942"
CHECKSUMS = {
    "animes.csv": "5bec78930e6e7633156046338947954c7e619d9615116bec13d9fc4e04221175",
    "ratings.csv": "2ee00f83262cd4cdb2d4a0f1661545307ccc956b01314df0d5e5232433339e68",
}
CHUNK_SIZE = 1_000_000
PARTITIONS = 32


def catalog_mapping(external: pd.DataFrame, local: pd.DataFrame) -> pd.DataFrame:
    """Сопоставляет тайтлы через MAL ID, сохраняя несовпавшие строки для аудита.

    :param external: Каталог mramazan с animeID и mal_url.
    :param local: Каталог Shikimori с anime_id и mal_id.
    :returns: Таблица внешнего ID, MAL ID и локального ID, если он найден.
    """
    # Внешний animeID не совпадает с номером страницы MyAnimeList.
    require(external.animeID.is_unique, "Повтор animeID")
    positive_ids = external.animeID.gt(0)
    require(positive_ids.all(), "Некорректный animeID")
    pattern = r"^https://myanimelist\.net/anime/([1-9]\d*)(?:/.*)?$"
    ids = external.mal_url.str.extract(pattern, expand=False)
    missing_ids = ids.isna()
    require(not missing_ids.any(), "Не удалось извлечь MAL ID")

    # Не допускаем неоднозначных связей или размножения строк при объединении.
    links = external[["animeID"]].copy()
    links["mal_id"] = ids.astype("int64")
    require(links.mal_id.is_unique, "Повтор внешнего MAL ID")
    require(local.anime_id.is_unique, "Повтор anime_id Shikimori")
    known = local.dropna(subset=["mal_id"])
    require(known.mal_id.is_unique, "Повтор MAL ID Shikimori")
    result = links.merge(known, on="mal_id", how="left", validate="one_to_one")
    result["anime_id"] = result.anime_id.astype("Int64")
    return result


def partition_ratings(chunk: pd.DataFrame, root: Path) -> None:
    """Дописывает оценки в части по остатку от деления ID пользователя.

    :param chunk: Блок строк из ratings.csv с целочисленными полями.
    :param root: Временный каталог частей.
    """
    # Одинаковые ID должны попадать в одну часть независимо от порядка строк.
    positive_ids = chunk.userID.gt(0)
    require(positive_ids.all(), "Некорректный userID")
    buckets = chunk.userID % PARTITIONS

    # Пишем целочисленные строки подряд без повторной сериализации в CSV.
    for index, rows in chunk.groupby(buckets, sort=False):
        target = root / str(index)
        matrix = np.ascontiguousarray(rows)
        with target.open("ab") as stream:
            matrix.tofile(stream)


def user_blocks(path: Path, size: int = CHUNK_SIZE) -> Iterator[pd.DataFrame]:
    """Группирует оценки на диске по остатку от деления userID.

    :param path: Исходный ratings.csv.
    :param size: Число строк за одно чтение.
    :returns: Блоки с полными списками пользователей независимо от порядка строк.
    """
    # Целочисленная схема исключает пропуски и дробные значения.
    columns = ["userID", "animeID", "rating"]
    header = pd.read_csv(path, nrows=0)
    require(header.columns.tolist() == columns, "Изменилась схема ratings.csv")

    # Все появления одной пары попадают в один временный файл.
    with TemporaryDirectory() as directory:
        root = Path(directory)
        with pd.read_csv(path, chunksize=size, dtype="int64") as reader:
            for chunk in reader:
                partition_ratings(chunk, root)

        # Читаем по одной части, сохраняя исходный порядок столбцов.
        parts = root.iterdir()
        for target in sorted(parts):
            values = np.fromfile(target, dtype="int64")
            matrix = values.reshape(-1, len(columns))
            yield pd.DataFrame(matrix, columns=columns)


def audit_ratings(blocks: Iterator[pd.DataFrame], mapping: pd.DataFrame) -> dict:
    """Проверяет пары и собирает распределение оценок без присвоения меток.

    :param blocks: Полные списки пользователей из user_blocks.
    :param mapping: Сопоставление каталогов из catalog_mapping.
    :returns: Счётчики строк, пользователей, повторов и оценок от 0 до 10.
    """
    # Различаем неизвестный внешний ID и известный тайтл без пары в Shikimori.
    matched = mapping.set_index("animeID").anime_id.notna()
    histogram = np.zeros(11, dtype=np.int64)
    users = duplicates = mapped_rows = mapped_users = 0
    observed = set()

    for block in blocks:
        # Каждый пользователь встречается только в одном блоке.
        valid_scores = block.rating.between(0, 10)
        require(valid_scores.all(), "Оценка вне диапазона 0-10")
        flags = block.animeID.map(matched)
        missing_ids = flags.isna()
        require(not missing_ids.any(), "Неизвестный animeID в ratings.csv")
        repeated = block.duplicated(["userID", "animeID"])
        duplicates += int(repeated.sum())

        # Сохраняем полную шкалу, в том числе нулевые значения.
        users += block.userID.nunique()
        titles = block.animeID.unique()
        observed.update(titles)
        histogram += np.bincount(block.rating, minlength=11)
        mapped_rows += int(flags.sum())
        mapped_users += block.loc[flags, "userID"].nunique()

    require(users > 0, "Выгрузка оценок пуста")
    rows = histogram.sum()
    counts = histogram.tolist()
    rating_counts = {score: count for score, count in enumerate(counts)}
    return {
        "rows": int(rows),
        "users": int(users),
        "rated_titles": len(observed),
        "duplicate_rows": duplicates,
        "matched_rows": mapped_rows,
        "matched_users": int(mapped_users),
        "rating_counts": rating_counts,
    }


def run() -> None:
    """Проверяет исходники E29 и пишет отдельный отчёт без запуска обучения."""
    # Проверяем байты файлов относительно зафиксированной ревизии Hugging Face.
    source = config.RAW / f"mramazan_{REVISION[:7]}"
    for name, checksum in CHECKSUMS.items():
        actual = sha256(source / name)
        require(actual == checksum, f"Контрольная сумма {name} не совпадает")

    # Сопоставляем полный каталог v1, не используя ответы валидации.
    external = pd.read_csv(source / "animes.csv", usecols=["animeID", "mal_url"], dtype={"animeID": "int64"})
    local = pd.read_csv(config.SOURCE / "anime.csv", usecols=["anime_id", "mal_id"])
    mapping = catalog_mapping(external, local)
    blocks = user_blocks(source / "ratings.csv")
    counts = audit_ratings(blocks, mapping)

    # Отсутствие дат не позволяет установить доступность отдельных оценок на срезе.
    matched_titles = mapping.anime_id.count()
    report = {
        "revision": REVISION,
        "sha256": CHECKSUMS,
        "external_titles": len(mapping),
        "shikimori_titles": len(local),
        "matched_titles": int(matched_titles),
        "interaction_timestamps": False,
        "temporal_eligibility": "unverified",
        **counts,
    }
    output = config.PROCESSED / "mramazan_audit_v1"
    output.mkdir(exist_ok=True)
    mapping.to_csv(output / "catalog_mapping.csv", index=False)
    summary = json.dumps(report, indent=2)
    (output / "audit.json").write_text(summary, encoding="utf-8")
    print(summary)


def split_pairs(block: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Отделяет пары с несколькими разными явными оценками.

    :param block: Все строки одной части из user_blocks.
    :returns: Однозначные пары и все различные явные оценки спорных пар.
    """
    # При наличии явной оценки пропуск не влияет на выбор.
    keys = ["userID", "animeID"]
    distinct = block.drop_duplicates()
    explicit = distinct.rating.gt(0)
    has_score = explicit.groupby([distinct.userID, distinct.animeID], sort=False).transform("any")
    candidates = distinct.loc[explicit | ~has_score]

    # Без дат нельзя определить, какая из разных оценок была последней.
    conflict = candidates.duplicated(keys, keep=False)
    return candidates.loc[~conflict], candidates.loc[conflict]


def save_part(path: Path, rows: pd.DataFrame) -> None:
    """Сохраняет три именованных массива одинаковой длины.

    :param path: Путь к части NPZ.
    :param rows: Оценки с исходными внешними идентификаторами.
    """
    # Идентификаторы сохраняем без сужения, для шкалы 0-10 достаточно байта.
    ratings = rows.rating.to_numpy(dtype=np.uint8)
    np.savez(path, userID=rows.userID, animeID=rows.animeID, rating=ratings)


def deduplicate() -> None:
    """Готовит отдельную версию внешних оценок без повторов пар."""
    # Используем только проверенный в E29 снимок с известной шкалой.
    source = config.RAW / f"mramazan_{REVISION[:7]}" / "ratings.csv"
    checksum = sha256(source)
    require(checksum == CHECKSUMS["ratings.csv"], "Изменился ratings.csv")

    # Отчёт появляется только после успешной записи всех частей.
    output = config.PROCESSED / "mramazan_pairs_v1"
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "summary.json"
    manifest.unlink(missing_ok=True)
    rows = kept = missing = conflicts = 0
    blocks = user_blocks(source)
    for index, block in enumerate(blocks):
        # Спорные оценки оставляем для отдельного анализа.
        clean, disputed = split_pairs(block)
        save_part(output / f"pairs_{index:02}.npz", clean)
        save_part(output / f"conflicts_{index:02}.npz", disputed)

        # Считаем спорные пары один раз независимо от числа оценок.
        rows += len(block)
        kept += len(clean)
        unrated = clean.rating.eq(0)
        missing += int(unrated.sum())
        unique = disputed.drop_duplicates(["userID", "animeID"])
        conflicts += len(unique)

    # Считаем повторы сверх первой строки каждой пары для сверки с аудитом.
    report = {
        "revision": REVISION,
        "rows": rows,
        "duplicate_rows": rows - kept - conflicts,
        "kept_pairs": kept,
        "unrated_pairs": missing,
        "conflict_pairs": conflicts,
    }
    summary = json.dumps(report, indent=2)
    manifest.write_text(summary, encoding="utf-8")
    print(summary)
