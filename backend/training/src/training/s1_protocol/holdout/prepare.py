from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import pandas as pd

from core import config, logs
from core.catalog import franchise
from core.catalog.rules import build_catalog, restrict_to_catalog
from core.settings import PROTOCOL, as_manifest
from core.validation import require
from training.s0_data.sources import mal
from training.s1_protocol.holdout.split import (
    SPLITS,
    TARGET_SPLITS,
    VISIBLE_SPLITS,
    assign_user_groups,
    drop_unusable_users,
    groups_from,
    inherit_split,
    split_rows,
)
from training.s1_protocol.labels import add_above_mean, mark_positives

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Возвращает (rates, anime)."""

    rates = pd.read_csv(
        config.SOURCE / "user_anime_rates.csv",
        usecols=["user_id", "anime_id", "score", "status", "episodes"],
    )
    anime = pd.read_csv(config.SOURCE / "anime.csv", usecols=["anime_id", "kind"])
    return rates, anime


def check_rows(table: pd.DataFrame, catalog: set[int]) -> None:
    """Проверяет строки: нет повторов пары, всё в каталоге, известные значения split.

    :param table: Итоговая таблица с колонкой split.
    :param catalog: Множество anime_id разрешённого каталога.
    """
    has_repeats = table.duplicated(["user_id", "anime_id"]).any()
    require(not has_repeats, "Repeated user-anime pair")
    in_catalog = table["anime_id"].isin(catalog)
    require(in_catalog.all(), "Row outside the catalog")
    split_values = set(table["split"].unique())
    require(split_values <= set(SPLITS), "Unknown split value")


def check_user_groups(table: pd.DataFrame) -> None:
    """Проверяет, что каждый пользователь целиком в одной группе, а target состоит из позитивов.

    :param table: Итоговая таблица с колонкой split.
    """
    # каждый пользователь целиком в одной группе
    allowed = {
        frozenset({"train"}),
        frozenset({"val_input", "val_target"}),
        frozenset({"test_input", "test_target"}),
    }
    per_user = table.groupby("user_id")["split"].agg(frozenset)
    in_one_group = per_user.isin(allowed)
    require(in_one_group.all(), "User is split across groups or lacks input/target")

    # спрятанное - только позитивы
    targets = table[table["split"].isin(TARGET_SPLITS)]
    require(targets["is_positive"].all(), "Target contains non-positive rows")


def check_no_target_holes(table: pd.DataFrame, sequels: dict[int, set[int]]) -> None:
    """Проверяет, что ни у одного спрятанного аниме продолжение не лежит в input-позитивах.

    :param table: Итоговая таблица с колонкой split.
    :param sequels: Результат franchise.load_sequels.
    """
    targets = table[table["split"].isin(TARGET_SPLITS)]
    inputs = table[table["split"].isin(["val_input", "test_input"]) & table["is_positive"]]
    input_pairs = set(zip(inputs["user_id"], inputs["anime_id"]))

    # считаем пары (пользователь, продолжение спрятанного), которые есть в input
    holes = 0
    for user_id, anime_id in zip(targets["user_id"], targets["anime_id"]):
        for sequel in sequels.get(anime_id, set()):
            holes += (user_id, sequel) in input_pairs
    require(holes == 0, f"{holes} target rows are prequels of input positives")


def check_catalog(table: pd.DataFrame, catalog: set[int]) -> None:
    """Проверяет, что каталог построен только по train-пользователям.

    :param table: Итоговая таблица с колонкой split.
    :param catalog: Множество anime_id разрешённого каталога.
    """
    is_train_completed = (table["split"] == "train") & (table["status"] == "completed")
    train_completed = table[is_train_completed]
    viewers = train_completed.groupby("anime_id").size()
    viewers = viewers.reindex(list(catalog), fill_value=0)
    above_threshold = viewers >= PROTOCOL.min_completed_per_anime
    require(above_threshold.all(), "Catalog anime below the train threshold")


def protocol_summary(table: pd.DataFrame, catalog: set[int]) -> dict[str, int]:
    """Сводка протокола: число строк, пользователей и позитивов всего и по каждому split.

    :param table: Итоговая таблица с колонкой split.
    :param catalog: Множество anime_id разрешённого каталога.
    :returns: {название: число}.
    """
    positives = table[table["is_positive"]]
    user_count = table["user_id"].nunique()
    summary = {
        "catalog_anime": len(catalog),
        "rows": len(table),
        "users": int(user_count),
        "positives": int(positives.shape[0]),
    }

    # то же по каждому split
    for name in SPLITS:
        rows = table[table["split"] == name]
        summary[f"{name}_rows"] = len(rows)
        users = rows["user_id"].nunique()
        positive_count = rows["is_positive"].sum()
        summary[f"{name}_users"] = int(users)
        summary[f"{name}_positives"] = int(positive_count)
    return summary


def check_protocol(table: pd.DataFrame, catalog: set[int], sequels: dict[int, set[int]]) -> dict[str, int]:
    """Валидация данных и протокола.

    Проверяет: нет повторов пары пользователь-аниме, все аниме в каталоге,
    пользователь целиком в одной группе, target состоит из позитивов, в target нет
    «дыр» (аниме, продолжение которого есть в input), каталог построен по
    train-пользователям. При нарушении бросает ValueError.

    :param table: Итоговая таблица с колонкой split.
    :param catalog: Множество anime_id разрешённого каталога.
    :param sequels: Результат franchise.load_sequels.
    :returns: Сводка: число строк, пользователей и позитивов по каждому split.
    """
    check_rows(table, catalog)
    check_user_groups(table)
    check_no_target_holes(table, sequels)
    check_catalog(table, catalog)
    return protocol_summary(table, catalog)


def write_outputs(table: pd.DataFrame, catalog: set[int], summary: dict[str, int]) -> None:
    """Записывает interactions.csv, catalog.csv и manifest.json в config.INTERACTIONS.

    :param table: Итоговая таблица взаимодействий.
    :param catalog: Множество anime_id разрешённого каталога.
    :param summary: Сводка из check_protocol, попадает в manifest.json.
    """
    table.to_csv(config.INTERACTIONS / "interactions.csv", index=False)
    catalog_ids = pd.Series(sorted(catalog), name="anime_id")
    catalog_ids.to_csv(config.INTERACTIONS / "catalog.csv", index=False)
    manifest = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(config.SOURCE.relative_to(config.ROOT)),
        "config": as_manifest(protocol=PROTOCOL),
        "summary": summary,
    }
    with (config.INTERACTIONS / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def load_previous() -> pd.DataFrame | None:
    """Таблица версии протокола PROTOCOL.inherit_split_from; None, если разбиваем заново.

    :returns: DataFrame с user_id, anime_id, split или None.
    """
    if PROTOCOL.inherit_split_from is None:
        return None
    path = config.PROCESSED / PROTOCOL.inherit_split_from / "interactions.csv"
    return pd.read_csv(path, usecols=["user_id", "anime_id", "split"])


def choose_groups(table: pd.DataFrame, previous: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.Series]:
    """Группы пользователей: новое случайное разбиение или прежнее.

    При наследовании остаются только пользователи прежней версии: убранные там val/test-пользователи
    не должны вернуться в train, иначе изменится каталог.

    :param table: Таблица с user_id и is_positive.
    :param previous: Результат load_previous.
    :returns: (таблица, группы с индексом user_id).
    """
    if previous is None:
        return table, assign_user_groups(table)
    groups = groups_from(previous)
    known = table["user_id"].isin(groups.index)
    return table[known].copy(), groups


def check_same_catalog(catalog: set[int]) -> None:
    """При наследовании проверяет, что каталог совпал с каталогом прежней версии.

    :param catalog: Множество anime_id нового каталога.
    """
    if PROTOCOL.inherit_split_from is None:
        return
    path = config.PROCESSED / PROTOCOL.inherit_split_from / "catalog.csv"
    previous_catalog = set(pd.read_csv(path)["anime_id"])
    require(catalog == previous_catalog, "Catalog differs from the inherited protocol version")


def assign_splits(table: pd.DataFrame, groups: pd.Series, previous: pd.DataFrame | None,
                  sequels: dict[int, set[int]]) -> tuple[pd.Series, int]:
    """split каждой строки: новый выбор target или наследование прежнего.

    :param table: Таблица после ограничения каталогом.
    :param groups: Результат choose_groups.
    :param previous: Результат load_previous.
    :param sequels: Результат franchise.load_sequels.
    :returns: (split, число target, перенесённых в input из-за «дыр»; 0 без наследования).
    """
    if previous is None:
        return split_rows(table, groups, sequels), 0
    return inherit_split(table, previous, groups, sequels)


def load_extra_train(catalog: set[int]) -> pd.DataFrame | None:
    """Пользователи другого сайта (PROTOCOL.extra_train_from) - только для train.

    Они не влияют на каталог, группы и target Shikimori: добавляются после разбиения, поэтому val и
    test остаются теми же, и сравнение «с ними / без них» идёт на тех же пользователях.

    :param catalog: Каталог: строки вне его отбрасываются.
    :returns: DataFrame с флагами меток и split = "train"; None, если источник не задан.
    """
    if PROTOCOL.extra_train_from is None:
        return None
    rates = pd.read_csv(config.PROCESSED / PROTOCOL.extra_train_from / "user_anime_rates.csv")
    shared = mal.shared_schema(rates, PROTOCOL.extra_user_offset)
    shared = restrict_to_catalog(shared, catalog)
    extra = mark_positives(shared)
    extra["split"] = "train"
    return extra


def add_extra_train(table: pd.DataFrame, extra: pd.DataFrame | None) -> pd.DataFrame:
    """Добавляет к таблице train-пользователей другого сайта и колонку source.

    :param table: Таблица Shikimori после разбиения.
    :param extra: Результат load_extra_train.
    :returns: Новая таблица.
    """
    table = table.assign(source="shikimori")
    if extra is None:
        return table
    overlap = set(extra["user_id"]) & set(table["user_id"])
    require(not overlap, "Extra train users overlap Shikimori user ids")
    extra = extra.assign(source=PROTOCOL.extra_train_from)
    return pd.concat([table, extra], ignore_index=True)


def eval_users_below_min(table: pd.DataFrame) -> int:
    """Сколько val/test-пользователей имеют меньше PROTOCOL.min_positives_per_user позитивов.

    При наследовании такие пользователи остаются: группы выбирались по прежней метке.

    :param table: Итоговая таблица.
    :returns: Число пользователей.
    """
    is_eval = table["split"] != "train"
    positives = table[is_eval & table["is_positive"]].groupby("user_id").size()
    eval_users = table.loc[is_eval, "user_id"].unique()
    positives = positives.reindex(eval_users, fill_value=0)
    return int((positives < PROTOCOL.min_positives_per_user).sum())


def build_interactions() -> None:
    """Собирает config.INTERACTIONS: типы и флаги, разбиение, каталог по train, проверки.

    Не перезаписывает существующий config.INTERACTIONS: при его наличии бросает FileExistsError.
    """
    if config.INTERACTIONS.exists():
        raise FileExistsError(f"Output already exists; nothing was overwritten: {config.INTERACTIONS}")

    rates, anime = load_tables()
    sequels = franchise.load_sequels()

    # 1. только допустимые типы; флаги по строке; группы пользователей и split
    is_kept_kind = anime["kind"].isin(PROTOCOL.kept_kinds)
    kind_ids = set(anime.loc[is_kept_kind, "anime_id"])
    kept_rates = restrict_to_catalog(rates, kind_ids)
    table = mark_positives(kept_rates)
    previous = load_previous()
    table, groups = choose_groups(table, previous)

    # 2. каталог только по train-пользователям и ограничение каталогом - до выбора target,
    # чтобы правило «без дыр» у val/test судило по тем же аниме, что у train-частей ranking
    train_rows = table[table["user_id"].map(groups) == "train"]
    catalog = build_catalog(anime, train_rows)
    check_same_catalog(catalog)
    table = restrict_to_catalog(table, catalog)
    table["split"], moved_targets = assign_splits(table, groups, previous, sequels)
    logs.counts(logger, "строки по частям разбиения", table["split"])
    table, dropped_users = drop_unusable_users(table)
    extra = load_extra_train(catalog)
    table = add_extra_train(table, extra)
    logs.table(logger, "таблица взаимодействий после ограничения каталогом", table)

    # 3. признаки, зависящие от других строк пользователя, - по известной части
    is_visible = table["split"].isin(VISIBLE_SPLITS)
    table = add_above_mean(table, is_visible)

    summary = check_protocol(table, catalog, sequels)
    summary["dropped_eval_users"] = dropped_users
    summary["targets_moved_for_holes"] = moved_targets
    summary["eval_users_below_min_positives"] = eval_users_below_min(table)
    is_extra = table["source"] != "shikimori"
    extra_users = table.loc[is_extra, "user_id"]
    user_count = extra_users.nunique()
    summary["extra_train_users"] = int(user_count)
    summary["extra_train_rows"] = len(extra_users)

    # Сохраняем таблицу только после проверки протокола.
    config.INTERACTIONS.mkdir(parents=True)
    write_outputs(table, catalog, summary)
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(summary_text)
    print(f"Built {config.INTERACTIONS}")
