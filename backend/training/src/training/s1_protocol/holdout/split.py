from __future__ import annotations

import numpy as np
import pandas as pd

from core.settings import PROTOCOL

SPLITS = ("train", "val_input", "val_target", "test_input", "test_target")
VISIBLE_SPLITS = ("train", "val_input", "test_input")  # строки, известные модели
TARGET_SPLITS = ("val_target", "test_target")


def assign_user_groups(table: pd.DataFrame) -> pd.Series:
    """Возвращает группу каждого пользователя: 'train', 'val' или 'test'.

    Выбирает пользователей с >= PROTOCOL.min_positives_per_user позитивов, делит их на train, val (10%) и test(10%).

    :param table: с user_id и is_positive.
    :returns Series: индекс - user_id.
    """

    positives = table.loc[table["is_positive"]].groupby("user_id").size()

    # по умолчанию все пользователи в train
    users = table["user_id"].unique()
    user_ids = np.sort(users)
    groups = pd.Series("train", index=user_ids, name="user_group")

    # оцениваемые - с достаточным числом позитивов, в случайном порядке
    enough = positives[positives >= PROTOCOL.min_positives_per_user]
    eligible_ids = enough.index.to_numpy()
    eligible = np.sort(eligible_ids)
    rng = np.random.default_rng(PROTOCOL.seed)
    shuffled = rng.permutation(eligible)
    n_test = round(PROTOCOL.test_user_fraction * len(eligible))
    n_val = round(PROTOCOL.val_user_fraction * len(eligible))

    groups.loc[shuffled[:n_test]] = "test"
    groups.loc[shuffled[n_test:n_test + n_val]] = "val"
    return groups


def pick_targets(watched: np.ndarray, sequels: dict[int, set[int]], rng: np.random.Generator,
                 fraction: float = PROTOCOL.target_fraction) -> np.ndarray:
    """Какие из досмотренных аниме спрятать: fraction от них, но без «дыр» во франшизах.

    Прятать можно только аниме, продолжение которого пользователь не досмотрел. Иначе в
    истории остаётся, например, 1-й и 3-й сезон, а спрятан 2-й: такую «дыру» легко угадать
    по связям франшизы, а в продукте её почти не бывает - сезоны смотрят по порядку. Задача
    проверки - угадать, что человек посмотрит дальше, а не что пропущено в середине.

    :param watched: anime_id досмотренных пользователем аниме (позитивы).
    :param sequels: Результат franchise.load_sequels: anime_id → его прямые продолжения.
    :param rng: Генератор случайных чисел (для воспроизводимости).
    :param fraction: Доля досмотренного, которую прячем (не меньше одного аниме).
    :returns: anime_id спрятанных аниме: fraction от всего досмотренного, но не больше, чем
        можно спрятать. Предел срабатывает редко (на interactions_v2 - у 2 из 1731
        пользователей): обычно можно спрятать около 70% истории, а прячется 20%. Пустой
        массив, если спрятать нечего.
    """
    watched_ids = watched.tolist()
    watched_set = set(watched_ids)

    # можно прятать: ни одно прямое продолжение аниме не досмотрено
    hideable = []
    for anime_id in watched_ids:
        own_sequels = sequels.get(anime_id, set())
        sequel_watched = bool(own_sequels & watched_set)
        if not sequel_watched:
            hideable.append(anime_id)

    # сколько прятать: доля от всего досмотренного, но не больше, чем можно
    requested = round(fraction * len(watched))
    available = len(hideable)
    n_target = max(1, requested)
    n_target = min(n_target, available)
    options = np.array(hideable, dtype=watched.dtype)
    return rng.choice(options, size=n_target, replace=False)


def split_rows(table: pd.DataFrame, groups: pd.Series, sequels: dict[int, set[int]]) -> pd.Series:
    """Возвращает split для каждой строки: значения из SPLITS.

    :param table: (user_id, anime_id, is_positive)
    :param groups: Группы пользователей на train, val и test.
    :param sequels: Результат franchise.load_sequels (чтобы не прятать «дыры», см. pick_targets).
    :returns: Строки train с пометками датасета строк.
    """

    group = table["user_id"].map(groups)
    split = pd.Series("train", index=table.index)

    is_eval = group.isin(["val", "test"])
    split[is_eval] = group[is_eval] + "_input"

    # кандидаты: с позитивной оценкой и для test/val
    candidates = table[table["is_positive"] & is_eval].sort_values(["user_id", "anime_id"])
    rng = np.random.default_rng(PROTOCOL.seed)
    for _, rows in candidates.groupby("user_id"):
        # 20% позитивов пользователя - в target, но не аниме с досмотренным продолжением
        watched = rows["anime_id"].to_numpy()
        hidden = pick_targets(watched, sequels, rng)
        chosen = rows.index[rows["anime_id"].isin(hidden)]
        split.loc[chosen] = group.loc[chosen] + "_target"
    return split


def groups_from(previous: pd.DataFrame) -> pd.Series:
    """Группа каждого пользователя прежней версии протокола: 'train', 'val' или 'test'.

    :param previous: Таблица прежнего config.INTERACTIONS (user_id, split).
    :returns: Series с индексом user_id.
    """
    first_split = previous.groupby("user_id")["split"].first()
    groups = first_split.str.replace("_input", "").str.replace("_target", "")
    return groups.rename("user_group")


def move_target_holes(table: pd.DataFrame, split: pd.Series, sequels: dict[int, set[int]]) -> tuple[pd.Series, int]:
    """Переносит в input спрятанные аниме, продолжение которых лежит в input-позитивах.

    Повторяет, пока «дыр» не останется: перенос одного аниме в input может открыть «дыру» у другого.

    :param table: Таблица с user_id, anime_id, is_positive (индекс как у split).
    :param split: split каждой строки.
    :param sequels: Результат franchise.load_sequels.
    :returns: (исправленный split, число перенесённых строк).
    """
    split = split.copy()
    moved = 0
    while True:
        # пары (пользователь, аниме) среди input-позитивов
        is_input = split.isin(["val_input", "test_input"]) & table["is_positive"]
        inputs = table[is_input]
        input_pairs = set(zip(inputs["user_id"], inputs["anime_id"]))

        # спрятанные строки, у которых продолжение есть в input
        holes = []
        targets = table[split.isin(TARGET_SPLITS)]
        for index, user_id, anime_id in zip(targets.index, targets["user_id"], targets["anime_id"]):
            own_sequels = sequels.get(anime_id, set())
            if any((user_id, sequel) in input_pairs for sequel in own_sequels):
                holes.append(index)
        if not holes:
            return split, moved

        # такие строки становятся известной частью
        split.loc[holes] = split.loc[holes].str.replace("_target", "_input")
        moved += len(holes)


def inherit_split(table: pd.DataFrame, previous: pd.DataFrame, groups: pd.Series,
                  sequels: dict[int, set[int]]) -> tuple[pd.Series, int]:
    """split каждой строки по прежней версии протокола - при смене метки позитива.

    Пользователи остаются в своих группах. У val/test target остаётся прежний target, если
    строка позитивна и под новой меткой; остальное уходит в input. Так val/test-пользователи
    и их ответы почти не меняются, и сравнение версий честнее, чем при новом случайном разбиении.

    :param table: Таблица с user_id, anime_id, is_positive (только пользователи previous).
    :param previous: Таблица прежнего config.INTERACTIONS (user_id, anime_id, split).
    :param groups: Результат groups_from(previous).
    :param sequels: Результат franchise.load_sequels.
    :returns: (split каждой строки, число target, перенесённых в input из-за «дыр»).
    """
    # прежний split каждой строки (строк вне прежнего каталога нет: каталог тот же)
    old = previous.set_index(["user_id", "anime_id"])["split"]
    keys = pd.MultiIndex.from_frame(table[["user_id", "anime_id"]])
    old_split = old.reindex(keys).to_numpy()
    old_split = pd.Series(old_split, index=table.index)

    # train остаётся train, у val/test всё сначала input
    group = table["user_id"].map(groups)
    split = pd.Series("train", index=table.index)
    is_eval = group.isin(["val", "test"])
    split[is_eval] = group[is_eval] + "_input"

    # прежний target остаётся target, если строка позитивна под новой меткой
    was_target = old_split.isin(TARGET_SPLITS)
    stays_target = was_target & table["is_positive"]
    split[stays_target] = group[stays_target] + "_target"
    return move_target_holes(table, split, sequels)


def drop_unusable_users(table: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Убирает val/test-пользователей без input- или target-позитива в каталоге.

    :returns: (таблица, число убранных пользователей).
    """

    positives = table[table["is_positive"]]

    # input и target для валидационной и тестовой выборок
    inputs = positives["split"].isin(["val_input", "test_input"])
    targets = positives["split"].isin(TARGET_SPLITS)
    n_input = positives[inputs].groupby("user_id").size()
    n_target = positives[targets].groupby("user_id").size()

    eval_users = table.loc[table["split"] != "train", "user_id"].unique()
    usable = set(n_input.index[n_input >= 1]) & set(n_target.index[n_target >= 1])
    bad = set(eval_users) - usable
    return table[~table["user_id"].isin(bad)].copy(), len(bad)
