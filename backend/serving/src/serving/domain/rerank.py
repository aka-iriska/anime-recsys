from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.settings import RERANK


def allowed_by_prequel(anime_ids: np.ndarray, completed: set[int], prequels: dict[int, set[int]]) -> np.ndarray:
    """Какие кандидаты можно показывать по правилу «сначала приквел».

    Продолжение показываем, только если пользователь досмотрел хотя бы один его прямой
    приквел; аниме без приквелов показывать можно всегда.

    :param anime_ids: anime_id кандидатов.
    :param completed: anime_id досмотренного пользователем.
    :param prequels: Результат franchise.load_prequels(catalog): аниме → его прямые приквелы.
    :returns: Маска формы (len(anime_ids),): True - кандидата можно показывать.
    """
    allowed = []
    for anime_id in anime_ids.tolist():
        own_prequels = prequels.get(anime_id)

        # приквелов нет или хотя бы один из них досмотрен
        can_show = not own_prequels or not own_prequels.isdisjoint(completed)
        allowed.append(can_show)
    return np.array(allowed, dtype=bool)


def standardize(values: np.ndarray) -> np.ndarray:
    """Приводит значения к среднему 0 и разбросу 1 внутри списка одного пользователя.

    Баллы ranking у разных пользователей в разных единицах; после стандартизации сила штрафа
    за популярность значит одно и то же для всех.

    :param values: Числа одного списка.
    :returns: (values − среднее) / стандартное отклонение; нули, если разброса нет.
    """
    if len(values) == 0:
        return np.zeros(0)
    spread = values.std()
    if spread == 0:
        return np.zeros_like(values, dtype=float)
    return (values - values.mean()) / spread


@dataclass(frozen=True)
class Candidates:
    """Кандидаты одного пользователя и всё, что о них знает лента.

    :cvar anime_ids: anime_id кандидатов, форма (n,).
    :cvar scores: Балл ranking для каждого кандидата, форма (n,).
    :cvar popularity: Популярность каждого кандидата (log(1 + число зрителей)), форма (n,).
    :cvar penalty: Понижение каждого кандидата за близость к негативам пользователя в единицах
        стандартного отклонения, форма (n,); None - без понижения.
    """

    anime_ids: np.ndarray
    scores: np.ndarray
    popularity: np.ndarray
    penalty: np.ndarray | None = None

    def subset(self, mask: np.ndarray) -> Candidates:
        """Только кандидаты, отмеченные маской.

        :param mask: Маска формы (n,).
        :returns: Candidates той же структуры.
        """
        penalty = None if self.penalty is None else self.penalty[mask]
        return Candidates(self.anime_ids[mask], self.scores[mask], self.popularity[mask], penalty)


@dataclass(frozen=True)
class FeedRules:
    """Правила ленты и данные каталога для них.

    :cvar franchise_of: anime_id → франшиза (franchise.load_franchise_names или артефакт).
    :cvar prequels: anime_id → прямые приквелы (franchise.load_prequels(catalog) или артефакт).
    :cvar max_per_franchise: Не больше стольких аниме одной франшизы; None - без ограничения.
    :cvar popularity_weight: Сила штрафа за популярность; 0 - без штрафа.
    :cvar require_prequel: False - не применять правило «сначала приквел» (для сравнения).
    :cvar theme_of: anime_id → его темы Shikimori (artifacts.RerankRules.theme_of); пусто - без тем.
    :cvar max_per_theme: Не больше стольких аниме одной темы на странице; None - без ограничения.
    :cvar max_sequels: Мягкий лимит продолжений из всех франшиз на странице, None отключает его.
    """

    franchise_of: pd.Series
    prequels: dict[int, set[int]]
    max_per_franchise: int | None = RERANK.max_per_franchise
    popularity_weight: float = RERANK.popularity_weight
    require_prequel: bool = True
    theme_of: dict[int, frozenset[int]] = field(default_factory=dict)
    max_per_theme: int | None = RERANK.max_per_theme
    max_sequels: int | None = RERANK.max_sequels


def final_scores(candidates: Candidates, popularity_weight: float) -> np.ndarray:
    """Итоговый балл: ranking минус штрафы за популярность и за близость к негативам, в одних единицах.

    :param candidates: Кандидаты пользователя.
    :param popularity_weight: Сила штрафа за популярность.
    :returns: Балл формы (n,): чем больше, тем выше.
    """
    final = standardize(candidates.scores) - popularity_weight * standardize(candidates.popularity)
    if candidates.penalty is not None:
        final = final - candidates.penalty
    return final


def backfill(skipped: list[int], missing: int, sequels: frozenset[int], remaining: int | None) -> list[int]:
    """Добирает карточки по баллу, ослабляя лимит продолжений последним.

    :param skipped: Позиции отложенных кандидатов в порядке убывания балла.
    :param missing: Число свободных мест на странице.
    :param sequels: Позиции продолжений среди всех разрешённых кандидатов.
    :param remaining: Сколько продолжений ещё можно взять в пределах лимита.
    :returns: Дополнительные позиции в порядке показа.
    """
    if remaining is None or not missing:
        return skipped[:missing]

    # Сначала разрешаем повторы тем и франшиз, сохраняя порядок баллов.
    selected = []
    overflow = []
    for position in skipped:
        is_sequel = position in sequels
        if is_sequel and remaining <= 0:
            overflow.append(position)
            continue

        if is_sequel:
            remaining -= 1
        selected.append(position)
        if len(selected) == missing:
            return selected

    # При нехватке альтернатив возвращаем лучшие из оставшихся продолжений.
    needed = missing - len(selected)
    return selected + overflow[:needed]


def pick_with_limits(
    order: np.ndarray,
    franchises: np.ndarray,
    k: int,
    max_per_franchise: int | None,
    themes: list[frozenset[int]] | None = None,
    max_per_theme: int | None = None,
    sequels: frozenset[int] = frozenset(),
    max_sequels: int | None = None,
) -> list[int]:
    """Выбирает первые k позиций с учётом лимитов франшиз, тем и продолжений.

    :param order: Номера кандидатов по убыванию итогового балла.
    :param franchises: Франшиза каждого кандидата.
    :param k: Длина ленты.
    :param max_per_franchise: Лимит франшизы; None - без ограничения.
    :param themes: Темы каждого кандидата; None - без лимита тем.
    :param max_per_theme: Лимит одной темы; None - без ограничения.
    :param sequels: Позиции прямых продолжений после фильтрации кандидатов.
    :param max_sequels: Общий лимит продолжений на странице, None отключает его.
    :returns: Номера выбранных кандидатов по порядку показа.
    """
    feed = []
    skipped = []
    shown_per_franchise = {}
    shown_per_theme = {}
    remaining = max_sequels

    # Идём от лучшего кандидата к худшему до заполнения страницы.
    for i in order:
        if len(feed) == k:
            break
        name = franchises[i]
        own_themes = () if themes is None else themes[i]

        # Проверяем все лимиты до изменения счётчиков.
        franchise_count = shown_per_franchise.get(name, 0)
        franchise_full = max_per_franchise is not None and franchise_count >= max_per_franchise
        theme_counts = (shown_per_theme.get(t, 0) for t in own_themes)
        theme_full = max_per_theme is not None and any(count >= max_per_theme for count in theme_counts)
        sequel_full = remaining is not None and remaining <= 0 and i in sequels

        # Откладываем кандидата для возможного добора.
        if franchise_full or theme_full or sequel_full:
            skipped.append(i)
            continue

        # Только показанный тайтл занимает место в каждой из своих категорий.
        feed.append(i)
        if remaining is not None and i in sequels:
            remaining -= 1
        shown_per_franchise[name] = franchise_count + 1
        for theme in own_themes:
            shown_per_theme[theme] = shown_per_theme.get(theme, 0) + 1

    # Добираем только из кандидатов, прошедших обязательный фильтр приквелов.
    missing = k - len(feed)
    extra = backfill(skipped, missing, sequels, remaining)
    feed.extend(extra)
    return feed


def rerank(candidates: Candidates, completed: set[int], rules: FeedRules, k: int = RERANK.feed_length) -> np.ndarray:
    """Итоговая лента пользователя: продуктовые правила поверх порядка ranking.

    После фильтра приквелов сортируем по баллу со штрафами и применяем мягкие лимиты.
    При нехватке карточек сначала разрешаем повторы тем и франшиз, затем лишние продолжения.

    :param candidates: Кандидаты пользователя с баллами, популярностью и понижением.
    :param completed: anime_id досмотренного пользователем.
    :param rules: Правила ленты.
    :param k: Длина ленты.
    :returns: anime_id ленты по порядку показа, не длиннее k (короче, только если кандидатов
        после правила о приквелах меньше k).
    """
    # 1. продолжения без досмотренного приквела не показываем
    if rules.require_prequel:
        allowed = allowed_by_prequel(candidates.anime_ids, completed, rules.prequels)
        candidates = candidates.subset(allowed)

    # 2. итоговый балл и порядок по нему
    final = final_scores(candidates, rules.popularity_weight)
    order = np.argsort(-final, kind="stable")

    # Привязываем категории к позициям уже отфильтрованных кандидатов.
    names = rules.franchise_of.reindex(candidates.anime_ids)
    franchises = names.to_numpy()
    empty_themes = frozenset()
    anime_ids = candidates.anime_ids.tolist()
    themes = [rules.theme_of.get(anime_id, empty_themes) for anime_id in anime_ids]
    sequel_indices = [i for i, anime_id in enumerate(anime_ids) if rules.prequels.get(anime_id)]
    sequels = frozenset(sequel_indices)

    # Выбираем карточки страницы в порядке итогового балла.
    feed = pick_with_limits(
        order, franchises, k, rules.max_per_franchise, themes, rules.max_per_theme,
        sequels=sequels, max_sequels=rules.max_sequels,
    )
    positions = np.array(feed, dtype=int)
    return candidates.anime_ids[positions]
