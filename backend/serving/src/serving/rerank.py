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
        own_prequels = prequels.get(anime_id, set())

        # приквелов нет или хотя бы один из них досмотрен
        allowed.append(not own_prequels or bool(own_prequels & completed))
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
    :cvar tastes: Вкус истории, к которому относится каждый кандидат (serving.tastes), форма (n,);
        None - без квот по вкусам.
    :cvar taste_slots: Сколько мест ленты у каждого вкуса (serving.tastes.taste_slots).
    """

    anime_ids: np.ndarray
    scores: np.ndarray
    popularity: np.ndarray
    penalty: np.ndarray | None = None
    tastes: np.ndarray | None = None
    taste_slots: np.ndarray | None = None

    def subset(self, mask: np.ndarray) -> Candidates:
        """Только кандидаты, отмеченные маской.

        :param mask: Маска формы (n,).
        :returns: Candidates той же структуры.
        """
        penalty = None if self.penalty is None else self.penalty[mask]
        tastes = None if self.tastes is None else self.tastes[mask]
        return Candidates(self.anime_ids[mask], self.scores[mask], self.popularity[mask], penalty, tastes, self.taste_slots)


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
    """

    franchise_of: pd.Series
    prequels: dict[int, set[int]]
    max_per_franchise: int | None = RERANK.max_per_franchise
    popularity_weight: float = RERANK.popularity_weight
    require_prequel: bool = True
    theme_of: dict[int, frozenset[int]] = field(default_factory=dict)
    max_per_theme: int | None = RERANK.max_per_theme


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


def pick_with_limits(order: np.ndarray, franchises: np.ndarray, k: int, max_per_franchise: int | None,
                     tastes: np.ndarray | None = None, taste_slots: np.ndarray | None = None,
                     themes: list[frozenset[int]] | None = None, max_per_theme: int | None = None) -> list[int]:
    """Первые k позиций по порядку: не больше max_per_franchise из одной франшизы, мест вкуса и max_per_theme одной темы.

    Аниме с несколькими темами занимает место в каждой своей теме. Если с лимитами не набралось
    k позиций, лента добирается отложенными, лучшими первыми.

    :param order: Номера кандидатов по убыванию итогового балла.
    :param franchises: Франшиза каждого кандидата.
    :param k: Длина ленты.
    :param max_per_franchise: Лимит франшизы; None - без ограничения.
    :param tastes: Вкус каждого кандидата; None - без квот по вкусам.
    :param taste_slots: Мест ленты у каждого вкуса.
    :param themes: Темы каждого кандидата; None - без лимита тем.
    :param max_per_theme: Лимит одной темы; None - без ограничения.
    :returns: Номера выбранных кандидатов по порядку показа.
    """
    feed = []
    skipped = []
    shown_per_franchise = {}
    shown_per_taste = {}
    shown_per_theme = {}
    for i in order:
        if len(feed) == k:
            break
        name = franchises[i]
        taste = None if tastes is None else int(tastes[i])
        own_themes = () if themes is None else themes[i]

        # эта франшиза уже набрала свой лимит
        franchise_full = max_per_franchise is not None and shown_per_franchise.get(name, 0) >= max_per_franchise

        # этот вкус уже занял свои места
        taste_full = taste is not None and shown_per_taste.get(taste, 0) >= taste_slots[taste]

        # хотя бы одна тема кандидата уже набрала свой лимит
        theme_full = max_per_theme is not None and any(shown_per_theme.get(t, 0) >= max_per_theme for t in own_themes)

        # упёрлись в какой-то лимит - откладываем и берём следующего кандидата
        if franchise_full or taste_full or theme_full:
            skipped.append(i)
            continue

        # кандидат в ленте: считаем его франшизу, вкус и темы
        feed.append(i)
        shown_per_franchise[name] = shown_per_franchise.get(name, 0) + 1
        if taste is not None:
            shown_per_taste[taste] = shown_per_taste.get(taste, 0) + 1
        for theme in own_themes:
            shown_per_theme[theme] = shown_per_theme.get(theme, 0) + 1

    # с лимитами не хватило кандидатов - добираем отложенными, лучшими первыми
    missing = k - len(feed)
    feed.extend(skipped[:missing])
    return feed


def rerank(candidates: Candidates, completed: set[int], rules: FeedRules, k: int = RERANK.feed_length) -> np.ndarray:
    """Итоговая лента пользователя: продуктовые правила поверх порядка ranking.

    Шаги: (1) убираем продолжения без досмотренного приквела; (2) итоговый балл -
    стандартизованный балл ranking минус popularity_weight × стандартизованная популярность
    минус понижение за близость к негативам; (3) идём по убыванию итогового балла и пропускаем
    аниме сверх max_per_franchise из одной франшизы, сверх мест своего вкуса истории (если у
    кандидатов заданы вкусы) и сверх max_per_theme одной темы Shikimori; (4) если лента так и не набрала k, добираем пропущенными по лимитам
    (правило о приквелах не ослабляем). По умолчанию -
    принятая настройка core.settings.RERANK (E08).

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

    # 3-4. по убыванию балла с лимитами франшизы, вкуса и темы
    franchises = rules.franchise_of.reindex(candidates.anime_ids).to_numpy()
    themes = [rules.theme_of.get(int(anime_id), frozenset()) for anime_id in candidates.anime_ids]
    feed = pick_with_limits(order, franchises, k, rules.max_per_franchise, candidates.tastes, candidates.taste_slots,
                            themes, rules.max_per_theme)
    return candidates.anime_ids[np.array(feed, dtype=int)]
