from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from core import logs
from core.catalog import anime as anime_catalog
from core.catalog import pairs
from core.settings import FEEDBACK, RETRIEVAL
from serving.domain.candidates import EaseRetrieval
from serving.domain.directory import AnimeCard, AnimeDirectory
from serving.domain.models import RankerArtifacts, RerankRules
from serving.domain.rerank import Candidates, FeedRules, rerank

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)

USER = 0  # у запроса один пользователь; признаки пары считаются по таблицам с user_id
PERSONAL = "personal"  # лента по истории: retrieval (EASE) → CatBoost → правила
POPULAR = "popular"  # истории в каталоге нет: популярное с правилами ленты


@dataclass(frozen=True)
class FeedItem:
    """Одна позиция ленты.

    :cvar card: Сведения об аниме (название, постер, жанры).
    :cvar score: Балл CatBoost (в популярной ленте - популярность): чем больше, тем лучше.
    :cvar reason: Почему аниме в ленте, для показа: «Продолжение «…»», «Похоже на «…»».
    :cvar reason_anime_id: Аниме из истории, на которое ссылается причина; None у популярного.
    """

    card: AnimeCard
    score: float
    reason: str
    reason_anime_id: int | None


@dataclass(frozen=True)
class Feed:
    """Лента пользователя.

    :cvar items: Позиции по порядку показа.
    :cvar strategy: PERSONAL или POPULAR (истории в каталоге нет).
    :cvar history_used: Сколько аниме истории нашлось в каталоге и учтено моделью.
    """

    items: list[FeedItem]
    strategy: str
    history_used: int


def index_links(links: pd.DataFrame) -> dict[int, list[tuple[int, str]]]:
    """Группирует связи с историей по кандидату, сохраняя порядок источников."""
    links_to = {}
    for row in links.itertuples(index=False):
        anime_id = int(row.anime_id)
        source = int(row.source)
        kind = str(row.link)
        sources = links_to.setdefault(anime_id, [])
        sources.append((source, kind))
    return links_to


class Recommender:
    """Лента по истории пользователя из готовых артефактов, без обучения.

    Три стадии, как в офлайн-оценке (E09, E16): retrieval (EASE с априором MAL) отбирает
    RETRIEVAL.n_candidates кандидатов, CatBoost переставляет их по признакам пары (считаются только
    по истории из запроса), правила ленты убирают продолжения без приквела, повторы франшиз и тем и
    сдвигают ленту от самых популярных аниме. Библиотек и кода обучения в выдаче нет.
    """

    def __init__(self, retrieval: EaseRetrieval, item_ids: np.ndarray, anime: pd.DataFrame,
                 ranker: RankerArtifacts, rules: RerankRules, manifests: dict[str, dict] | None = None):
        """Готовит модели к выдаче.

        :param retrieval: Стадия 1 (serving.domain.candidates.EaseRetrieval).
        :param item_ids: anime_id в порядке номеров аниме retrieval (по возрастанию).
        :param anime: Справочник аниме (models/retrieval_v0/anime.csv).
        :param ranker: CatBoost и данные для его признаков (load_ranker).
        :param rules: Данные и настройки правил ленты (load_rerank).
        :param manifests: Сводки сборки артефактов по именам папок - для /info.
        """
        self.retrieval = retrieval
        self.item_ids = item_ids
        self.column_of = {int(a): i for i, a in enumerate(item_ids)}

        # дата выхода каждого аниме и «сегодня» - для понижения давно вышедших продолжений
        aired_on = anime.set_index("anime_id")["aired_on"]
        self.aired_on = pd.to_datetime(aired_on, errors="coerce")
        self.today = pd.Timestamp.today().normalize()

        # ranking и правила ленты
        self.ranker = ranker
        self.rules = rules

        # связи «кандидат ← аниме истории» для причин: anime_id → [(source, link), ...]
        self.links_to = index_links(ranker.links)
        self.directory = AnimeDirectory(anime, rules.popularity)
        self.manifests = manifests or {}

        # сила понижения за близость к негативам; меняется только для сравнения вариантов
        self.negative_weight = FEEDBACK.negative_weight
        feature_count = len(ranker.columns)
        logger.debug(
            "retrieval: %s; CatBoost: %d признаков; правила: %s",
            retrieval.name,
            feature_count,
            rules.settings,
        )

    def catalog_history(self, history: Iterable[int]) -> list[int]:
        """Аниме истории, которые есть в каталоге, без повторов и в исходном порядке.

        :param history: anime_id досмотренного.
        :returns: Список anime_id каталога.
        """
        result = []
        for anime_id in history:
            anime_id = int(anime_id)
            if anime_id in self.column_of and anime_id not in result:
                result.append(anime_id)
        return result

    def retrieve(self, history_ids: list[int], banned: set[int], below_mean: Iterable[int] = ()) -> pd.DataFrame:
        """Стадия 1: RETRIEVAL.n_candidates лучших кандидатов retrieval (как при обучении CatBoost).

        :param history_ids: anime_id позитивов из каталога (catalog_history).
        :param banned: anime_id, которые нельзя рекомендовать (история и исключения).
        :param below_mean: anime_id с оценкой ниже средней пользователя: для retrieval это не позитивы,
            EASE отталкивает похожее на них (как при обучении, правило E12).
        :returns: DataFrame с колонками user_id, anime_id, retrieval_score, retrieval_rank
            (1 - лучший), по убыванию балла.
        """
        # позитивы и оценённое ниже средней - номерами аниме
        positives = [self.column_of[a] for a in history_ids]
        below_ids = self.catalog_history(below_mean)
        below = [self.column_of[a] for a in below_ids]

        # баллы всех аниме каталога
        scores = self.retrieval.scores(positives, below)
        scores = np.array(scores, dtype=np.float64)

        # знакомое пользователю не рекомендуем
        banned_columns = [self.column_of[a] for a in banned if a in self.column_of]
        scores[banned_columns] = -np.inf

        # лучшие n по убыванию балла (меньше, если каталог почти весь просмотрен)
        n_allowed = len(scores) - len(banned_columns)
        n = min(RETRIEVAL.n_candidates, n_allowed)
        top = np.argsort(-scores, kind="stable")[:n]
        candidates = pd.DataFrame({
            "user_id": USER,
            "anime_id": self.item_ids[top],
            "retrieval_score": scores[top],
            "retrieval_rank": np.arange(1, n + 1),
        })
        logs.table(logger, f"кандидаты {self.retrieval.name}", candidates)
        return candidates

    def features(self, candidates: pd.DataFrame, history_ids: list[int], favourites: Iterable[int] = ()) -> pd.DataFrame:
        """Стадия 2а: признаки CatBoost для кандидатов - тот же код, что при обучении.

        Популярность и признаки аниме - из артефактов, признаки пары (франшиза, жанры, профиль,
        избранное) - core.catalog.pairs по истории из запроса.

        :param candidates: Результат retrieve.
        :param history_ids: anime_id досмотренного из каталога.
        :param favourites: anime_id избранного (учитывается только то, что есть в истории).
        :returns: Кандидаты со всеми колонками ranker.columns, тот же порядок строк.
        """
        # популярность и признаки аниме: одинаковы для всех пользователей
        popularity = self.ranker.popularity.reindex(candidates["anime_id"]).fillna(0.0)
        values = popularity.to_numpy()
        data = candidates.assign(popularity=values)
        data = data.merge(self.ranker.item_features, left_on="anime_id", right_index=True, how="left")

        # признаки пары по истории и избранному из запроса
        history_rows = pd.DataFrame({"user_id": USER, "anime_id": history_ids})
        favourite_ids = [int(a) for a in favourites]
        favourite_rows = pd.DataFrame({"user_id": USER, "anime_id": favourite_ids}, dtype=int)
        by_pair = pairs.pair_features(candidates, history_rows, favourite_rows, self.ranker.item_features,
                                      self.ranker.links, self.ranker.genres)
        data = data.merge(by_pair, on=["user_id", "anime_id"], how="left")
        logs.table(logger, "признаки CatBoost", data)
        return data

    def rank(self, data: pd.DataFrame) -> np.ndarray:
        """Стадия 2б: балл CatBoost для каждого кандидата.

        :param data: Результат features.
        :returns: Баллы формы (len(data),): чем больше, тем выше.
        """
        columns = data[self.ranker.columns]
        features = anime_catalog.categorical_as_text(columns)
        return self.ranker.model.predict(features)

    def explain(self, anime_id: int, history_ids: list[int]) -> tuple[str, int | None]:
        """Причина показа аниме: связь с историей или самое похожее досмотренное.

        Порядок: продолжение досмотренного → прямая связь → та же франшиза → аниме истории, которое
        retrieval считает самым близким (у EASE - с наибольшим весом к кандидату).

        :param anime_id: Аниме ленты.
        :param history_ids: anime_id досмотренного из каталога.
        :returns: (текст причины, anime_id из истории, на которое она ссылается).
        """
        history_set = set(history_ids)
        templates = {"sequel": "Продолжение «{}»", "related": "Связано с «{}»", "franchise": "Из франшизы «{}»"}
        anime_id = int(anime_id)
        own_links = self.links_to.get(anime_id, [])

        # связи с историей по силе: продолжение, прямая связь, франшиза
        for link, template in templates.items():
            for source, kind in own_links:
                if kind == link and source in history_set:
                    title = self.title(source)
                    return template.format(title), source

        # иначе - самое близкое аниме истории по retrieval
        columns = [self.column_of[a] for a in history_ids]
        candidate = self.column_of[anime_id]
        position = self.retrieval.closest_source(columns, candidate)
        closest = history_ids[position]
        title = self.title(closest)
        return f"Похоже на «{title}»", closest

    def title(self, anime_id: int) -> str:
        """Название аниме для текста причины.

        :param anime_id: Аниме каталога.
        :returns: Русское название, иначе латиницей; если аниме нет в справочнике - id.
        """
        card = self.directory.card(anime_id)
        return card.title if card is not None else str(anime_id)

    def negative_penalty(self, anime_ids: np.ndarray, negatives: Iterable[int]) -> np.ndarray:
        """Понижение кандидатов за близость к негативам пользователя (брошено, низкая оценка).

        Понижение = negative_weight × наибольшая близость кандидата к негативам по retrieval
        (косинус строк EASE); отрицательная («непохоже») считается нулём.

        :param anime_ids: anime_id кандидатов из каталога.
        :param negatives: anime_id негативов; аниме вне каталога не учитываются.
        :returns: Понижение формы (len(anime_ids),); нули, если негативов в каталоге нет.
        """
        negative_ids = self.catalog_history(negatives)
        if not negative_ids or self.negative_weight == 0:
            return np.zeros(anime_ids.size)

        # косинус каждого кандидата с каждым негативом
        candidate_columns = [self.column_of[int(a)] for a in anime_ids]
        negative_columns = [self.column_of[a] for a in negative_ids]
        similarity = self.retrieval.similarity(candidate_columns, negative_columns)

        # близость к самому похожему негативу; «непохоже» не повышает кандидата
        closest = similarity.max(axis=1)
        closest = np.clip(closest, 0.0, None)
        return self.negative_weight * closest

    def sequel_penalty(self, anime_ids: np.ndarray, history_ids: list[int]) -> np.ndarray:
        """Понижение давно вышедших продолжений досмотренного (E19).

        Давно вышедшее продолжение, которого нет в списке, - слабый негатив: пользователь успел бы его
        посмотреть (отзыв друзей, этап 2).

        :param anime_ids: anime_id кандидатов.
        :param history_ids: anime_id позитивов из каталога.
        :returns: Понижение формы (len(anime_ids),) в единицах стандартного отклонения.
        """
        settings = self.rules.settings
        penalty = np.zeros(anime_ids.size)
        if settings.stale_sequel_weight == 0:
            return penalty
        history = set(history_ids)

        ids = anime_ids.tolist()
        for i, anime_id in enumerate(ids):
            # только продолжения досмотренного
            prequels = self.rules.prequels.get(anime_id)
            if not prequels or prequels.isdisjoint(history):
                continue

            # давно вышло, а в списке его нет
            aired = self.aired_on.get(anime_id)
            age_years = (self.today - aired).days / 365.25 if pd.notna(aired) else 0.0
            if age_years >= settings.stale_sequel_years:
                penalty[i] = settings.stale_sequel_weight
        return penalty

    def feed_rules(self, popularity_weight: float) -> FeedRules:
        """Правила ленты из артефактов с заданной силой штрафа за популярность.

        :param popularity_weight: Сила штрафа за популярность (0 в популярной ленте).
        :returns: FeedRules.
        """
        settings = self.rules.settings
        return FeedRules(
            franchise_of=self.rules.franchise_of,
            prequels=self.rules.prequels,
            max_per_franchise=settings.max_per_franchise,
            popularity_weight=popularity_weight,
            theme_of=self.rules.theme_of,
            max_per_theme=settings.max_per_theme,
            max_sequels=settings.max_sequels,
        )

    def candidate_popularity(self, anime_ids: np.ndarray) -> np.ndarray:
        """Возвращает популярность в порядке кандидатов, заполняя пропуски нулями."""
        aligned = self.rules.popularity.reindex(anime_ids)
        values = aligned.fillna(0.0)
        return values.to_numpy()

    def feed_items(self, feed_ids: np.ndarray, candidates: Candidates, history_ids: list[int]) -> list[FeedItem]:
        """Собирает карточки с исходными баллами и причинами в порядке показа.

        :param feed_ids: Идентификаторы после применения правил.
        :param candidates: Кандидаты до применения правил.
        :param history_ids: История в каталоге, пустая для ленты по популярности.
        :returns: Позиции ленты с объяснениями.
        """
        # После перестановки балл находим по идентификатору тайтла.
        ids = candidates.anime_ids.tolist()
        scores = candidates.scores.tolist()
        pairs_by_id = zip(ids, scores, strict=True)
        score_of = dict(pairs_by_id)

        # Для персональной ленты связываем рекомендацию с тайтлом из истории.
        items = []
        for anime_id in feed_ids.tolist():
            card = self.directory.card(anime_id)
            score = score_of[anime_id]
            reason, source = "Популярно у зрителей", None
            if history_ids:
                reason, source = self.explain(anime_id, history_ids)
            item = FeedItem(card=card, score=score, reason=reason, reason_anime_id=source)
            items.append(item)
        return items

    def popular_feed(self, banned: set[int], k: int, completed: Iterable[int] = (),
                     negatives: Iterable[int] = ()) -> Feed:
        """Лента по популярности с правилами ленты: без продолжений к недосмотренному, одна франшиза - раз.

        В выдаче - лента нового пользователя (позитивов в каталоге нет); в симуляции - вариант
        «популярность» A/B-теста.

        :param banned: anime_id, которые нельзя показывать.
        :param k: Длина ленты.
        :param completed: anime_id досмотренного: продолжения к ним разрешены.
        :param negatives: anime_id негативов: похожее на них понижается.
        :returns: Feed со strategy = POPULAR.
        """
        # Исключаем знакомые и уже показанные тайтлы.
        excluded = list(banned)
        allowed = ~np.isin(self.item_ids, excluded)
        anime_ids = self.item_ids[allowed]
        popularity = self.candidate_popularity(anime_ids)
        completed_ids = {int(a) for a in completed}
        penalty = self.negative_penalty(anime_ids, negatives)

        # балл - сама популярность, поэтому штраф за популярность здесь не нужен
        candidates = Candidates(anime_ids, popularity, popularity, penalty)
        rules = self.feed_rules(popularity_weight=0.0)
        feed_ids = rerank(candidates, completed_ids, rules, k=k)

        items = self.feed_items(feed_ids, candidates, history_ids=[])
        return Feed(items=items, strategy=POPULAR, history_used=0)

    def feed(self, history: Iterable[int], exclude: Iterable[int] = (), favourites: Iterable[int] = (),
             k: int | None = None, negatives: Iterable[int] = (), below_mean: Iterable[int] = (),
             shown: Iterable[int] = ()) -> Feed:
        """Лента пользователя (одна страница): retrieval → CatBoost → правила ленты.

        Следующая страница бесконечной ленты - тот же вызов с shown = всё уже показанное в этом заходе:
        показанное не повторяется, кандидаты retrieval берутся глубже (banned растёт с каждой
        страницей).

        :param history: anime_id позитивов (по ним строятся кандидаты и признаки пары).
        :param exclude: Ещё anime_id, которые нельзя показывать (смотрю, в планах, скрытые).
        :param favourites: anime_id избранного.
        :param k: Длина ленты; None - принятая длина из настроек правил (RERANK.feed_length).
        :param negatives: anime_id явных негативов (брошено, низкая оценка): их не показываем,
            похожее на них понижаем.
        :param below_mean: anime_id с оценкой ниже средней пользователя (labels.UserSignals.below_mean).
        :param shown: anime_id, уже показанные на прошлых страницах ленты.
        :returns: Feed: позиции по порядку показа с причинами.
        """
        # Нормализуем историю и исключения до выбора стратегии.
        k = k or self.rules.settings.feed_length
        history = [int(a) for a in history]
        negatives = [int(a) for a in negatives]
        shown = [int(a) for a in shown]
        history_ids = self.catalog_history(history)
        excluded = {int(a) for a in exclude}
        banned = excluded.union(history, negatives, shown)
        history_size = len(history_ids)
        logger.debug(
            "история: %d аниме, из каталога %d, негативов %d, нельзя показывать %d",
            len(history), history_size, len(negatives), len(banned),
        )

        # Без позитивов в каталоге показываем популярную ленту.
        if not history_ids:
            return self.popular_feed(banned, k, negatives=negatives)

        # 1. retrieval: кандидаты EASE
        retrieved = self.retrieve(history_ids, banned, below_mean)

        # 2. ranking: признаки и балл CatBoost
        data = self.features(retrieved, history_ids, favourites)
        scores = self.rank(data)

        # 3. правила ленты поверх порядка CatBoost
        anime_ids = data["anime_id"].to_numpy()
        popularity = self.candidate_popularity(anime_ids)
        penalty = self.negative_penalty(anime_ids, negatives)
        penalty = penalty + self.sequel_penalty(anime_ids, history_ids)
        candidates = Candidates(anime_ids, scores, popularity, penalty)
        rules = self.feed_rules(popularity_weight=self.rules.settings.popularity_weight)
        completed = set(history_ids)
        feed_ids = rerank(candidates, completed, rules, k=k)

        # Возвращаем позиции с объяснениями в порядке показа.
        items = self.feed_items(feed_ids, candidates, history_ids)
        return Feed(items=items, strategy=PERSONAL, history_used=history_size)
