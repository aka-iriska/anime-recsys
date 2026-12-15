from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from core import logs
from core.catalog import anime as anime_catalog
from core.catalog import pairs
from core.settings import FEEDBACK, RETRIEVAL
from serving.artifacts import (
    RANKER_ARTIFACTS,
    RERANK_ARTIFACTS,
    RETRIEVAL_ARTIFACTS,
    RankerArtifacts,
    RerankRules,
    load_manifest,
    load_ranker,
    load_rerank,
)
from serving.directory import AnimeCard, AnimeDirectory
from serving.rerank import Candidates, FeedRules, rerank
from serving.retrieval import Retrieval, load_retrieval
from serving.tastes import group_history, taste_slots

# подробности по шагам; включить: core.logs.enable("DEBUG")
logger = logging.getLogger(__name__)

USER = 0  # у запроса один пользователь; признаки пары считаются по таблицам с user_id
PERSONAL = "personal"  # лента по истории: retrieval (iALS или EASE) → CatBoost → правила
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


class Recommender:
    """Лента по истории пользователя из готовых артефактов, без обучения.

    Три стадии, как в офлайн-оценке (E09, E16): retrieval (iALS или EASE с априором MAL) отбирает
    RETRIEVAL.n_candidates кандидатов, CatBoost переставляет их по признакам пары (считаются только
    по истории из запроса), правила ленты убирают продолжения без приквела, повторы франшиз и тем и
    сдвигают ленту от самых популярных аниме. Библиотек и кода обучения в выдаче нет.
    """

    def __init__(self, retrieval: Retrieval, item_ids: np.ndarray, anime: pd.DataFrame,
                 ranker: RankerArtifacts, rules: RerankRules, manifests: dict[str, dict] | None = None):
        """Готовит модели к выдаче.

        :param retrieval: Стадия 1 (serving.retrieval: AlsRetrieval или EaseRetrieval).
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
        self.links_to = {}
        for row in ranker.links.itertuples(index=False):
            self.links_to.setdefault(int(row.anime_id), []).append((int(row.source), str(row.link)))

        self.directory = AnimeDirectory(anime, rules.popularity)
        self.manifests = manifests or {}

        # сила понижения за близость к негативам; меняется только для сравнения вариантов
        self.negative_weight = FEEDBACK.negative_weight
        logger.debug("retrieval: %s; CatBoost: %d признаков; правила: %s", retrieval.name, len(ranker.columns),
                     rules.settings)

    @classmethod
    def load(cls, retrieval_path: Path = RETRIEVAL_ARTIFACTS, ranker_path: Path = RANKER_ARTIFACTS,
             rerank_path: Path = RERANK_ARTIFACTS) -> Recommender:
        """Загружает артефакты, сохранённые pipelines.export_models.

        :param retrieval_path: Папка retrieval и справочника аниме.
        :param ranker_path: Папка CatBoost.
        :param rerank_path: Папка правил ленты.
        :returns: Готовый Recommender.
        """
        retrieval, item_ids, anime = load_retrieval(retrieval_path)
        ranker = load_ranker(ranker_path)
        rules = load_rerank(rerank_path)
        manifests = {path.name: load_manifest(path) for path in (retrieval_path, ranker_path, rerank_path)}
        return cls(retrieval, item_ids, anime, ranker, rules, manifests)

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
        data = candidates.assign(popularity=popularity.to_numpy())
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
        own_links = self.links_to.get(int(anime_id), [])

        # связи с историей по силе: продолжение, прямая связь, франшиза
        for link, template in templates.items():
            for source, kind in own_links:
                if kind == link and source in history_set:
                    return template.format(self.title(source)), source

        # иначе - самое близкое аниме истории по retrieval
        columns = [self.column_of[a] for a in history_ids]
        candidate = self.column_of[int(anime_id)]
        position = self.retrieval.closest_source(columns, candidate)
        closest = history_ids[position]
        return f"Похоже на «{self.title(closest)}»", closest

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
        (косинус векторов iALS или строк EASE); отрицательная («непохоже») считается нулём.

        :param anime_ids: anime_id кандидатов из каталога.
        :param negatives: anime_id негативов; аниме вне каталога не учитываются.
        :returns: Понижение формы (len(anime_ids),); нули, если негативов в каталоге нет.
        """
        negative_ids = self.catalog_history(negatives)
        if not negative_ids or self.negative_weight == 0:
            return np.zeros(len(anime_ids))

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
        penalty = np.zeros(len(anime_ids))
        if settings.stale_sequel_weight == 0:
            return penalty
        history = set(history_ids)

        for i, anime_id in enumerate(anime_ids.tolist()):
            # только продолжения досмотренного
            watched_prequels = self.rules.prequels.get(anime_id, set()) & history
            if not watched_prequels:
                continue

            # давно вышло, а в списке его нет
            aired = self.aired_on.get(anime_id)
            age_years = (self.today - aired).days / 365.25 if pd.notna(aired) else 0.0
            if age_years >= settings.stale_sequel_years:
                penalty[i] = settings.stale_sequel_weight
        return penalty

    def history_tastes(self, history_ids: list[int], taste_count: int) -> np.ndarray:
        """Делит историю на вкусы - группы похожего по retrieval (serving.tastes).

        Вкусов не больше taste_count и в среднем не меньше RERANK.min_taste_size аниме на вкус.

        :param history_ids: anime_id позитивов из каталога.
        :param taste_count: Наибольшее число вкусов.
        :returns: Вкус каждого аниме истории, форма (len(history_ids),); все нули, если вкус один
            (в том числе при taste_count = 0).
        """
        n_groups = min(taste_count, len(history_ids) // self.rules.settings.min_taste_size)
        if n_groups < 2:
            return np.zeros(len(history_ids), dtype=int)

        # близость аниме истории друг к другу и группы вокруг центров
        columns = [self.column_of[a] for a in history_ids]
        similarity = self.retrieval.similarity(columns, columns)
        return group_history(similarity, n_groups)

    def candidate_tastes(self, anime_ids: np.ndarray, history_ids: list[int], tastes: np.ndarray) -> np.ndarray:
        """Вкус каждого кандидата - вкус аниме истории, из-за которого он в ленте (то же, что в причине показа).

        :param anime_ids: anime_id кандидатов.
        :param history_ids: anime_id позитивов из каталога.
        :param tastes: Результат history_tastes.
        :returns: Вкус каждого кандидата, форма (len(anime_ids),).
        """
        position_of = {anime_id: i for i, anime_id in enumerate(history_ids)}
        result = []
        for anime_id in anime_ids.tolist():
            _, source = self.explain(anime_id, history_ids)
            result.append(tastes[position_of[source]])
        return np.array(result, dtype=int)

    def page_taste_slots(self, history_tastes: np.ndarray, history_ids: list[int], shown: list[int], k: int) -> np.ndarray:
        """Места вкусов на этой странице: доля от всех показанных мест минус уже занятое на прошлых страницах.

        :param history_tastes: Результат history_tastes.
        :param history_ids: anime_id позитивов из каталога.
        :param shown: anime_id, показанные на прошлых страницах.
        :param k: Длина страницы.
        :returns: Мест на вкус, форма (число вкусов,).
        """
        sizes = np.bincount(history_tastes)
        shown_ids = np.array(self.catalog_history(shown), dtype=int)

        # места вкусов на всю ленту до конца этой страницы
        total = taste_slots(sizes, k + len(shown_ids))

        # сколько каждый вкус уже занял на прошлых страницах
        shown_tastes = self.candidate_tastes(shown_ids, history_ids, history_tastes)
        used = np.bincount(shown_tastes, minlength=len(sizes))
        return np.clip(total - used, 0, None)

    def feed_rules(self, popularity_weight: float) -> FeedRules:
        """Правила ленты из артефактов с заданной силой штрафа за популярность.

        :param popularity_weight: Сила штрафа за популярность (0 в популярной ленте).
        :returns: FeedRules.
        """
        settings = self.rules.settings
        return FeedRules(franchise_of=self.rules.franchise_of, prequels=self.rules.prequels,
                         max_per_franchise=settings.max_per_franchise, popularity_weight=popularity_weight,
                         theme_of=self.rules.theme_of, max_per_theme=settings.max_per_theme)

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
        allowed = ~np.isin(self.item_ids, list(banned))
        anime_ids = self.item_ids[allowed]
        popularity = self.rules.popularity.reindex(anime_ids).fillna(0.0).to_numpy()
        completed_ids = {int(a) for a in completed}
        penalty = self.negative_penalty(anime_ids, negatives)

        # балл - сама популярность, поэтому штраф за популярность здесь не нужен
        candidates = Candidates(anime_ids, popularity, popularity, penalty)
        rules = self.feed_rules(popularity_weight=0.0)
        feed_ids = rerank(candidates, completed_ids, rules, k=k)
        score_of = dict(zip(anime_ids.tolist(), popularity.tolist()))
        items = []
        for anime_id in feed_ids:
            card = self.directory.card(anime_id)
            item = FeedItem(card=card, score=score_of[int(anime_id)], reason="Популярно у зрителей", reason_anime_id=None)
            items.append(item)
        return Feed(items=items, strategy=POPULAR, history_used=0)

    def feed(self, history: Iterable[int], exclude: Iterable[int] = (), favourites: Iterable[int] = (),
             k: int | None = None, negatives: Iterable[int] = (), below_mean: Iterable[int] = (),
             shown: Iterable[int] = ()) -> Feed:
        """Лента пользователя (одна страница): retrieval → CatBoost → правила ленты.

        Следующая страница бесконечной ленты - тот же вызов с shown = всё уже показанное в этом заходе:
        показанное не повторяется, кандидаты retrieval берутся глубже, квоты по вкусам считаются
        по всем показанным местам, а не по одной странице.

        :param history: anime_id позитивов (по ним строятся кандидаты и признаки пары).
        :param exclude: Ещё anime_id, которые нельзя показывать (смотрю, в планах, скрытые).
        :param favourites: anime_id избранного.
        :param k: Длина ленты; None - принятая длина из настроек правил (RERANK.feed_length).
        :param negatives: anime_id явных негативов (брошено, низкая оценка): их не показываем,
            похожее на них понижаем.
        :param below_mean: anime_id с оценкой ниже средней пользователя (feedback.UserSignals.below_mean).
        :param shown: anime_id, уже показанные на прошлых страницах ленты.
        :returns: Feed: позиции по порядку показа с причинами.
        """
        k = k or self.rules.settings.feed_length
        history = [int(a) for a in history]
        negatives = [int(a) for a in negatives]
        shown = [int(a) for a in shown]
        history_ids = self.catalog_history(history)
        banned = set(history) | set(negatives) | set(shown) | {int(a) for a in exclude}
        logger.debug("история: %d аниме, из каталога %d, негативов %d, нельзя показывать %d",
                     len(history), len(history_ids), len(negatives), len(banned))
        if not history_ids:
            return self.popular_feed(banned, k, negatives=negatives)

        # 1. retrieval: кандидаты iALS или EASE
        candidates = self.retrieve(history_ids, banned, below_mean)

        # 2. ranking: признаки и балл CatBoost
        data = self.features(candidates, history_ids, favourites)
        scores = self.rank(data)

        # 3. правила ленты поверх порядка CatBoost
        anime_ids = data["anime_id"].to_numpy()
        popularity = self.rules.popularity.reindex(anime_ids).fillna(0.0).to_numpy()
        penalty = self.negative_penalty(anime_ids, negatives)
        penalty = penalty + self.sequel_penalty(anime_ids, history_ids)
        candidates = Candidates(anime_ids, scores, popularity, penalty)

        # квоты по вкусам истории: каждый вкус получает места ленты по своему размеру
        history_tastes = self.history_tastes(history_ids, self.rules.settings.taste_count)
        if history_tastes.max() > 0:
            tastes = self.candidate_tastes(anime_ids, history_ids, history_tastes)
            slots = self.page_taste_slots(history_tastes, history_ids, shown, k)
            candidates = Candidates(anime_ids, scores, popularity, penalty, tastes, slots)
        rules = self.feed_rules(popularity_weight=self.rules.settings.popularity_weight)
        feed_ids = rerank(candidates, set(history_ids), rules, k=k)

        # позиции ленты с причинами
        score_of = dict(zip(anime_ids.tolist(), scores.tolist()))
        items = []
        for anime_id in feed_ids:
            card = self.directory.card(anime_id)
            reason, source = self.explain(anime_id, history_ids)
            item = FeedItem(card=card, score=score_of[int(anime_id)], reason=reason, reason_anime_id=source)
            items.append(item)
        return Feed(items=items, strategy=PERSONAL, history_used=len(history_ids))
