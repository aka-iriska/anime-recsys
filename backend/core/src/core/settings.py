from __future__ import annotations

from dataclasses import asdict, dataclass

from core import config


@dataclass(frozen=True)
class ProtocolSettings:
    """Протокол оценки: каталог, позитив и разбиение пользователей.

    Любое изменение меняет данные на диске: после него нужна новая версия
    config.INTERACTIONS (interactions_vN) и пересборка, иначе код и данные разойдутся.

    :cvar kept_kinds: Типы аниме, которые могут попасть в каталог.
    :cvar min_completed_per_anime: Аниме попадает в каталог, если его досмотрели не меньше
        стольких train-пользователей.
    :cvar main_positive: Колонка-флаг основного позитива (остальные - контрольные срезы).
        p_liked - политика core.feedback, та же, что в выдаче (с interactions_v3).
    :cvar inherit_split_from: Версия протокола, из которой берутся группы пользователей и каталог;
        None - разбить заново. Наследование сохраняет тех же val/test-пользователей при смене метки.
    :cvar extra_train_from: Папка в data/processed с пользователями другого сайта, которые добавляются
        только в train (с interactions_v4 - mal_v1); None - только Shikimori.
    :cvar extra_user_offset: Сдвиг их user_id, чтобы не пересечься с id Shikimori (у Shikimori меньше 2 млн).
    :cvar feed_source: Сайт, для чьих пользователей строится лента (колонка source). Пользователи
        extra_train_from участвуют только в обучении iALS: примеры CatBoost и популярность считаются
        по feed_source. У пользователей MAL (снимок 2022-03-27) нет аниме новее снимка, и с ними
        новые аниме выглядели бы непопулярными и плохими кандидатами.
    :cvar min_explicit_for_mean: Минимум явных оценок пользователя для флага p_above_mean.
    :cvar min_positives_per_user: Пользователь с меньшим числом позитивов всегда в train.
    :cvar val_user_fraction: Доля оцениваемых пользователей в val.
    :cvar test_user_fraction: Доля оцениваемых пользователей в test.
    :cvar target_fraction: Доля позитивов val/test-пользователя, которая прячется в target.
    :cvar target_rule: Какие аниме нельзя прятать (см. split.pick_targets); пишется в manifest.
    :cvar seed: Зерно случайности разбиения.
    """

    kept_kinds: tuple[str, ...] = ("tv", "movie", "ova", "ona", "special", "tv_special")
    min_completed_per_anime: int = 5
    main_positive: str = "p_liked"
    inherit_split_from: str | None = "interactions_v2"
    extra_train_from: str | None = "mal_v1"
    extra_user_offset: int = 10_000_000
    feed_source: str = "shikimori"
    min_explicit_for_mean: int = 5
    min_positives_per_user: int = 5
    val_user_fraction: float = 0.1
    test_user_fraction: float = 0.1
    target_fraction: float = 0.2
    target_rule: str = "no anime whose direct sequel the user has also completed"
    seed: int = config.SEED


@dataclass(frozen=True)
class RetrievalSettings:
    """Retrieval для ленты: iALS (E05) и число кандидатов для ranking.

    :cvar factors: Длина векторов iALS.
    :cvar alpha: Уверенность просмотра (implicit умножает значение клетки на alpha).
    :cvar regularization: Штраф за размер векторов.
    :cvar iterations: Число чередований «пользователи / аниме».
    :cvar n_candidates: Сколько кандидатов retrieval передаёт в ranking.
    :cvar model: Чем отбирать кандидатов для ranking и в выдаче: "ials" или "ease_mal" (EASE с
        априором MAL, E15; принят по E16).
    """

    factors: int = 128
    alpha: float = 5.0
    regularization: float = 0.01
    iterations: int = 15
    n_candidates: int = 100
    model: str = "ease_mal"


@dataclass(frozen=True)
class EaseSettings:
    """EASE с априором MAL (E15): подобрано на val.

    :cvar regularization: λ обычного EASE на Shikimori (и для столбцов аниме, которых нет в MAL).
    :cvar prior_regularization: λ EASE, обученного только на MAL (априор B0).
    :cvar prior_strength: Сила, с которой столбцы аниме из MAL тянутся к B0.
    :cvar negative_weight: Во сколько раз негатив истории (оценка ниже средней) отталкивает кандидатов.
    """

    regularization: float = 100.0
    prior_regularization: float = 3000.0
    prior_strength: float = 1000.0
    negative_weight: float = 0.5


@dataclass(frozen=True)
class RankingSettings:
    """Ranking: датасет кандидатов и CatBoost (E06-E07).

    :cvar n_folds: На сколько частей делим train-пользователей (iALS каждой части - без неё).
    :cvar min_completed_per_user: Train-пользователь даёт примеры, если позитивов (is_positive) не меньше.
    :cvar iterations: Число деревьев CatBoost.
    :cvar learning_rate: Темп обучения CatBoost.
    :cvar depth: Глубина деревьев CatBoost.
    :cvar loss: Функция потерь CatBoost для ранжирования внутри списка пользователя.
    """

    n_folds: int = 5
    min_completed_per_user: int = 5
    iterations: int = 500
    learning_rate: float = 0.05
    depth: int = 6
    loss: str = "YetiRank"


@dataclass(frozen=True)
class RerankSettings:
    """Правила ленты (E08, serving.rerank): наименьший штраф, при котором с одним аниме на
    франшизу выполняется критерий покрытия итогового списка.

    :cvar feed_length: Длина ленты.
    :cvar max_per_franchise: Не больше стольких аниме одной франшизы; None - без лимита.
    :cvar popularity_weight: Сила штрафа за популярность; 0 - без штрафа.
    :cvar stale_sequel_years: Продолжение досмотренного считается давно вышедшим, если вышло не меньше
        стольких лет назад: пользователь успел бы его посмотреть, но его нет в списке (отзыв друзей, этап 2).
    :cvar stale_sequel_weight: Понижение давно вышедшего продолжения досмотренного в единицах стандартного
        отклонения; 0 - без понижения (E19).
    :cvar taste_count: На сколько вкусов делить историю для квот ленты (serving.tastes); 0 - без квот (E20).
    :cvar min_taste_size: В среднем не меньше стольких аниме истории на вкус: при короткой истории вкусов
        меньше, при одном вкусе квот нет.
    :cvar max_per_theme: Не больше стольких аниме одной темы Shikimori (исэкай, школа...) на странице
        ленты; аниме с несколькими темами занимает место в каждой; None - без лимита. 2 убирает повторы
        3+ раз почти без потери ndcg@10 (E22).
    """

    feed_length: int = 10
    max_per_franchise: int | None = 1
    popularity_weight: float = 0.7
    stale_sequel_years: float = 2.0
    stale_sequel_weight: float = 1.0
    taste_count: int = 0
    min_taste_size: int = 3
    max_per_theme: int | None = 2


@dataclass(frozen=True)
class EvaluationSettings:
    """Оценка: длины списков и критерий успеха итогового списка (E01).

    :cvar ks: Значения k для метрик; 100 - метрика стадии retrieval.
    :cvar accuracy_share: ndcg@10 модели не ниже этой доли от популярности.
    :cvar coverage_factor: coverage@10 модели не меньше, чем во столько раз больше популярности.
    """

    ks: tuple[int, ...] = (10, 20, 100)
    accuracy_share: float = 0.9
    coverage_factor: float = 10.0


@dataclass(frozen=True)
class FeedbackSettings:
    """Политика меток для списка пользователя в выдаче (этап 1, docs/tasks.md).

    :cvar low_score: Оценка от 1 до low_score - явный негатив; 0 - оценки нет.
    :cvar min_explicit_for_mean: Сколько явных оценок нужно, чтобы знать шкалу пользователя
        (негатив «ниже средней», core.feedback.below_mean_mask).
    :cvar negative_weight: Сила понижения кандидата за близость к негативу: из итогового балла
        ленты (в единицах стандартного отклонения) вычитается negative_weight × наибольшая
        близость кандидата к негативам по retrieval (отрицательная считается нулём). Масштаб
        близости зависит от модели: у EASE (косинус строк B) медиана около 0,05, у iALS (косинус
        векторов) около 0,3; 5 подобрано для EASE, для iALS было 2.
    """

    low_score: int = 4
    min_explicit_for_mean: int = 5
    negative_weight: float = 5.0


# принятые решения; обучение читает их отсюда, экспорт пишет их в артефакты выдачи
PROTOCOL = ProtocolSettings()
RETRIEVAL = RetrievalSettings()
EASE = EaseSettings()
RANKING = RankingSettings()
RERANK = RerankSettings()
EVALUATION = EvaluationSettings()
FEEDBACK = FeedbackSettings()


def as_manifest(**groups) -> dict:
    """Настройки в виде словаря для manifest.json, по группе на ключ.

    :param groups: Группы настроек по именам, например protocol=PROTOCOL, retrieval=RETRIEVAL.
    :returns: {имя группы: {поле: значение}}; кортежи превращены в списки (как в JSON).
    """
    result = {}
    for name, group in groups.items():
        fields = asdict(group)
        result[name] = {key: list(value) if isinstance(value, tuple) else value for key, value in fields.items()}
    return result
