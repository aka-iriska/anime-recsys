from pathlib import Path

from serving.domain.recommender import Recommender
from serving.infrastructure.artifacts import (
    RANKER_ARTIFACTS,
    RERANK_ARTIFACTS,
    RETRIEVAL_ARTIFACTS,
    load_manifest,
    load_ranker,
    load_rerank,
)
from serving.infrastructure.retrieval import load_retrieval


def load_recommender(
    retrieval_path: Path = RETRIEVAL_ARTIFACTS,
    ranker_path: Path = RANKER_ARTIFACTS,
    rerank_path: Path = RERANK_ARTIFACTS,
) -> Recommender:
    """Собирает рекомендатель из трёх наборов артефактов.

    :param retrieval_path: Папка retrieval и справочника аниме.
    :param ranker_path: Папка CatBoost.
    :param rerank_path: Папка правил ленты.
    :returns: Готовый Recommender.
    """
    # Загружаем модели и правила ленты.
    retrieval, item_ids, anime = load_retrieval(retrieval_path)
    ranker = load_ranker(ranker_path)
    rules = load_rerank(rerank_path)

    # Передаём сведения о версиях для ручки /info.
    manifests = {path.name: load_manifest(path) for path in (retrieval_path, ranker_path, rerank_path)}
    return Recommender(retrieval, item_ids, anime, ranker, rules, manifests)
