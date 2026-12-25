from __future__ import annotations

import logging

import pandas as pd

from core import logs
from training.s1_protocol import stats
from training.s3_ranker import model as rk
from training.s4_rerank.config import FRANCHISE_LIMITS, POPULARITY_WEIGHTS, K
from training.s4_rerank.evaluate import (
    Criterion,
    RerankContext,
    build_feeds,
    criterion_thresholds,
    feed_metrics,
    load_context,
    score_val,
)

logger = logging.getLogger(__name__)


def grid_variants(limits, weights) -> list[tuple[bool, int | None, float]]:
    """Варианты сетки: CatBoost без правил, только «сначала приквел», затем лимит × штраф.

    :param limits: Значения лимита франшизы.
    :param weights: Значения силы штрафа за популярность.
    :returns: Список (require_prequel, max_per_franchise, popularity_weight).
    """
    variants = [(False, None, 0.0), (True, None, 0.0)]
    for limit in limits:
        for weight in weights:
            # «только приквел» уже есть второй строкой
            if (limit, weight) != (None, 0.0):
                variants.append((True, limit, weight))
    return variants


def sweep(scored: pd.DataFrame, context: RerankContext, criterion: Criterion,
          limits=FRANCHISE_LIMITS, weights=POPULARITY_WEIGHTS) -> pd.DataFrame:
    """Сравнение правил: лимит франшизы × штраф за популярность против порядка CatBoost.

    Первая строка - порядок CatBoost без правил, вторая - только «сначала приквел»; дальше
    сетка, во всех её точках правило «сначала приквел» включено.

    :param scored: Результат score_val.
    :param context: Результат load_context.
    :param criterion: Результат criterion_thresholds.
    :param limits: Значения лимита франшизы.
    :param weights: Значения силы штрафа за популярность.
    :returns: DataFrame: строка - вариант правил, колонки - ndcg@10, парная разница с CatBoost
        и её интервал, свойства выдачи (FeedSummary) и выполнение критерия.
    """
    rows = []
    reference = None
    for require_prequel, limit, weight in grid_variants(limits, weights):
        # ленты по правилам и их метрики
        feeds = build_feeds(scored, context, limit, weight, require_prequel)
        per_user, summary = feed_metrics(feeds, context)
        ndcg = per_user[f"ndcg@{K}"]

        # порядок CatBoost без правил (первый вариант) - опорная линия для парных разниц
        if reference is None:
            reference = ndcg
        compared = stats.compare(ndcg, reference)
        row = {
            "сначала приквел": "да" if require_prequel else "нет",
            "лимит франшизы": "нет" if limit is None else limit,
            "штраф за популярность": weight,
            f"ndcg@{K}": compared.value.mean,
            "diff": compared.diff.mean,
            "diff_low": compared.diff.low,
            "diff_high": compared.diff.high,
            **summary.as_row(),
            "критерий": criterion.met(compared.value.mean, summary.coverage),
        }
        rows.append(row)
    result = pd.DataFrame(rows)
    logs.table(logger, "сетка правил re-ranking", result, rows=len(result))
    return result


def sweep_rules() -> None:
    """Обучает CatBoost, проходит сетку правил на val и печатает таблицу."""
    data, columns = rk.prepare()
    context = load_context()
    criterion = criterion_thresholds(context)
    scored = score_val(data, columns)
    table = sweep(scored, context, criterion)
    rounded = table.round(4)
    print(f"критерий: ndcg@{K} >= {criterion.ndcg_min:.3f}, coverage@{K} >= {criterion.coverage_min:.3f}")
    print(rounded.to_string(index=False))
