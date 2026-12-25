from __future__ import annotations

import argparse

from core import config, logs
from training import export
from training.s0_data import cohort, download, mal, mramazan, shikimori
from training.s1_protocol import expansion, prepare
from training.s2_candidates import content, temporal_eval
from training.s3_ranker import dataset, model, recency, semantic, temporal_groups, temporal_ranker
from training.s4_rerank import evaluate
from training.s5_evaluation import feed_metrics, final_test


def run_data() -> None:
    """Скачивает сырые файлы и строит shikimori_v1, mal_v1 и config.INTERACTIONS."""
    downloaded = download.download_dataset(config.RAW)
    for name, path in downloaded.items():
        print(f"{name}: {path.stat().st_size:,} bytes")
    shikimori.build_dataset()
    mal.build_dataset()
    prepare.build_interactions()


def run_validate() -> None:
    """Строит датасет кандидатов, обучает CatBoost и печатает метрики ранкера и ленты на val."""
    dataset.build_candidates()
    model.train_and_report()
    evaluate.sweep_rules()
    feed_metrics.report_feed_metrics()


def run_test() -> None:
    """Один раз считает все стадии на test."""
    final_test.run_final_test()


def run_export() -> None:
    """Собирает артефакты выдачи models/retrieval_v0, models/ranker_v0 и models/rerank_v0."""
    export.export_all()


MODES = {
    "data": run_data,
    "candidates": temporal_eval.run,
    "weights": temporal_eval.compare_weights,
    "groups": temporal_groups.run,
    "ranker": temporal_ranker.run,
    "recency": recency.run,
    "semantic": semantic.run,
    "collection": cohort.run,
    "external-audit": mramazan.run,
    "external-dedup": mramazan.deduplicate,
    "freeze": expansion.run,
    "content": content.run,
    "sbert": content.run_sbert,
    "validate": run_validate,
    "test": run_test,
    "export": run_export,
}


def main() -> None:
    """Запускает выбранный этап, включая проверку кандидатов на временном срезе."""
    parser = argparse.ArgumentParser(description="Этапы обучения: s0_data .. s5_evaluation")
    parser.add_argument("mode", choices=sorted(MODES))
    args = parser.parse_args()

    logs.enable()
    MODES[args.mode]()


if __name__ == "__main__":
    main()
