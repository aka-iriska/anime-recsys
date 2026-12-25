from __future__ import annotations

from core import config
from training import export
from training.s0_data.sources import download, mal, shikimori
from training.s1_protocol.holdout import prepare
from training.s3_ranker import dataset, model
from training.s4_rerank import sweep
from training.s5_evaluation import feed_metrics, final_test


def run_data() -> None:
    """Скачивает сырые файлы и строит shikimori_v1, mal_v1 и config.INTERACTIONS."""
    # Загружаем файлы и показываем их размеры.
    downloaded = download.download_dataset(config.RAW)
    for name, path in downloaded.items():
        print(f"{name}: {path.stat().st_size:,} bytes")

    # Приводим два источника к общей схеме.
    shikimori.build_dataset()
    mal.build_dataset()

    # Формируем взаимодействия и проверяем разбиение.
    prepare.build_interactions()


def run_validate() -> None:
    """Строит датасет кандидатов, обучает CatBoost и печатает метрики ранкера и ленты на val."""
    # Собираем кандидатов для обучения и валидации.
    dataset.build_candidates()

    # Обучаем ранкер на группах пользователей.
    model.train_and_report()

    # Сравниваем правила на одной и той же выдаче ранкера.
    sweep.sweep_rules()

    # Проверяем метрики готовой ленты.
    feed_metrics.report_feed_metrics()


def run_test() -> None:
    """Один раз считает все стадии на test."""
    final_test.run_final_test()


def run_export() -> None:
    """Собирает артефакты выдачи models/retrieval_v0, models/ranker_v0 и models/rerank_v0."""
    export.export_all()
