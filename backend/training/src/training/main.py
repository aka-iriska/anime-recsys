from __future__ import annotations

import argparse

from core import logs
from training import pipeline, tracking
from training.s0_data import cohort, postgres, snapshot
from training.s0_data.sources import mramazan
from training.s1_protocol.timeline import expansion
from training.s2_candidates import temporal_eval
from training.s2_candidates.text import content
from training.s3_ranker.timeline import recency, semantic, temporal_groups, temporal_ranker

MODES = {
    "csv-import": (postgres.run, "Обновить Shikimori или загрузить выбранный внешний источник в PostgreSQL"),
    "tracking-init": (tracking.initialize, "Подготовить локальные пароли для PostgreSQL и S3"),
    "data": (pipeline.run_data, "s0-s1  Подготовить таблицы и разбиение по пользователям"),
    "collection": (cohort.run, "s0     Проверить сбор новых пользователей"),
    "snapshot": (snapshot.run, "s0     Собрать проверенный снимок Shikimori v2"),
    "external-audit": (mramazan.run, "s0     Проверить внешние оценки и сопоставить каталоги"),
    "external-dedup": (mramazan.deduplicate, "s0     Удалить повторы и отделить спорные оценки"),
    "freeze": (expansion.run, "s1     Зафиксировать ответы окна B для сравнения"),
    "candidates": (temporal_eval.run, "s2     Оценить кандидатов EASE на временном срезе"),
    "weights": (temporal_eval.compare_weights, "s2     Сравнить веса взаимодействий EASE"),
    "content": (content.run, "s2     Сравнить контентных кандидатов с EASE"),
    "sbert": (content.run_sbert, "s2     Проверить кандидатов Sentence-BERT"),
    "groups": (temporal_groups.run, "s3     Собрать группы кандидатов для CatBoost"),
    "ranker": (temporal_ranker.run, "s3     Оценить ранкер на временных окнах"),
    "recency": (recency.run, "s3     Проверить признаки франшиз и давности"),
    "semantic": (semantic.run, "s3     Проверить семантические признаки"),
    "validate": (pipeline.run_validate, "s2-s5  Обучить ранкер и оценить выдачу на валидации"),
    "test": (pipeline.run_test, "s5     Выполнить однократную итоговую проверку"),
    "export": (pipeline.run_export, "export Сохранить артефакты выдачи"),
}


def main() -> None:
    """Показывает назначение команд и запускает выбранный сценарий."""
    # Описываем команды в порядке прохождения данных.
    parser = argparse.ArgumentParser(description="Подготовка данных, обучение и оценка рекомендаций")
    commands = parser.add_subparsers(dest="mode", required=True, metavar="команда")
    for name, (_, description) in MODES.items():
        command = commands.add_parser(name, help=description, description=description)
        if name == "csv-import":
            command.add_argument("--dataset", help="Путь относительно data, например processed/shikimori_v1")

        if name in tracking.EXPERIMENTS:
            tracking_options = command.add_mutually_exclusive_group()
            tracking_options.add_argument("--no-track", action="store_true", help="Локальная отладка без MLflow")
            tracking_options.add_argument("--track", action="store_true", help=argparse.SUPPRESS)

    # Выполняем только явно выбранную команду.
    args = parser.parse_args()
    action, _ = MODES[args.mode]
    logs.enable()
    if args.mode == "csv-import":
        action(args.dataset)
    elif args.mode in tracking.EXPERIMENTS and not args.no_track:
        tracking.run(args.mode, action)
    else:
        action()


if __name__ == "__main__":
    main()
