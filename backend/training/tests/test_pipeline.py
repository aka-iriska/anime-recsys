import sys
from unittest.mock import Mock

import pytest

from training import main, pipeline


def test_validate_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Валидация выполняет четыре шага по порядку без итогового теста и экспорта."""
    # Подменяем операции до запуска команды, чтобы не читать данные и не обучать модели.
    calls = Mock()
    monkeypatch.setattr(pipeline.dataset, "build_candidates", calls.candidates)
    monkeypatch.setattr(pipeline.model, "train_and_report", calls.ranker)
    monkeypatch.setattr(pipeline.sweep, "sweep_rules", calls.rules)
    monkeypatch.setattr(pipeline.feed_metrics, "report_feed_metrics", calls.metrics)
    monkeypatch.setattr(pipeline.final_test, "run_final_test", calls.final_test)
    monkeypatch.setattr(pipeline.export, "export_all", calls.export)
    monkeypatch.setattr(main.logs, "enable", Mock())

    # Проходим через тот же разбор аргументов, что и при запуске в терминале.
    monkeypatch.setattr(sys, "argv", ["training.main", "validate"])
    main.main()

    # Любой дополнительный вызов изменит последовательность.
    steps = [name for name, _, _ in calls.mock_calls]
    assert steps == ["candidates", "ranker", "rules", "metrics"]
