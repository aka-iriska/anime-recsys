import logging

from core import logs


def test_enable_reuses_handler_and_resolves_level(monkeypatch) -> None:
    """Повторная настройка меняет уровень и сохраняет единственный обработчик."""
    # Изолируем тест от реальных логгеров приложения.
    logger = logging.getLogger("test_core_logging")
    monkeypatch.setattr(logs, "PACKAGES", (logger.name,))
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "level", logging.NOTSET)
    monkeypatch.setattr(logger, "propagate", True)
    monkeypatch.setenv("RECSYS_LOG_LEVEL", "debug")

    logs.enable()
    assert logger.level == logging.DEBUG
    assert not logger.propagate

    # Явное значение важнее окружения, для опечатки действует INFO.
    logs.enable(logging.WARNING)
    assert logger.level == logging.WARNING
    logs.enable("wrong")
    assert logger.level == logging.INFO
    assert len(logger.handlers) == 1
