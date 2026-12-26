import sys
from unittest.mock import Mock

import pytest

from training import main, tracking


def test_secrets_are_reused(tmp_path, monkeypatch):
    """Повторный запуск сохраняет независимые пароли PostgreSQL и S3."""
    monkeypatch.setattr(tracking.config, "BACKEND", tmp_path)
    tracking.initialize()
    folder = tmp_path / "secrets"
    passwords = {path.name: path.read_bytes() for path in folder.iterdir()}
    assert set(passwords) == {"postgres_admin_password", "mlflow_db_password", "mlflow_s3_password"}
    assert len(set(passwords.values())) == 3

    tracking.initialize()
    for name, password in passwords.items():
        assert (folder / name).read_bytes() == password


def test_existing_passwords_are_moved(tmp_path, monkeypatch):
    """Пароли активной базы сохраняются при переносе из каталога данных."""
    monkeypatch.setattr(tracking.config, "BACKEND", tmp_path)
    previous = tmp_path / "data" / "mlflow" / "secrets"
    previous.mkdir(parents=True)
    for name in tracking.SECRET_NAMES:
        (previous / name).write_bytes(name.encode())

    tracking.initialize()
    for old, new in tracking.SECRET_NAMES.items():
        assert (tmp_path / "secrets" / new).read_bytes() == old.encode()
        assert not (previous / old).exists()


def test_tracking_by_default(monkeypatch):
    """Обычный запуск сравнения проходит через MLflow."""
    tracked = Mock()
    monkeypatch.setattr(tracking, "run", tracked)
    monkeypatch.setattr(sys, "argv", ["training.main", "content"])
    main.main()
    tracked.assert_called_once_with("content", main.MODES["content"][0])


def test_tracking_is_optional(monkeypatch):
    """При явном отключении трекинга CLI не создаёт соединение с сервером."""
    action = Mock()
    monkeypatch.setitem(main.MODES, "content", (action, "E28"))
    monkeypatch.setattr(sys, "argv", ["training.main", "content", "--no-track"])
    monkeypatch.setattr(tracking, "tracking_client", pytest.fail)
    main.main()
    action.assert_called_once_with()


@pytest.fixture(name="client")
def mock_client(monkeypatch):
    """Имитирует HTTP-клиент, чтобы тестам не требовалась работающая база."""
    api = Mock()
    api.create_run.return_value.info.run_id = "run1"
    monkeypatch.setattr(tracking, "tracking_client", lambda: api)
    monkeypatch.setattr(tracking, "git_state", dict)
    key = f"{tracking.config.SOURCE.name}/manifest.json"
    monkeypatch.setattr(tracking, "inputs", lambda mode: {key: "hash"})
    return api


def test_tracking_logs_summary(client):
    """В журнал попадают агрегаты с различимыми именами вариантов и параметры среза."""
    action = Mock(return_value={
        "base": {"ndcg@10": 0.1}, "both": {"ndcg@10": 0.2, "outside": float("nan")},
        "_params": {"users_B": 10},
    })
    tracking.run("recency", action)
    client.log_param.assert_any_call("run1", "users_B", 10)
    client.log_metric.assert_any_call("run1", "base.ndcg_at_10", 0.1)
    client.log_metric.assert_any_call("run1", "both.ndcg_at_10", 0.2)
    assert client.log_metric.call_count == 3
    client.set_terminated.assert_called_once_with("run1", status="FINISHED")


@pytest.mark.parametrize("error,status", [(ValueError, "FAILED"), (KeyboardInterrupt, "KILLED")])
def test_failure_keeps_original_exception(client, error, status):
    """Сбой и ручная остановка завершают запуск с разными статусами."""
    action = Mock(side_effect=error)
    with pytest.raises(error):
        tracking.run("ranker", action)
    client.set_terminated.assert_called_once_with("run1", status=status)
