import json
import math
import os
import secrets
import subprocess
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from time import perf_counter

from core import config
from core.settings import PROTOCOL
from training.s0_data.sources.shikimori import sha256
from training.s2_candidates.config import CONTENT_SLOTS, EASE, SBERT_REVISION
from training.s3_ranker.config import GRADED_LOSS, RANKING, RECENT_DAYS, TEMPORAL_ITERATIONS

EXPERIMENTS = {
    "candidates": "E23",
    "weights": "E24",
    "ranker": "E25",
    "recency": "E26",
    "content": "E28",
    "sbert": "E28.1",
    "semantic": "E28.2",
}
SERVER = "http://127.0.0.1:5000"
SECRET_NAMES = {
    "admin_password": "postgres_admin_password",
    "tracker_password": "mlflow_db_password",
    "s3_password": "mlflow_s3_password",
}


def prepare_secret(old: Path, new: Path) -> None:
    """Переносит существующий пароль либо создаёт его для первого запуска."""
    for path in (old, new):
        if path.exists() and (not path.is_file() or not path.stat().st_size):
            raise ValueError(f"Проверьте файл {path}")

    # Не выбираем один из двух разных паролей автоматически.
    if new.exists():
        if old.exists() and old.read_bytes() != new.read_bytes():
            raise ValueError(f"Конфликт паролей для {new.name}")
        return

    # При переносе сохраняем пароль уже созданной роли PostgreSQL.
    if old.exists():
        old.rename(new)
        return

    password = secrets.token_hex(32)
    with new.open("x", encoding="ascii") as handle:
        handle.write(password)
    new.chmod(0o600)


def initialize() -> None:
    """Создаёт пароли Docker Compose один раз, сохраняя уже существующие секреты."""
    previous = config.BACKEND / "data" / "mlflow" / "secrets"
    folder = config.BACKEND / "secrets"
    folder.mkdir(parents=True, exist_ok=True)

    # Имена на диске отделены от имён секретов внутри контейнеров.
    for old, new in SECRET_NAMES.items():
        prepare_secret(previous / old, folder / new)

    print(f"Пароли для Compose готовы в {folder}")


def tracking_client():
    """Подключается к серверу MLflow по HTTP без доступа к паролю базы данных."""

    # Загружаем тяжёлую зависимость только при записи эксперимента.
    os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
    mlflow = import_module("mlflow")
    return mlflow.MlflowClient(tracking_uri=SERVER, registry_uri=SERVER)


def experiment_id(client, mode: str) -> str:
    """Объединяет повторные запуски одной команды в эксперименте MLflow."""
    name = f"{EXPERIMENTS[mode]}-{mode}"
    existing = client.get_experiment_by_name(name)
    if existing is not None:
        return existing.experiment_id
    return client.create_experiment(name)


def git_state() -> dict:
    """Фиксирует ревизию и наличие локальных изменений без сохранения содержимого файлов."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=config.BACKEND, text=True)
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=config.BACKEND)
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}
    return {"git_commit": commit.strip(), "git_dirty": bool(status)}


def ranking_parameters(mode: str) -> dict:
    """Собирает настройки CatBoost для временных экспериментов."""
    params = {
        "iterations": TEMPORAL_ITERATIONS,
        "depth": RANKING.depth,
        "learning_rate": RANKING.learning_rate,
        "loss": RANKING.loss,
        "seed": PROTOCOL.seed,
    }

    if mode == "ranker":
        params["alternative_loss"] = GRADED_LOSS
    else:
        params["recent_days"] = RECENT_DAYS

    return params


def parameters(mode: str) -> dict:
    """Выбирает настройки, относящиеся к запущенному сравнению."""
    params = {"dataset": config.SOURCE.name, "command": mode, "seed": config.SEED}

    # Для сравнений на готовом срезе используем даты из его отчёта.
    if mode in {"content", "sbert", "weights"}:
        window = saved_window()
        params.update(window)

    # Фиксируем настройки генераторов кандидатов.
    if mode in {"content", "sbert"}:
        params["content_slots"] = CONTENT_SLOTS
    else:
        params["ease_regularization"] = EASE.regularization
    if mode == "candidates":
        params.update(
            mal=PROTOCOL.extra_train_from,
            prior_strength=EASE.prior_strength,
            prior_regularization=EASE.prior_regularization,
        )

    if mode == "weights":
        params.update(alpha=EASE.alpha, negative_weight=EASE.negative_weight)

    if mode in {"semantic", "sbert"}:
        params["sbert_revision"] = SBERT_REVISION

    # Дополняем параметры только для сравнений ранкера.
    if mode in {"ranker", "recency", "semantic"}:
        ranking = ranking_parameters(mode)
        params.update(ranking)

    return params


def saved_window() -> dict:
    """Читает описание окна B рядом с сохранённой историей E23."""
    path = config.PROCESSED / "ease_v1_window_b" / "metrics.json"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    return window_parameters(summary)


def window_parameters(summary: dict) -> dict:
    """Выделяет параметры из отчёта генератора EASE."""
    return {
        "start_B": summary["start"],
        "end_B": summary["end"],
        "catalog_B": summary["matrix"][1],
        "users_B": summary["evaluated"],
        "targets_B": summary["targets"],
    }


def inputs(mode: str) -> dict:
    """Связывает запуск с версиями источников и сохранённых входов без копирования историй."""
    paths = [config.SOURCE / "manifest.json", config.BACKEND / "uv.lock"]
    window = config.PROCESSED / "ease_v1_window_b"

    if mode == "candidates":
        paths.append(config.PROCESSED / "mal_v1" / "manifest.json")

    if mode in {"content", "sbert", "weights"}:
        paths.append(window / "window.csv")

    if mode in {"content", "sbert"}:
        reference = config.PROCESSED / "e27_reference"
        paths.extend([window / "ease.npy", reference / "catalog.csv", reference / "targets.csv"])

    return {f"{path.parent.name}/{path.name}": sha256(path) for path in paths}


def metric_values(summary: dict) -> dict[str, float]:
    """Преобразует показатели вариантов в колонки MLflow, пропуская неопределённые значения."""
    metrics = {}
    for variant, values in summary.items():
        if not isinstance(values, dict):
            continue
        for key, value in values.items():
            if key in {"reg", "alpha", "penalty"}:
                continue
            if isinstance(value, (int, float)) and math.isfinite(value):
                name = f"{variant}.{key}".replace("@", "_at_")
                metrics[name] = float(value)
    return metrics


def log_inputs(client, run_id: str, mode: str) -> None:
    """До обучения записывает параметры и версии входных файлов."""
    params = parameters(mode)
    hashes = inputs(mode)
    params["dataset_manifest"] = hashes[f"{config.SOURCE.name}/manifest.json"]

    for key, value in params.items():
        client.log_param(run_id, key, value)
    client.log_dict(run_id, hashes, "inputs.json")


def log_results(client, run_id: str, mode: str, result: dict, elapsed: float) -> None:
    """Сохраняет параметры срезов и сводные метрики завершённого расчёта."""
    summary = result.copy()
    details = summary.pop("_params", {})
    if mode == "candidates":
        details = window_parameters(summary)
    for key, value in details.items():
        client.log_param(run_id, key, value)

    # Время учитывает только сам расчёт.
    metrics = metric_values(summary)
    metrics["duration_seconds"] = elapsed
    for key, value in metrics.items():
        client.log_metric(run_id, key, value)

    # Сохраняем исходные имена метрик в отдельном агрегированном отчёте.
    client.log_dict(run_id, summary, "summary.json")


def run(mode: str, action: Callable) -> None:
    """Выполняет одно сравнение и завершает запись даже при ошибке или прерывании."""
    client = tracking_client()
    experiment = experiment_id(client, mode)
    tags = git_state()
    tags["command"] = f"uv run python -m training.main {mode}"

    current = client.create_run(experiment, tags=tags)
    run_id = current.info.run_id
    print(f"MLflow {mode} run_id={run_id}", flush=True)

    # Не подменяем ошибку обучения успешной записью.
    try:
        log_inputs(client, run_id, mode)

        started = perf_counter()
        result = action()
        elapsed = perf_counter() - started

        log_results(client, run_id, mode, result, elapsed)
    except KeyboardInterrupt:
        client.set_terminated(run_id, status="KILLED")
        raise
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise

    client.set_terminated(run_id, status="FINISHED")
