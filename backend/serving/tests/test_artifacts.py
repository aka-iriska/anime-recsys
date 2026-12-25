import json
from pathlib import Path

import pandas as pd

from core.settings import RERANK
from serving.infrastructure.artifacts import load_rerank, save_rerank


def save_small_rerank(path: Path) -> None:
    """Сохраняет минимальный набор артефактов правил ленты: prequels, franchise, popularity, themes по одной строке."""
    prequels = {1: {2}}
    franchise_of = pd.Series(["a"], index=[1])
    popularity = pd.Series([1.0], index=[1])
    themes = pd.DataFrame({"anime_id": [1], "theme_id": [7]})
    save_rerank(path, prequels, franchise_of, popularity, themes, RERANK, {"built_at": "test"})


def test_load_rerank_ignores_unknown_keys(tmp_path):
    """Старый settings.json с удалёнными ключами читается, лишние ключи пропускаются."""
    save_small_rerank(tmp_path)  # вспомогательная функция теста: prequels, franchise, popularity, themes по одной строке
    settings = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    settings["taste_count"] = 0
    (tmp_path / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    rules = load_rerank(tmp_path)
    assert rules.settings.max_per_theme == RERANK.max_per_theme


def test_sequel_limit_supports_old_artifacts_and_explicit_opt_out(tmp_path):
    """Старый артефакт получает общий лимит, явный null отключает его."""
    save_small_rerank(tmp_path)
    path = tmp_path / "settings.json"
    contents = path.read_text(encoding="utf-8")
    settings = json.loads(contents)
    saved_limit = settings.pop("max_sequels")
    assert saved_limit == RERANK.max_sequels

    # В старой версии поля нет.
    legacy = json.dumps(settings)
    path.write_text(legacy, encoding="utf-8")
    rules = load_rerank(tmp_path)
    assert rules.settings.max_sequels == RERANK.max_sequels

    # Для сравнения с прежней выдачей лимит можно отключить явно.
    settings["max_sequels"] = None
    disabled = json.dumps(settings)
    path.write_text(disabled, encoding="utf-8")
    rules = load_rerank(tmp_path)
    assert rules.settings.max_sequels is None
