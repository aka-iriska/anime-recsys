import ast
from pathlib import Path


def test_layer_dependencies() -> None:
    """Запрещает обратные зависимости между слоями и импорт обучения в выдаче."""
    root = Path(__file__).parents[1] / "src" / "serving"
    forbidden = {
        "domain": {"api", "infrastructure"},
        "infrastructure": {"api"},
        "api": set(),
    }

    # Проверяем также локальные импорты внутри функций.
    for path in root.rglob("*.py"):
        layer = path.relative_to(root).parts[0]
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom):
                assert not node.level, f"{path}: используйте абсолютный импорт"
                names = [f"{node.module}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue

            # Домен получает готовые модели без зависимостей от HTTP и CatBoost.
            for name in names:
                package, _, module = name.partition(".")
                assert package != "training", (path, name)
                if package == "serving":
                    assert module.split(".")[0] not in forbidden.get(layer, set()), (path, name)
                if layer == "domain":
                    assert package not in {"fastapi", "catboost", "httpx", "requests"}, (path, name)
