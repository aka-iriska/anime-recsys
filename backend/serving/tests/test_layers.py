import ast
from collections.abc import Iterator
from pathlib import Path


def imported_names(path: Path) -> Iterator[str]:
    """Перечисляет абсолютные импорты модуля, включая локальные импорты функций."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    # Приводим обычный импорт и импорт из модуля к полным именам.
    for node in ast.walk(tree):
        if not isinstance(node, (ast.ImportFrom, ast.Import)):
            continue
        prefix = ""
        if isinstance(node, ast.ImportFrom):
            assert not node.level, f"{path}: используйте абсолютный импорт"
            prefix = f"{node.module}."
        for alias in node.names:
            yield prefix + alias.name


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
        forbidden_layers = forbidden.get(layer, ())
        for name in imported_names(path):
            package, _, module = name.partition(".")
            assert package != "training", (path, name)
            if package == "serving":
                dependency = module.split(".")[0]
                assert dependency not in forbidden_layers, (path, name)

            # Домен получает готовые модели без зависимостей от HTTP и CatBoost.
            if layer == "domain":
                assert package not in {"fastapi", "catboost", "httpx", "requests"}, (path, name)
