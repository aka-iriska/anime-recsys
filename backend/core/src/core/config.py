import os
from pathlib import Path

# корень бэкенда (uv-проект с data/ и models/): backend/core/src/core/config.py; в контейнере
# пакет установлен в site-packages, поэтому корень задаётся переменной окружения RECSYS_ROOT
BACKEND = Path(__file__).resolve().parents[3]
_root = os.environ.get("RECSYS_ROOT")
ROOT = Path(_root) if _root is not None else BACKEND
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
SOURCE = PROCESSED / "shikimori_v1"  # нормализованные таблицы Shikimori
INTERACTIONS = PROCESSED / "interactions_v4"  # протокол оценки: каталог и разбиение пользователей (+ MAL в train)
RANKING_DATA = PROCESSED / "ranking_v5"  # кандидаты EASE с априором MAL для пользователей Shikimori
POSTERS = DATA / "posters" / "posters.csv"  # ссылки на постеры (shikimori-parse, examples/parse_posters.py)

# В контейнере можно указать отдельный каталог артефактов выдачи.
_models = os.environ.get("RECSYS_MODELS")
MODELS = Path(_models) if _models is not None else ROOT / "models"

SEED = 42
