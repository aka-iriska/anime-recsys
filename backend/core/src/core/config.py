import os
from pathlib import Path

# корень бэкенда (uv-проект с data/ и models/): backend/core/src/core/config.py; в контейнере
# пакет установлен в site-packages, поэтому корень задаётся переменной окружения RECSYS_ROOT
BACKEND = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("RECSYS_ROOT", str(BACKEND)))
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
SOURCE = PROCESSED / "shikimori_v1"  # нормализованные таблицы Shikimori
INTERACTIONS = PROCESSED / "interactions_v4"  # протокол оценки: каталог и разбиение пользователей (+ MAL в train)
RANKING_DATA = PROCESSED / "ranking_v5"  # кандидаты для обучения ранжирования: EASE с априором MAL, примеры только Shikimori
POSTERS = DATA / "posters" / "posters.csv"  # ссылки на постеры (shikimori-parse, examples/parse_posters.py)
MODELS = Path(os.environ.get("RECSYS_MODELS", str(ROOT / "models")))  # артефакты итоговых моделей для выдачи

SEED = 42
