# Частые команды проекта. Запуск из корня репозитория: make <цель>; список целей - make help.
# Python-команды идут через uv-проект backend/ (uv run --project backend), поэтому cd не нужен.

UV := uv run --project backend
TRAIN := $(UV) python -m training.main
PARSER ?= ../../shikimori-parse  # репозиторий shikimori-parse (для постеров)

.DEFAULT_GOAL := help
.PHONY: help install data validate test export posters test-code lint api web up down

help: ## список целей
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-14s %s\n", $$1, $$2}'

install: ## окружение backend/.venv: пакеты core, serving, training и инструменты ноутбуков
	uv sync --project backend

data: ## s0: скачивание и сборка shikimori_v1, mal_v1; s1: протокол interactions_v4 (каталог, разбиение)
	$(TRAIN) data

validate: ## s2-s5 на val: датасет кандидатов, CatBoost, правила ленты, метрики ленты
	$(TRAIN) validate

test: ## s5: один раз все стадии на test-пользователях
	$(TRAIN) test

export: ## итоговые retrieval (EASE), CatBoost и данные правил -> backend/models, ~2 минуты
	$(TRAIN) export

posters: ## ссылки на постеры каталога -> backend/data/posters (нужен PARSER=путь к shikimori-parse)
	cd $(strip $(PARSER))/examples && uv run python parse_posters.py --ids "$(CURDIR)/backend/data/processed/interactions_v4/catalog.csv" --output "$(CURDIR)/backend/data/posters"

api: ## API на http://localhost:8000 с перезапуском при правках кода
	$(UV) uvicorn serving.api:app --port 8000 --reload

web: ## страница ленты на http://localhost:8080 (API должен быть запущен: make api)
	$(UV) python -m http.server 8080 --directory frontend

up: ## API и страница в Docker: http://localhost:8000 и http://localhost:3000
	docker compose up --build

down: ## остановить контейнеры
	docker compose down

test-code: ## тесты serving: правила ленты и API на артефактах backend/models
	$(UV) pytest backend -q

lint: ## неиспользуемые импорты и имена (pyflakes)
	uvx pyflakes backend/core backend/serving backend/training
