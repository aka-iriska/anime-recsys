# Частые команды проекта. Запуск из корня репозитория: make <цель>; список целей - make help.
# Python-команды идут через uv-проект backend/ (uv run --project backend), поэтому cd не нужен.

UV := uv run --project backend
TRAIN := $(UV) python -m training.main
TRACKING := docker compose -f backend/compose.tracking.yml
PARSER ?= ../../shikimori-parse  # репозиторий shikimori-parse (для постеров)

.DEFAULT_GOAL := help
.PHONY: help install data validate test export posters test-code lint api web up down
.PHONY: tracking-init tracking-build tracking-up tracking-ps tracking-logs tracking-stop tracking-sql pg-init pg-import pg-sql

tracking-init: ## перенести пароли или создать их при первой установке
	$(TRAIN) tracking-init

tracking-build: ## собрать образ MLflow
	$(TRACKING) build mlflow

.PHONY: tracking-recreate-postgres
tracking-recreate-postgres: ## переподключить секреты PostgreSQL с сохранением тома
	$(TRACKING) up -d --force-recreate --no-deps --wait postgres

tracking-up: tracking-init ## собрать и запустить PostgreSQL, S3 и MLflow
	$(TRACKING) up -d --build --wait

tracking-ps: ## показать состояние контейнеров
	$(TRACKING) ps

tracking-logs: ## читать журнал сервера MLflow
	$(TRACKING) logs -f mlflow

tracking-stop: ## остановить сервер и PostgreSQL с сохранением томов
	$(TRACKING) stop

tracking-sql: ## открыть psql в базе MLflow
	$(TRACKING) exec postgres psql -U tracker -d mlflow

pg-init: ## создать отдельную базу для CSV в существующем PostgreSQL
	$(TRACKING) exec -T postgres psql -X -v ON_ERROR_STOP=1 -U postgres -d postgres < backend/training/infra/datasets.sql

pg-import: pg-init ## загрузить CSV, например make pg-import DATASET=processed/shikimori_v1
	$(TRAIN) csv-import $(if $(DATASET),--dataset "$(DATASET)")

pg-sql: ## открыть psql в базе Shikimori
	$(TRACKING) exec postgres psql -U dataset_loader -d shikimori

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
