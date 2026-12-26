# MLflow и PostgreSQL на локальной машине

Все команды выполняются в PowerShell из корня проекта. Нужны Docker Desktop с Linux-контейнерами, GNU Make и uv.
Команды выполняет пользователь. Сервисы приложения из корневого Compose работают отдельно.

## Устройство

Имя проекта `shikimori-tracking` задано в `backend/compose.tracking.yml`.
В Docker Desktop это группа с сервисами `postgres`, `s3` и `mlflow`.
Compose добавляет номер экземпляра, например `shikimori-tracking-postgres-1`.

1. При первом запуске PostgreSQL на пустом томе образ выполняет скрипты
   из `/docker-entrypoint-initdb.d/`. В Compose в разделе `postgres.volumes`
   файл `training/infra/init.sql` смонтирован как `10-tracking.sql` только для чтения.
   Наш SQL создаёт роль `tracker` и базу `mlflow`. Изменение SQL при существующем томе
   не обновит базу автоматически.
2. После успешного `pg_isready` Compose запускает контейнер из `training/infra/Dockerfile`.
   В образе установлены MLflow и драйвер psycopg2. Наш блок `command` читает пароль
   из файла Docker Secret в `PGPASSWORD`. Переменная `MLFLOW_BACKEND_STORE_URI`
   задаёт драйвер, пользователя, имя сервиса, порт и базу.
3. `exec mlflow server` заменяет процесс оболочки сервером MLflow. Он создаёт служебные
   таблицы в пустой базе, обслуживает HTTP API и UI. Один рабочий процесс слушает порт
   5000 внутри контейнера. На Windows порт доступен через 127.0.0.1. Аутентификация
   для UI здесь не настроена. Не публикуйте его в интернете.
4. SeaweedFS запускается параллельно с PostgreSQL. `weed mini` использует
   `S3_BUCKET=mlflow` для подготовки бакета в томе `shikimori-tracking_s3data`.
   Сервер MLflow через boto3 проверяет доступ к бакету перед стартом.
   `MLFLOW_S3_ENDPOINT_URL=http://s3:8333` указывает адрес внутри Compose.
   `--serve-artifacts --artifacts-destination s3://mlflow/artifacts` направляет файлы
   через MLflow в бакет. Клиенту обучения достаточно HTTP. Ключ общий для двух
   контейнеров локального стенда. Для внешнего сервиса нужна отдельная роль с ограниченными правами.

Старый том `shikimori-tracking_artifacts` автоматически не переносится и больше не подключён.
Если там были отчёты, сохраните том и скопируйте их в префикс `artifacts/` с теми же
относительными путями до возобновления записи. Без этого старые ссылки через прокси могут не открываться.

## Первый переход со старых путей секретов

Если контейнеры уже работают со старыми путями, сначала выполните `make tracking-stop`.
Проверьте имена файлов в старой или новой папке, не выводя содержимое.

```powershell
Get-ChildItem backend/data/mlflow/secrets,backend/secrets -Name -ErrorAction SilentlyContinue
make tracking-init
Get-ChildItem backend/secrets -Name
make tracking-recreate-postgres
```

`tracking.initialize` переносит `admin_password` в `backend/secrets/postgres_admin_password`
и `tracker_password` в `backend/secrets/mlflow_db_password`. Значения сохраняются.
При новой установке команда генерирует случайные пароли, включая `backend/secrets/mlflow_s3_password`.
Цель `tracking-recreate-postgres` нужна один раз при ошибке старого пути bind.
Она пересоздаёт контейнер с тем же томом `shikimori-tracking_database`.
Не запускайте генерацию взамен потерянных файлов для существующей базы. Сначала
восстановите их из защищённой копии. Изменение файла само по себе пароль роли не изменит.
Каталог исключён из Git и контекста сборки backend. На диске это открытый текст.

## Обычный запуск

```powershell
make tracking-up
make tracking-ps
```

`tracking-up` включает инициализацию секретов, сборку и запуск с ожиданием готовности.
Отдельная сборка доступна через `make tracking-build`. Ожидайте два статуса healthy и S3 в состоянии Up.
Для диагностики используйте `make tracking-logs`, выход из просмотра по Ctrl+C.
Откройте [MLflow](http://127.0.0.1:5000). Команда `make tracking-sql` открывает psql.

```sql
SELECT current_database(), current_user;
\dt
SELECT name, experiment_id FROM experiments;
SELECT run_uuid, status FROM runs ORDER BY start_time DESC LIMIT 5;
\q
```

Для проверки на подготовленных весах E23 и срезе E27 запустите дважды
`uv run --project backend python -m training.main content`.
Вывод содержит два разных run_id. Сравните `ease.recall` и `duration_seconds`
в эксперименте E28-content. Локальные отчёты `data/processed/e28/users.csv` и
`metrics.csv` обновляются при повторном запуске. История запусков остаётся в MLflow.

Для `candidates`, `weights`, `content`, `sbert`, `ranker`, `recency`, `semantic` CLI
включает журнал по умолчанию. При недоступном сервере запуск может прерваться до расчёта.
Для локальной отладки добавьте `--no-track`. Прямые вызовы функций из ноутбука обходят CLI.

До расчёта `tracking.run` создаёт запуск с Git SHA, признаком локальных изменений и командой.
`log_inputs` отправляет параметры и контрольные суммы. После расчёта `log_results`
записывает уточнённые параметры, агрегированные метрики и длительность.
Имена и содержимое `inputs.json` и `summary.json` задаёт наш Python-код.
Метод MLflow `log_dict` сериализует словари и загружает файлы в артефакты запуска.
Веса моделей и записи в Model Registry автоматически не создаются.

## Импорт CSV

Выполняйте после запуска PostgreSQL. Для начала возьмите один готовый снимок.

```powershell
make pg-import DATASET=processed/shikimori_v1
make pg-sql
```

Цель `pg-init` внутри `pg-import` явно передаёт `backend/training/infra/datasets.sql`
в psql. Это работает и на заполненном томе. SQL создаёт отдельную роль `dataset_loader`
и базу `shikimori`, если их ещё нет. Импорт использует локальное подключение внутри
контейнера через Docker Compose, без публикации порта 5432 на Windows.

```sql
\dn
\dt public.*
SELECT count(*) FROM public.users;
SELECT count(*) FROM public.user_anime_rates;
\q
```

Для первой загрузки v1 ожидается 2 000 пользователей и 618 796 оценок и статусов.
После сборки объединённой v2 выполните `make pg-import DATASET=processed/shikimori_v2`.
Без DATASET выбирается папка v2 при наличии, иначе v1. Дождитесь окончания сборки.

Модуль `training.s0_data.postgres` передаёт CSV потоком через COPY во временную таблицу.
Все поля пока text. UPSERT использует ключи из KEYS, пропускает повторы событий и
обновляет оценки по updated_at. Для остальных изменяемых полей побеждает последняя
загрузка, поэтому соблюдайте хронологию. Отсутствие строки не означает удаление.
Транзакция охватывает один файл. При ошибке предыдущие файлы уже загружены.
Старые схемы csv_processed__shikimori_v* остаются нетронутыми. Для наполнения public
заново импортируйте объединённый CSV. Внешние источники выбираются явно, например
`make pg-import DATASET=processed/mal_v1`, с заменой их отдельных таблиц.
Обучение пока читает CSV.

## Остановка и хранение

Остановите сервисы командой `make tracking-stop`, снова запустите через `make tracking-up`.
Не удаляйте тома. Файлы `backend/data/mlflow/mlflow.db` и `backend/data/mlflow/artifacts/`
от ранних локальных проб не используются сервером. Удаление файла базы лишает доступа
к метаданным тех запусков. Перенос в PostgreSQL автоматически не происходит.
