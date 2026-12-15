# Перестройка, часть 1: чистка и раскладка по этапам - план реализации

> **Для исполнителя:** выполнять по задачам, отмечая шаги (`- [ ]`). Коммиты делает пользователь: в конце
> задачи предложить сообщение коммита, самому не коммитить (AGENTS.md).

**Цель:** убрать из репозитория неиспользуемый код и эксперименты и разложить обучение по этапам воронки,
не меняя поведения системы.

**Архитектура:** `serving` (выдача) и `core` (общее для обучения и выдачи) остаются отдельными пакетами;
`training` раскладывается на папки этапов `s0_data` → `s1_protocol` → `s2_candidates` → `s3_ranker` →
`s4_rerank` → `s5_evaluation` с одной точкой входа `training/main.py`. Этап импортирует только этапы с меньшим
номером. Новые метки, окна по времени и метрики - часть 2, отдельным планом после этой.

**Стек:** Python 3.12, uv workspace, pandas, numpy, scipy, CatBoost, FastAPI, pytest, ruff, pylint.

**Спецификация:** `docs/redesign_plan.md` (разделы «Что остаётся из моделей и правил», «Раскладка кода»,
«Ноутбуки и эксперименты», «Порядок работы», шаг 2).

## Общие ограничения

- Поведение не меняется: ленты, баллы, метрики `final_test` и содержимое артефактов до и после совпадают.
- Код по AGENTS.md: файл начинается с импортов; докстринг на русском у каждой функции (`:param`, `:returns`, `:cvar`);
  пустая строка между блоками и комментарий перед шагом; локальные переменные вместо вложенных вызовов;
  без длинных тире; `uvx ruff check --select I,F401 --fix`; pylint 10/10.
- Перед правкой файла - прочитать его с диска.
- Этап `sN` импортирует только `core`, `serving` и этапы `s0`..`s(N-1)`.
- API (`/feed`, `/search`, `/info` и др.) и фронт не меняются.

**Отступление от спецификации (решение исполнителя):** папка `s1_labels` из спецификации названа `s1_protocol`.
Кроме меток и разбиения в неё входят случаи оценки, метрики списка и бутстреп: ими пользуются этапы 2-5, а
этап не может импортировать этап с большим номером. Это и есть протокол оценки (конспект, вопросы 12-16).

## Что проверяет ревью

- Модуль после переезда импортирует этап с большим номером - нарушение правила этапов. Тест
  `training/tests/test_stage_imports.py` (задача 5) проверяет импорты всех файлов этапов.
- Остался вызов удалённого (iALS, вкусы, симуляция) в ветке, которую тесты не проходят, например в
  `export` или `final_test`. Проверка - полный прогон `export` и `test` в задаче 6.
- `models/rerank_v0/settings.json` содержит ключи `taste_count`, `min_taste_size`, которых больше нет в
  `RerankSettings`: старые артефакты перестанут читаться. Задача 2 переэкспортирует артефакты; тест
  `test_load_rerank_ignores_unknown_keys` фиксирует, что лишние ключи не роняют загрузку.
- Ноутбуки удалены, но их пути остались в `Makefile`, `README.md`, `AGENTS.md`, `docs/*.md`. Задача 5 -
  поиск по репозиторию старых путей.
- Цели `Makefile` вызывают модули, которых больше нет. Задача 5 - каждая цель запускается или удаляется.

---

### Задача 0: точка отката и эталон

**Файлы:**
- Создать (вне репозитория): `C:\Users\troti\AppData\Local\Temp\claude\s\371082260217\scratchpad\baseline.py`

- [ ] **Шаг 1: попросить пользователя закоммитить текущее состояние** (E19-E22 не в git). Без коммита дальше
  не идти: удаление незакоммиченных ноутбуков 15-18 необратимо.

- [ ] **Шаг 2: написать `baseline.py <out_dir>`**: загружает `Recommender.load()` и сохраняет в `<out_dir>/feeds.json`
  ленты (anime_id, score, reason) для пяти фиксированных историй: `[1, 205, 30, 47, 43]`, `[5114, 9253, 11061]`,
  `[20]`, `[]`, `[1535, 16498, 1575, 30276, 31964, 32281]`, каждая - страница 1 и страница 2 (`shown` = страница 1).
  Копирует `backend/models/` в `<out_dir>/models/`.

- [ ] **Шаг 3: снять эталон**
  Run: `uv run --project backend python -I -X utf8 <scratchpad>\baseline.py <scratchpad>\before`, затем
  `uv run --project backend python -m training.pipelines.final_test > <scratchpad>\before\final_test.txt`.
  Expected: `feeds.json` с 10 лентами, `final_test.txt` с таблицей стадий.

### Задача 1: только EASE в выдаче и обучении

**Файлы:**
- Изменить: `backend/serving/src/serving/retrieval.py` - удалить `ALS`, `AlsParams`, `AlsRetrieval`, протокол
  `Retrieval` и `unit_rows`, если их больше никто не использует; `load_retrieval` возвращает `EaseRetrieval`.
- Изменить: `backend/serving/src/serving/recommender.py` - тип `EaseRetrieval` вместо `Retrieval`.
- Изменить: `backend/core/src/core/settings.py` - в `RetrievalSettings` остаётся только `n_candidates`.
- Изменить: `backend/training/src/training/retrieval/final.py` - удалить `fit_als_retrieval` и ветку iALS.
- Изменить: `backend/training/src/training/ranking/dataset.py` - удалить `fit_without`, `ials_fitter`,
  `make_fitter`; `build()` без параметра `model` всегда строит кандидатов EASE с MAL.
- Удалить: `backend/training/src/training/retrieval/{als,svd,item_knn,transfer,prior_als,negatives,sources}.py`,
  `backend/training/tests/test_item_knn.py`, `backend/training/tests/test_transfer_models.py`,
  папку `backend/models/als_v0/`.
- Изменить: `backend/serving/tests/test_retrieval.py` - убрать тесты iALS.
- Изменить: `backend/training/pyproject.toml` - убрать `implicit`, если его больше не импортирует ни один файл.

**Интерфейсы:**
- Даёт: `serving.retrieval.load_retrieval(path) -> tuple[EaseRetrieval, np.ndarray, pd.DataFrame]`;
  `training.retrieval.final.fit_retrieval(table, catalog, everyone) -> tuple[EaseRetrieval, np.ndarray]`.

- [ ] **Шаг 1:** удалить файлы и правки выше.
- [ ] **Шаг 2:** `rg -n "als|ALS|implicit|item_knn|svd|transfer|prior_als|negatives|sources" backend --glob "*.py" --glob "*.toml"`
  Expected: совпадения только в словах, не относящихся к удалённому (например `false`, `totals`), - каждое просмотреть.
- [ ] **Шаг 3:** `uv run --project backend pytest backend -q` - Expected: все тесты проходят.
- [ ] **Шаг 4:** предложить коммит `refactor: drop iALS, SVD, item-kNN and transfer experiments, serve EASE only`.

### Задача 2: без квот по вкусам и симуляции

**Файлы:**
- Удалить: `backend/serving/src/serving/tastes.py`, `backend/serving/tests/test_tastes.py`,
  `backend/serving/tests/test_page_tastes.py`.
- Изменить: `backend/serving/src/serving/recommender.py` - удалить `history_tastes`, `candidate_tastes`,
  `page_taste_slots` и ветку квот в `feed`.
- Изменить: `backend/serving/src/serving/rerank.py` - `Candidates` без `tastes`, `taste_slots`;
  `pick_with_limits(order, franchises, k, max_per_franchise, themes=None, max_per_theme=None)`.
- Изменить: `backend/core/src/core/settings.py` - удалить `taste_count`, `min_taste_size`.
- Изменить: `backend/serving/src/serving/artifacts.py` - `load_rerank` берёт из `settings.json` только поля,
  которые есть в `RerankSettings` (лишние ключи пропускает).
- Удалить: `backend/training/src/training/simulation/`; функцию `simulation_recommender` перенести в
  `backend/training/src/training/evaluation/feed_metrics.py` под именем `train_only_recommender` (тело то же).
- Изменить: `feed_metrics.py` - удалить `taste_coverage`, `COVERAGE_TASTES` и колонки покрытия вкусов в `user_metrics`.
- Изменить: `backend/serving/tests/test_theme_limit.py`, `backend/training/tests/test_feed_metrics.py` под новые сигнатуры.

**Интерфейсы:**
- Даёт: `feed_metrics.train_only_recommender(table, catalog) -> tuple[Recommender, pd.Series]`;
  `serving.rerank.pick_with_limits(order, franchises, k, max_per_franchise, themes=None, max_per_theme=None) -> list[int]`.

- [ ] **Шаг 1: написать падающий тест** в `backend/serving/tests/test_artifacts.py`:

```python
def test_load_rerank_ignores_unknown_keys(tmp_path):
    """Старый settings.json с удалёнными ключами читается, лишние ключи пропускаются."""
    save_small_rerank(tmp_path)  # вспомогательная функция теста: prequels, franchise, popularity, themes по одной строке
    settings = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    settings["taste_count"] = 0
    (tmp_path / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    rules = load_rerank(tmp_path)
    assert rules.settings.max_per_theme == RERANK.max_per_theme
```

- [ ] **Шаг 2:** `uv run --project backend pytest backend/serving/tests/test_artifacts.py -q` - Expected: FAIL
  (`TypeError: unexpected keyword argument 'taste_count'`).
- [ ] **Шаг 3:** правки выше.
- [ ] **Шаг 4:** `uv run --project backend pytest backend -q` - Expected: все тесты проходят.
- [ ] **Шаг 5:** `uv run --project backend python -m training.pipelines.export_models` - переэкспорт,
  `settings.json` без ключей вкусов.
- [ ] **Шаг 6:** предложить коммит `refactor: drop disabled taste quotas and the E10 simulation`.

### Задача 3: без старых экспериментов и неиспользуемых функций

**Файлы:**
- Удалить: `backend/notebooks/01_*.ipynb` ... `18_*.ipynb`, `docs/recsys_playbook.md`.
- Переписать: `backend/experiments/README.md` - заголовок и одна строка: новые эксперименты появятся в части 2
  (`docs/redesign_plan.md`), старые E01-E22 - в истории git до коммита этой задачи.
- Изменить: модули `training`, `serving`, `core` - удалить функции, которые не вызываются из `main()` модулей,
  из `api.py`, из `export_models`, `final_test` и оставшихся тестов (например `ranking.model.ablation`,
  `tune_ranker`, `popularity.make_random_ranker`, `popularity.main`, если они действительно не вызываются).
  Зависимости, которые после этого не импортирует ни один файл (например `optuna`), убрать из `pyproject.toml`.

- [ ] **Шаг 1:** `uvx vulture backend/core/src backend/serving/src backend/training/src --min-confidence 60`
  - список кандидатов на удаление; каждый проверить поиском вызовов (`rg -n "<имя>" backend`).
- [ ] **Шаг 2:** удалить подтверждённое неиспользуемое. Маршруты FastAPI, поля pydantic и dataclass не трогать.
- [ ] **Шаг 3:** `uv run --project backend pytest backend -q` и `uvx vulture ... --min-confidence 60` - Expected:
  тесты проходят, vulture находит только маршруты API и поля моделей.
- [ ] **Шаг 4:** предложить коммит `chore: remove experiment notebooks E01-E22 and unused code`.

### Задача 4: этапы в `training`

**Файлы (переезд, `git mv`, затем правка импортов):**

| Было | Стало |
|---|---|
| `ingestion/download.py` | `s0_data/download.py` |
| `ingestion/build_dataset.py` | `s0_data/shikimori.py` |
| `ingestion/mal.py` | `s0_data/mal.py` |
| `interactions/{labels,split,prepare,store,matrix}.py` | `s1_protocol/{labels,split,prepare,store,matrix}.py` |
| `evaluation/{protocol,metrics,stats}.py` | `s1_protocol/{protocol,metrics,stats}.py` |
| `retrieval/ease.py`, `retrieval/ease_mal.py`, `retrieval/final.py`, `retrieval/popularity.py` | `s2_candidates/ease.py`, `s2_candidates/mal_prior.py`, `s2_candidates/fit.py`, `s2_candidates/popularity.py` |
| `ranking/{dataset,model}.py` | `s3_ranker/{dataset,model}.py` |
| `reranking/evaluate.py` | `s4_rerank/evaluate.py` |
| `evaluation/feed_metrics.py`, `pipelines/final_test.py` | `s5_evaluation/{feed_metrics,final_test}.py` |
| `pipelines/export_models.py` | `export.py` (верх пакета: сборка артефактов из этапов 2-4) |

- Каждый этап получает `config.py` с гиперпараметрами только обучения, перенесёнными из `core/settings.py`:
  `s1_protocol/config.py` - `PROTOCOL`, `EVALUATION`; `s2_candidates/config.py` - `EASE`, `RETRIEVAL`;
  `s3_ranker/config.py` - `RANKING`. В `core/settings.py` остаются `FEEDBACK` и `RERANK` (их читает выдача) и
  `as_manifest`. Если `serving` читает что-то из перенесённого (например `RETRIEVAL.n_candidates`), это поле
  остаётся в `core/settings.py`.
- Создать `backend/training/src/training/main.py`: `argparse` с режимами
  `data` (s0: download, shikimori, mal; s1: prepare), `validate` (s3 dataset → s3 model → s4 evaluate →
  s5 feed_metrics на val), `test` (s5 final_test), `export` (export). Блоки `if __name__ == "__main__"` и
  `main()` в модулях этапов заменяются вызовами из `training/main.py`; функции, которые они вызывали, остаются.
- Удалить пустые старые папки (`ingestion`, `interactions`, `evaluation`, `retrieval`, `ranking`, `reranking`,
  `pipelines`, `simulation`).
- Переименовать `backend/core/src/core/feedback.py` → `labels.py`, `backend/serving/src/serving/retrieval.py`
  → `candidates.py`; тесты - `test_feedback.py` → `test_labels.py`, `test_retrieval.py` → `test_candidates.py`.

**Интерфейсы:**
- Даёт: `python -m training.main {data,validate,test,export}`; пути модулей из таблицы.

- [ ] **Шаг 1: написать падающий тест** `backend/training/tests/test_stage_imports.py`:

```python
def test_stage_imports_only_earlier_stages():
    """Модуль этапа sN импортирует только core, serving и этапы с меньшим номером."""
    violations = []
    for path in STAGES_ROOT.glob("s*_*/*.py"):
        own = stage_number(path.parent.name)
        for imported in training_stage_imports(path):  # номера этапов из строк "from training.sK_..."
            if imported > own:
                violations.append(f"{path.name}: s{imported}")
    assert violations == []


def test_stage_folders_exist():
    """В training ровно шесть папок этапов."""
    names = sorted(p.name for p in STAGES_ROOT.glob("s*_*") if p.is_dir())
    assert names == ["s0_data", "s1_protocol", "s2_candidates", "s3_ranker", "s4_rerank", "s5_evaluation"]
```

- [ ] **Шаг 2:** `uv run --project backend pytest backend/training/tests/test_stage_imports.py -q` - Expected: FAIL (папок нет).
- [ ] **Шаг 3:** переезд по таблице, правка импортов во всех файлах и тестах, `training/main.py`.
- [ ] **Шаг 4:** `uv run --project backend pytest backend -q` - Expected: все тесты проходят, в том числе оба новых.
- [ ] **Шаг 5:** `uvx ruff check --select I,F401 --fix backend` и
  `uv run --project backend --with pylint pylint backend/core/src backend/serving/src backend/serving/tests backend/training/src backend/training/tests`
  - Expected: ruff без ошибок, pylint 10.00/10.
- [ ] **Шаг 6:** предложить коммит `refactor: lay out training by funnel stages s0-s5 with one entry point`.

### Задача 5: команды и документы под новую раскладку

**Файлы:**
- Изменить: `Makefile` - цели `data`, `validate`, `test`, `export`, `api`, `web`, `up`, `down`, `test-code`
  (бывшая `test`, pytest), `lint`, `posters`, `install`; удалить `mal`, `ranking-data`, `retrieval`, `ranking`,
  `rerank`, `final-test`, `simulate`, `feed-metrics`. `web` - порт 8080 (3000 сейчас в зарезервированном
  Windows диапазоне 2965-3064). Комментарии без декоративных разделителей `# ----------`.
- Изменить: `AGENTS.md` - раздел «Project layout»: `training` по этапам `s0`-`s5`, правило импорта этапов,
  `training/main.py` - единая точка входа, `config.py` этапа; правило экспериментов: ноутбук на этап, принятое
  решение против бейзлайна, без сравнения отвергнутого.
- Изменить: `README.md`, `docs/system_design.md`, `docs/tasks.md` - только пути модулей и команды (содержание
  этих документов переписывается в части 2).

- [ ] **Шаг 1:** `rg -n "training\.(ingestion|interactions|evaluation|retrieval|ranking|reranking|pipelines|simulation)|serving\.retrieval|core\.feedback|notebooks/(0|1)[0-9]_|recsys_playbook|make (retrieval|ranking|rerank|final-test|simulate|feed-metrics|ranking-data|mal)" --glob "!*.ipynb"`
  - Expected после правок: ни одного совпадения.
- [ ] **Шаг 2:** `make help` - Expected: список новых целей; каждую цель, кроме `up`, `down`, `posters`, запустить
  с `--dry-run` (`make -n <цель>`) и убедиться, что модуль существует.
- [ ] **Шаг 3:** предложить коммит `docs: update commands and layout rules for stage folders`.

### Задача 6: проверка, что поведение не изменилось

- [ ] **Шаг 1:** `uv run --project backend python -m training.main export`, затем `baseline.py <scratchpad>\after`
  и `uv run --project backend python -m training.main test > <scratchpad>\after\final_test.txt`.
- [ ] **Шаг 2: сравнить**:
  - `feeds.json` before/after: те же anime_id в том же порядке, баллы совпадают до 1e-9, те же причины;
  - `final_test.txt`: те же числа;
  - `models/retrieval_v0/weights.npy`: `np.allclose(before, after, atol=1e-9)`; все `.csv` и `.json`
    артефактов, кроме `manifest.json` (дата сборки), совпадают по содержимому; `rerank_v0/settings.json`
    отличается только удалёнными ключами `taste_count`, `min_taste_size`;
  - CatBoost: одинаковые предсказания на `models/ranker_v0/item_features.csv` для лент из `feeds.json`
    (уже покрыто сравнением баллов).
  Expected: всё совпадает. Расхождение - найти причину до перехода к части 2.
- [ ] **Шаг 3:** `uv run --project backend pytest backend -q`, ruff, pylint - Expected: зелёное.
- [ ] **Шаг 4:** обновить `docs/redesign_plan.md`: шаг 2 «Порядок работы» отмечен выполненным; написать план
  части 2 (метки, окна, метрики, `system_design.md`, ноутбуки 01-05).
