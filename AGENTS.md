# Project instructions

## Collaboration and learning workflow

- The user runs infrastructure commands manually. Before creating infrastructure files, credentials, services or databases, describe the exact paths, ownership and trigger. Explain which configuration line connects each service and what runs only on first initialization. Do not start, migrate or stop services unless explicitly asked.

- Before introducing a technology or infrastructure component, explain its purpose, where it fits, trade-offs, what will change on disk and which services will run. This applies especially to deployment and production, including MLflow Tracking, Model Registry, Airflow, Kafka, ClickHouse and production simulation.
- In the final answer for each such change, list files created or edited by hand and their purpose. Separately list generated files, directories, databases and artifacts, who generates each, when, where, and what belongs in Git. Distinguish project-defined formats (including manifest.json written by our code) from tool defaults. Cover new generated artifacts even when no new technology was added.
- Give a manual walkthrough with the working directory, exact commands, expected output, inspection, restart or rerun, safe shutdown and persistence. Explain what overwrites data, which steps were actually verified and what remains untested.

- Communicate in Russian unless the user asks otherwise. Keep explanations concrete and introduce theory alongside the current implementation step.
- Work one project stage at a time. Before a substantial component, explain the problem it solves, why it is needed, where it fits, and the main trade-offs.
- Preserve the user's learning role: invite the user to implement the central ML logic, then review it before presenting a polished version. Small setup and plumbing tasks may be implemented directly when requested.
- After every new feature or change, teach the user: say what changed (files, functions, data, behaviour), why it was needed (which problem or complaint it fixes and what it trades off), and explain the theory behind it (the model, algorithm, metric, or infrastructure concept), tied to this project's code and data rather than in the abstract.
- Do not generate future stages or a complete repository ahead of the user's progress.
- Ask meaningful design questions only. Avoid trivial recall quizzes; prefer questions that require choosing and defending a modeling, data, or evaluation decision.

## Project layout

- The repository root holds only the two sides of the system and what spans both: `backend/`, `frontend/`, `docs/`, `docker-compose.yml`, `Makefile` (shortcuts for the common commands: `make help`), `README.md`, `AGENTS.md`.
- `backend/` is the uv workspace (`pyproject.toml`, `uv.lock`, `.python-version`, `Dockerfile`) with everything Python and ML: the packages, `notebooks/`, `experiments/`, `data/` and `models/` (the last two are git-ignored).
- Keep all Python code in three installable packages in `backend/`, each organised by domain (DDD-style bounded contexts). Do not put Python files elsewhere:
  - `backend/core` → `core`: shared kernel used by both sides - `config` (paths, seed), `validation`, `catalog` (`rules`: what may be recommended; `anime`: anime attributes and features), `labels` (label policy for a user's list: positive, explicit negative, neutral). Depends only on numpy/pandas.
  - `backend/serving` → `serving`: production inference from exported artifacts - `artifacts`, `recommender` (EASE → CatBoost → rules), `candidates` (EASE retrieval), `rerank`, `directory` (cards, search), `shikimori` (import of a public list by nickname), `api` (FastAPI), `settings` (`ServerSettings`). Depends on `core` only; it must never import `training` or training-only libraries.
  - `backend/training` → `training`: offline work, laid out by funnel stage rather than by domain - `s0_data` (raw → tables), `s1_protocol` (labels, user split, evaluation loop and statistics), `s2_candidates` (EASE retrieval with a MAL prior), `s3_ranker` (candidate dataset, CatBoost), `s4_rerank` (evaluation of feed rules), `s5_evaluation` (feed metrics, one-time test check). A module in `sN_*` may import only `core`, `serving`, modules of its own stage, and modules of stages `< N`; `backend/training/tests/test_stage_imports.py` enforces this. Each stage keeps its own hyperparameters in that stage's `config.py`; `core/settings.py` keeps only what both `training` and `serving` need. `training/main.py` is the single entry point (`python -m training.main {data,validate,test,export}`); a stage module has no `__main__` block of its own. May import `core` and `serving` (artifact format).
- The web feed lives in `frontend/` (static HTML, CSS and JavaScript behind nginx, no build step).
- Each side has its own `Dockerfile` (`backend/Dockerfile`, `frontend/Dockerfile`); `docker-compose.yml` at the root builds both. The backend image installs only `serving` and mounts `backend/models/` read-only.
- Declare dependencies in the package that needs them (`backend/*/pyproject.toml`); notebook tools stay in the workspace `dev` group (`backend/pyproject.toml`). Production installs only the serving package: `uv sync --package serving --no-dev`.
- Keep research and project artifacts outside the packages: notebooks in `backend/notebooks/`, raw and processed data in `backend/data/`, model artifacts in `backend/models/`, experiment records in `backend/experiments/`, and design notes in `docs/` at the root.
- Use notebooks for exploration, visualizations, and written findings. Put reusable pipeline and model code in the package; notebooks import it directly (`from training.s2_candidates import ease`).
- One notebook per stage, named after that stage. A notebook records the decision actually taken against its baseline (the policy or model now in `training`'s code and in `core`/stage `config.py`), not a comparison of every approach that was tried and rejected; a rejected approach belongs in the experiment's commit message or `backend/experiments/README.md`, not in a kept notebook.
- Manage Python dependencies through `uv` and `pyproject.toml`; do not add the local project itself as a third-party dependency.

## Code style

- No documentation at the top of a file (no module docstrings, no header comments): a Python file starts straight with its imports. Explanations of a stage belong in the notebook or in `docs/`.
- Every function gets a docstring in Russian, preferably one sentence. If parameters or a result need explaining, add a short paragraph if needed, then `:param name: Описание.` for every parameter and `:returns: ...` for the result. For a class, describe its attributes with `:cvar name: Описание.`. Example:

  ```python
  def popularity_by_fold(table: pd.DataFrame, users: dict[int, dict]) -> pd.DataFrame:
      """log(1 + число train-зрителей аниме) отдельно для каждой части без её пользователей.

      Для train-пользователей части f популярность считается по всем train-пользователям,
      кроме части f. Для val (fold = -1) - по всем train-пользователям.

      :param table: Таблица взаимодействий из interactions_v0.
      :param users: Результат rd.split_train_users (у кого какая часть).
      :returns: DataFrame с колонками fold, anime_id, popularity.
      """
  ```
- Keep complexity low: each function does one piece of business logic. Prefer small functions; add classes only when a component has useful persistent state or a clear interface.
- Separate logical blocks inside a function with a blank line, and put a one-line comment before each step of an algorithm saying what it does.
- Prefer flat, readable code: more local variables, fewer nested calls, one step per line with a named intermediate variable (write `model = fit_als(confidence, factors)` then `make_als_ranker(model, ...)`, not `make_als_ranker(fit_als(confidence, factors), ...)`).
- Do not write long dashes (— or –) in code, comments, docstrings or docs; write what is easy to type on a keyboard: `-`.
- Keep imports sorted and clean by ruff rules (isort `I`, unused imports `F401`): `uvx ruff check --select I,F401 --fix`.

## Data handling

- Treat the Hugging Face dataset `kdduha/shikimori-recsys` as the initial source. Pin its revision for reproducible downloads and keep original files unchanged in `backend/data/raw/`.
- Keep downloaded datasets and generated model artifacts out of Git unless the user explicitly decides to publish them. Never commit access tokens or credentials.
- Validate schemas, missing values, duplicate user-anime pairs, unknown anime IDs, score ranges, and interaction counts before modeling.
- Interpret `score=0` as no explicit rating, not dislike. A missing user-anime row is unknown, not a negative label. Preserve viewing progress as a separate signal.
- Dataset audit found 67,071 rates from 1,151 users, 38,942 zero scores (58.06%), 1,616 rate rows (2.41%) without matching anime metadata, six duplicate user-anime pairs, and one duplicate anime ID. Re-check these facts if the source revision changes.
- Observed `createdAt` values cluster between 2025-11-07 and 2026-02-23; many users have nearly all rows on a single day. Do not use these fields for temporal train/test splitting unless their event-time meaning is validated.
- Prevent temporal and feature leakage: every training or ranking feature must be available at the simulated recommendation time.

## Modeling and evaluation

- Keep the product task as personalized Top-K anime recommendation. Rating prediction may be an internal signal, not the end product.
- State the positive-label policy explicitly before constructing training examples. Keep positive, explicit negative, and unknown interactions distinct.
- Start with simple baselines, including random and popularity ranking, before collaborative filtering or more complex models.
- Compare models on the same users, candidate catalog, split, and metrics. Report Recall@K or HitRate@K, NDCG@K, and catalog coverage where appropriate.
- Treat offline ranking metrics as proxies. Do not claim online product improvement without impression and outcome logs or a real experiment.
- Keep each experiment's hypothesis, conclusions, and analysis in its notebook; `backend/experiments/README.md` is an index with data/split, the change, key metrics, and a link to the notebook. Update `docs/system_design.md` when assumptions change.

## Implementation and reporting

- Always read the code from disk right before changing it, not from memory or an earlier read: the user edits files too, so only the version on disk is current.
- Never commit yourself. When a change is ready, suggest a commit message following Conventional Commits (`feat: ...`, `fix: ...`, `refactor: ...`, `docs: ...`).
- Make changes only for the current stage and explain the input, output, data shapes, and relevant computational cost.
- Run commands from `backend/` (`cd backend`, or `uv run --project backend` from the root); run the training pipeline with `uv run python -m training.main {data,validate,test,export}`. State exactly what command to run and what output to expect.
- Do not claim data, code, or metrics have been checked unless they were actually inspected or run.
- Frontend work and a GitHub demo video are later product tasks; first establish a reproducible data and offline evaluation pipeline.
