# OpenCode Instructions — Chatbot Backend Proxy

## Project
FastAPI backend proxy for the **Inscripote** chatbot (Université de Strasbourg). Protects the LLM API key, serves HTML pages embedding the frontend (NPM `@iaat/chatbot`), and provides a Streamlit admin UI for RAG document management and log downloads.

## Setup
- Python 3.13+, env managed by **uv** (project defined in `pyproject.toml`, deps locked in `uv.lock`)
- Install deps: `uv sync` (creates `.venv`, installs the `dev` group too)
- Copy `.env.example` → `.env` and fill in values. **Required:** `API_KEY`, `API_URL`, `MODEL`, `CHATBOT_ACCESS_KEY`, `ADMIN_API_TOKEN`. When `RAG_MODE=true`: `API_BASE` and `RAG_EMBEDDING_MODEL` too.
- Dev server: `uv run uvicorn main:app --reload` (default `http://127.0.0.1:8000`)
- Admin UI (Streamlit): `uv run streamlit run streamlit_app.py` (port 8501, requires FastAPI running)

## Commands
- Tests: `uv run pytest` (discovery restricted to `tests/` via `pytest.ini`)
- Lint: `uv run ruff check .`
- Format: `uv run ruff format .`
- Type check: `uv run ty check .` (uses `ty` — not `mypy`)
- RAG smoke test (offline, local stubs): `uv run python tests/smoke_rag.py`
- Docker: `docker build -t chatbot-fastapi .` then `docker run -p 8000:8000 --env-file .env chatbot-fastapi`
- The project is a uv **virtual** project (no `[build-system]`): uv installs deps only, never builds/installs the `chatbot` package itself.
- No pre-commit hooks.

## Architecture
- **Configuration:** `db/config_store.py` persists dynamic profiles, `profile_slots` and permanent `rag_corpora` in SQLite (schema version 3), with the four historical configuration fields exposed through a compatibility adapter. The published-page persistence (`public_page` table, optimistic concurrency on revision) lives in `db/public_page_store.py`, and the SQLite connection helpers shared by the stores in `db/connection.py`. Initialization runs after `load_dotenv()` and before application module imports. `MAX_PROFILES` alone controls capacity (default: `2`): profile 1 is required, profile 2 is also required when capacity permits, and additional slots are optional. Startup deactivates excess profiles in slot order without deleting settings or corpora. Environment values seed settings only once. Chat requests read a fresh snapshot shared by the proxy and RAG.
  - **Reranker settings:** `RerankerSettings` is a 4-field NamedTuple `(enabled, model, top_n, retrieval_k)`. `retrieval_k` controls the number of candidates sent to the reranker; `top_n` controls the number of results after reranking. The search limit applies in both modes. Reranking defaults to disabled for fresh settings. `build_index` and `validate_new_table` always use `_NO_RERANKER` (reranking disabled) — they never call the external reranker service. The PUT endpoint validates `top_n <= retrieval_k` when `enabled=true`; the GET endpoint returns the stored values without validation, so an inconsistent initial config can be loaded and corrected in the UI.
  - **SQLite migration concurrency:** `_initialize_rag_settings` and `_initialize_profile_reranking` use a fast path (no write lock) when the schema is complete. If a table or column is missing, they take `BEGIN IMMEDIATE`, re-read the schema, then handle all three cases (create table, migrate column, or continue) in one place. `get_profile_slots` calls `_initialize_schema` before opening its read transaction, so a migration triggered during a read does not conflict with the deferred `BEGIN`.
- **Entrypoints:** `main.py` (assembly: config, routers, templates, lifespan). Chat and logs live in dedicated packages:
  - `core/chat.py` — `ChatSettings` (mutable dataclass: `access_key`, `rag_mode`, `api_key`, `api_url`) and `ChatService(settings, rag=None)`: profile resolution (`resolve_selected_profile`), RAG injection (`inject_rag_context`), upstream LLM call (`open_upstream`, `parse_answer`, module-level `close_upstream`, `upstream_error_code`). The RAG module is injected by `main` when `RAG_MODE=true` — never imported here, so agno/lancedb stay unused in proxy mode. Failures raise `ChatServiceError(status_code, detail, log_code)`; nothing reads the environment at import time.
  - `core/chat_logs.py` — `ChatLog` dataclass, CSV constants, log directory and locking: `log_dir()` resolves `LOG_DIR` once per operation and `csv_log_shared_lock(directory)` / `csv_log_exclusive_lock(directory)` take that same `Path`. Also `now_iso`, `log_to_csv`, `render_historical_csv`, `render_rich_csv`, `read_rich_rows`, `log_chat_exchange`. Shared by the chat writer and `api/routes/logs_admin.py`.
  - `api/routes/chat.py` — `create_chat_router(service)` factory: builds the `/api/chat` router with the service captured in handler closures, so re-executing `main` (runpy tests) never reconfigures an already-built application. `main` exposes `chat_settings`, `chat_service`, `chat_router`.
  - `api/streaming.py` — `ChatStreamingResponse` (public, was `_ChatStreamingResponse`): SSE relay with CSV accumulation. Ownership contract: construction transfers the upstream client/response to the response, which closes them shielded and logs exactly once (`stream_with_log`, private `_collect_delta_content`/`_handle_sse_line`).
  - `core/profiles.py` — resolves the active profile and its model and RAG configuration for each chat request.
  - `core/public_page.py` — public page schemas (`PublicPage`, `PageDraft`), validation (`check_page()`, which relies on the bundled image catalog) and template context (`page_context()`). Resolves images, fonts and defaults from the repository’s `static/` directory. The five constants shared with the appearance editor (`FontFamily`/`FONT_FAMILIES`, `IMAGE_LIMIT`, `BLOCK_LIMIT`, `MIN_LOGO_HEIGHT`, `MAX_LOGO_HEIGHT`) live in `shared/page_schemas.py`.
  - `api/routes/public_pages.py` — `PublicPagesSettings` (mutable dataclass: `templates`, `template_context`, `index_template_file`, `customizable_template`, `welcome_message`, `rag_mode`) plus two factories included by `main`: `create_public_pages_router(settings)` (`/`, `/inscripote`, `/accueil_international`, `/accueil_international_en`) and `create_admin_pages_router(settings)` (`GET`/`POST preview`/`PUT /api/admin/public-page` + `GET /api/admin/verify`). Handlers read the settings at request time, so tests patch `main.public_pages_settings` (same pattern as `chat_settings`).
  - `core/async_workers.py` — backend helper for running blocking RAG operations.
  - `core/rag/search.py` — agent construction, conversation logic (`inject_context_with_docs`, `_rewrite_query`, `system_prompt_for`), cache `_profiles` keyed by `(profil, table, model_id)`. Changing a model builds another agent without reindexing; changing a prompt does not rebuild the agent. `get_agent()` returns `(agent, table)`; `inject_context_with_docs()` reserves the table until the search finishes or is cancelled. Reader reservations are process-local: use one backend process per LanceDB directory.
  - `core/rag/index.py` — LanceDB/index management: pointer file `active_index.json` (atomic read/write), table primitives, `build_index`, `validate_new_table`, `bootstrap_if_needed`. Uses `core/rag/contexts.py` for canonical context IDs and managed corpus paths. Cleanup scans all context status files, including first reindexes without a pointer.
  - `core/rag/documents.py` — file/folder operations on corpora (`list_documents`, `add_document`, `replace_document`, `delete_document`, `move_document`, `create_folder`, `delete_folder`), their filename/path validations and the upload limits (`ALLOWED_EXTENSIONS`, `MAX_UPLOAD_SIZE*`, `CHUNK_SIZE`). Imports governance primitives from `core.rag.admin` (one-way dependency, no cycle).
  - `core/rag/admin.py` — corpus governance (error classes, corpus lock registry, context resolution, copy-readability check) + reindexation and corpus-copy lifecycle (`trigger_reindex`, `_run_reindex`, `get_reindex_status`, `recover_orphaned_status`, `copy_corpus`). Uses `core.rag.index`; `core.rag.documents` builds on it.
  - `api/routes/rag_admin.py` — FastAPI routes for admin operations.
  - `api/routes/logs_admin.py` — FastAPI routes for log listing and download. Imports `core.chat_logs` (no chat dependency): each operation resolves `log_dir()` once and passes the same `Path` to the lock helpers and file-path builders.
  - `api/routes/config_admin.py` — FastAPI routes for configuration management (`GET`/`PATCH /api/admin/config`). Uses `require_admin()` and `config_store`.
  - `api/routes/profiles_admin.py` — FastAPI routes for profiles and profile slots.
  - `api/common.py` — shared HTTP error handling. `ConfigRoute` formats validation errors and `storage_errors()` translates configuration storage errors.
  - `api/schemas/` — Pydantic request and response models for configuration, logs, profiles and RAG administration.
  - `api/auth.py` — `require_admin()` dependency (Bearer token, `secrets.compare_digest`).
- **Streamlit admin UI** (separate app, consumes FastAPI via HTTP):
  - `streamlit_app.py` — entrypoint: auth (login form), navigation (`st.navigation`), sidebar with logout. `ENVIRONMENT=test` adds "— Test" to titles and a warning banner.
  - `ui/pages/appearance.py` — public page editor. Imports only the five shared constants from `shared.page_schemas` — never `core.public_page` or `db.config_store` (enforced by an isolated-subprocess AppTest).
  - `ui/pages/logs.py` — log listing + download page.
  - `ui/pages/documents.py` — RAG document CRUD + reindexation page (selection-based actions, auto-refresh). File-management dialogs, the row-action dispatcher and the upload-notice lifecycle are extracted to `ui/components/document_actions.py`; corpus selection/creation is extracted to `ui/components/corpus_selection.py`; shared session-state helpers, API-error display and the Streamlit-side upload limit live in `ui/documents_state.py`. The corpus scope is explicit end to end: dialogs, `_document_api`, `_trigger_reindex`, `_render_reindex` and `_reindex_status_fragment` all take `scope` (no session-state fallback reads).
  - `ui/pages/configuration.py` — active-profile settings and persistent slot management via `/api/admin/profiles`; prompts are hidden when RAG is disabled without erasing saved values.
  - `ui/pages/chatbot_test.py` — in-UI chat test (sends messages to `/api/chat` with `CHATBOT_ACCESS_KEY`, per-profile history).
  - `ui/api_client.py` — shared `httpx.Client` (`@st.cache_resource`), all API calls. Base URL from `FASTAPI_URL` env var (default `http://127.0.0.1:8000`).
  - `ui/` also holds `chat_jobs.py` (bounded thread pool for chat test requests), `document_paths.py` (pure path helpers) and `documents_state.py` (documents-page session-state helpers, API-error display, `max_upload_size_mb()`); `ui/components/` holds `live_text_area.py`, `profiles_ui.py`, `rag_model_ui.py`, `corpus_selection.py` (documents-page corpus selection, shared-corpus navigation and own-corpus creation) and `document_actions.py` (upload/replace/move/delete dialogs, folder dialogs, `_on_row_action`, `_document_api` with required `scope`, notice queue/render helpers).
  - `.streamlit/config.toml` — Streamlit config (port 8501, `maxUploadSize`).
- **Startup sequence** (in `main.py`, when `RAG_MODE=true`): `recover_orphaned_status` → `bootstrap_if_needed` → `process_pending_deletions` → `cleanup_old_tables` → `preload`.
- **Shutdown** (in `main.py` lifespan): `wait_for_reindex_tasks()` awaits any in-flight reindex tasks before the app exits.
- **Routes:**
  - `GET /health` — liveness probe, returns `{"status": true}`
  - `GET /` — serves the template named by `INDEX_TEMPLATE_FILE`
  - `GET /inscripote` — serves `inscripote.j2` directly
  - `GET /accueil_international` — serves `accueil_international.j2`
  - `GET /accueil_international_en` — serves `accueil_international_en.j2` (welcome message translated)
  - `POST /api/chat` — Requires `Authorization: Bearer <CHATBOT_ACCESS_KEY>` header. Route: `api/routes/chat.py` (`create_chat_router`), exchange logic: `core/chat.py`, streaming: `api/streaming.py`.
    - `RAG_MODE=false` (default): proxy to external LLM API (`API_URL`, OpenWebUI/litellm).
    - `RAG_MODE=true`: RAG context injection before the same LLM call. Active profiles are selected with `type=<internal ID>` using `core/profiles.py`. Profiles 1/2 retain their model/prompt and corpus fallbacks; other profiles use own or shared contexts under `LANCEDB_PATH/documents/<context ID>`. Hybrid search (bge-m3 embeddings + bge-reranker via `API_BASE` gateway), **forced on every request** (`core.rag.search.inject_context_with_docs()` pre-searches — optionally after rewriting the query into a standalone question via `RAG_REWRITE_QUERY` — injects `<references>` into the last user message, and prepends the profile system prompt as a `system` message; the agno agent is only a knowledge container — `add_knowledge_to_context` doesn't fire on list-of-messages input). The answer is then generated by the standard pipeline (streaming or non-streaming via `API_URL`), exactly like proxy mode.
  - `GET/POST/PUT/DELETE /api/admin/rag/{profil}/documents` — Document CRUD. Requires `Authorization: Bearer <ADMIN_API_TOKEN>` (via `require_admin()` in `api/auth.py`). Routes defined in `api/routes/rag_admin.py`; document/folder operations in `core/rag/documents.py`, reindexation and copy lifecycle in `core/rag/admin.py`. POST returns 201. Profile 2 without `RAG_DOCS_DIR_2` shares profile 1 corpus: mutations → 403, read → 200 + `"shared": true`.
  - `POST /api/admin/rag/{profil}/documents/move` — Moves a document to a new path. JSON body `{"from": ..., "to": ...}`.
  - `POST /api/admin/rag/{profil}/folders` — Creates a folder. JSON body `{"path": ...}`. Returns 201.
  - `DELETE /api/admin/rag/{profil}/folders` — Deletes an empty folder. Query param `path`.
  - `POST /api/admin/rag/{profil}/reindex` — Triggers manual reindexation. Returns 202 with the new table name. Builds a temporary table `rag_profile_{n}_reindex_{uuid}`, validates it, then atomically switches the pointer.
  - `GET /api/admin/rag/{profil}/reindex/status` — Returns the last reindexation status (`IDLE`, `RUNNING`, `SUCCESS`, `FAILED`).
  - `GET /api/admin/verify` — Token verification (returns `{"status": "ok", "rag_mode": bool}` or 401). Used by Streamlit login; `rag_mode` controls whether the Documents page is shown.
  - `GET /api/admin/logs` — Lists log CSV files by date. Requires `ADMIN_API_TOKEN`.
  - `GET /api/admin/logs/{date}/download` — Downloads a specific log CSV in the historical format by default, or the 13-column enriched format with `?format=rich`. Requires `ADMIN_API_TOKEN`.
  - `GET /api/admin/config` — Returns the four stored configuration values (`MODEL`, `MODEL_2`, `RAG_SYSTEM_PROMPT`, `RAG_SYSTEM_PROMPT_2`). Requires `ADMIN_API_TOKEN`.
  - `PATCH /api/admin/config` — Updates one or more configuration values atomically. Accepts a partial JSON object. Requires `ADMIN_API_TOKEN`. Returns the full updated configuration.
- **Static mounts:** `/images`, `/fonts` (from `static/` directory). Mounted after specific routes.
- **Templates:** Jinja2 files in `static/` — `index.j2` (generic, driven by `BOT_*` env vars; for instances not yet specific), `inscripote.j2`, `inscripote_montpellier.j2`, `inscripote_toulouse.j2`, `accueil_international.j2`, `accueil_international_en.j2`, `moodle.j2`. All page routes share the context built by `_template_context()` in `main.py`.
- **Frontend:** The `IaatChatbot` JS class is loaded from unpkg (`@iaat/chatbot`). The static HTML in templates instantiates it and passes config via template variables.

## .env variables
See `.env.example` for the full list with defaults. Key variables:
- `API_KEY`, `API_URL` — LLM endpoint (required)
- `INDEX_TEMPLATE_FILE` — Jinja2 template filename (required, filename only — not a path)
- `CHATBOT_ACCESS_KEY` — anti-bot key for `/api/chat` (required)
- `ADMIN_API_TOKEN` — admin token for `/api/admin/*` routes (required)
- `RAG_MODE` — `false` (default) or `true`; enables RAG context injection
- `RAG_DOCS_DIR` / `RAG_DOCS_DIR_2` — corpus dirs per profile; empty `RAG_DOCS_DIR_2` → profile 2 falls back to profile 1
- `RAG_MAX_UPLOAD_SIZE_MB` — max upload size; read independently by the backend (`core/rag/documents.py`) and the Streamlit frontend (`ui/documents_state.max_upload_size_mb()`, consumed by `ui/pages/documents.py`); if changed, update `.env.example` and `.streamlit/config.toml` (`maxUploadSize`)
- `CONFIG_DB_PATH` — SQLite settings database (default `config/config.sqlite3`); needs a persistent volume in Docker
- `LANCEDB_PATH` — LanceDB directory (default `./lancedb`, gitignored); must persist across restarts
- `ENVIRONMENT` — `production` or `test`; controls Streamlit title suffix and warning banner
- `FASTAPI_URL` — backend URL used by Streamlit's `ui/api_client.py` (default `http://127.0.0.1:8000`)
- `MODEL` / `MODEL_2` — initial SQLite values only; runtime values come from `config_store`
- `RAG_SYSTEM_PROMPT` / `RAG_SYSTEM_PROMPT_2` — initial SQLite values only; runtime values come from `config_store`
- `RAG_RETRIEVAL_K` — initial value for `retrieval_k` on a fresh DB (default `10`); on an existing DB, migration fills `retrieval_k = max(10, top_n)` per profile

## Gotchas
- **`/api/chat` streaming:** the `stream` parameter is passed through to the upstream as-is. When `stream=true`, the route uses `api.streaming.ChatStreamingResponse` which pipes SSE bytes unchanged while accumulating `delta.content` values for CSV logging. Upstream ownership is explicit: a failed `open_upstream` closes the client itself (shielded, including on cancellation); from a successful open, the caller owns client/response until the streaming response is built, then `ChatStreamingResponse` takes over and closes them in its `finally`. Non-stream path buffers the whole response and returns the raw LLM JSON unchanged (no bracket stripping: Markdown links and `[n]` markers survive verbatim, identical to the streaming relay).
- **Chat logs** use one UTF-8 file per day (`logs/logs_YYYY-MM-DD.csv`). Updates take the shared log file lock and publish via atomic replacement. The enriched CSV includes the exact RAG passage texts in injection order, aligned source metadata, timing, and error codes. The historical download projects successful exchanges to three columns and includes `#STATS`. Old three-column files remain readable. `POST /api/chat` accepts an optional string `question_id` in the JSON body and records it without forwarding it to the model. CSV writes go through **`defusedcsv`** (a drop-in `csv` replacement prefixing formula-leading cells with `'`, CWE-1236) — do not revert to stdlib `csv`.
- **`ty: ignore[no-matching-overload]`** on `TemplateResponse` calls — a known `ty` issue with Jinja2 templates.
- **`INDEX_TEMPLATE_FILE` must be a filename only** (not a path). The Jinja2 `Templates` constructor uses `directory="static"`.
- **`/api/chat`** calls the upstream with a per-request `httpx.AsyncClient` (async, to avoid blocking the event loop), built in `core/chat.py`. Timeout: `UPSTREAM_TIMEOUT = httpx.Timeout(300.0, connect=10.0)` — per chunk read for streaming. Tests must patch `core.chat.httpx.AsyncClient` (the consuming module), not `main`.
- **RAG mode:** `main.py` imports the RAG backend and admin router only when `RAG_MODE=true`. Proxy startup leaves `core.rag`, Agno and LanceDB unloaded.
- **No client `system` messages:** `/api/chat` rejects any message with `role == "system"` (422), so the profile prompt is always the only system message. This is deliberate anti-injection policy — the "keep an existing system message" branch in `core/rag/search.py` is unreachable from the API; do not re-allow client system messages.
- **`CHATBOT_ACCESS_KEY` is public by design:** embedded in the public pages' HTML as a basic bot blocker, not a secret — do not "fix" it by moving it server-side. Abuse control (LLM cost/quota) belongs upstream (reverse proxy or LLM gateway); the app only caps payload sizes (`MAX_MESSAGES`, `MAX_CONTENT_CHARS`) and rejects client `system` messages. Documented in the README ("Clé d'accès du chat").
- **RAG index:** bootstrapped at startup only if both the pointer file and the default table are missing (`core.rag.index.bootstrap_if_needed`). To re-index after changing docs: use `POST /api/admin/rag/{profil}/reindex` (manual reindexation). The pointer file `active_index.json` is the single source of truth for which table is active per profile.
- **Reindexation:** builds a temporary table `rag_profile_{n}_reindex_{uuid}`, validates it (`validate_new_table`), then atomically switches the pointer. `cleanup_old_tables` keeps the active table + the most recent non-active table (by mtime), schedules the rest for deferred deletion via `pending_deletes.json` (60s delay, processed at startup and 60s after each successful reindex). Orphaned `RUNNING` statuses are recovered at startup (`recover_orphaned_status`).
- **`./lancedb` must persist** across container restarts (Docker volume) or the index is rebuilt on every boot. The pointer file `active_index.json` and `pending_deletes.json` live inside `LANCEDB_PATH` and must persist too.
- Frontend NPM package `@iaat/chatbot` is published to npm and loaded via unpkg. Versions used in templates: `1.0.5`.
- The `.env` file, `venv/` and `.npmrc` are gitignored.
- `documents/` is gitignored — the RAG corpus directory is not tracked in Git.
- **Streamlit tests** use `streamlit.testing.v1.AppTest` (under `tests/streamlit/`: one file per domain — `test_appearance.py`, `test_navigation.py`, `test_logs.py`, `test_documents.py`, `test_configuration.py`, `test_chatbot.py`, `test_integration.py`; shared fixtures in `tests/streamlit/conftest.py`). They stub `ui.api_client` boundaries and use backend profile capabilities for selection. Pure document-path helpers live in `ui/document_paths.py`, so their tests (`tests/test_document_paths.py`) do not import the Streamlit page. The Apparence isolation test runs in a subprocess and asserts `core.public_page`/`db.config_store` never enter `sys.modules`. The conftest also restores `sys.modules["__main__"]` after each test: AppTest replaces it with the executed script module, and the `spawn` start method re-executes `__main__` by path in every worker, so an unrestored AppTest would make later multiprocessing tests rerun the Streamlit app in their workers.
- **`conftest.py`** patches `dotenv.load_dotenv` (no `.env` in CI), forces `RAG_MODE=false`, isolates `CONFIG_DB_PATH` and `LOG_DIR` to a temp dir, and sets dummy env vars for required keys. An autouse `config_db` fixture re-initializes the SQLite store per test.
- **`RAG_MAX_UPLOAD_SIZE_MB`** is read independently by `core/rag/documents.py` (backend) and `ui/documents_state.max_upload_size_mb()` (frontend, consumed by `ui/components/document_actions.py`). The frontend helper re-reads the env var on each call; each upload dialog binds `MAX_UPLOAD_SIZE_MB = max_upload_size_mb()` at the top of its body on every run, so a changed limit is picked up on rerun (a module-level constant would freeze at import). If you change the default, update both `.env.example` and `.streamlit/config.toml` (`maxUploadSize`).
- **RAG admin JSON bodies** (`move`, `create_folder`) use Pydantic models with `StrictStr` in `api/schemas/rag.py` — non-string values (int, list, null) return 422, not 500.
- **Docstrings** describe current behaviour only — change history (refactors, provenance, PR references) belongs in Git, not in module docstrings.
- **`.agents/skills/developing-with-streamlit`** is a gitignored symlink (environment-specific); the actual skill lives in `~/.config/opencode/skills/`.

## Deployment
- **Docker image** built from `Dockerfile` (Python 3.13-slim-bookworm).
- **docker-compose.yml** — 2 services: `chatbot` (port 8000) and `streamlit` (port 8501, `ENVIRONMENT=production`). Data persists in named volumes (`chatbot_documents`, `chatbot_documents2`, `chatbot_lancedb`, `chatbot_logs`, `chatbot_config`).
