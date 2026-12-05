# Synapse API

FastAPI backend for Synapse. It serves the lecture pipeline (processing,
explanations, audio), Ask a Question, Quiz, voice control, local accounts and
each learner's personal data. It listens on `127.0.0.1:8000` only.

## Running

```powershell
# One-time: create the three isolated runtimes (.runtime\api, voice, pipeline)
.\scripts\synapse.ps1 setup -Device auto      # or -Device cpu / -Device cuda
# Start, check, stop
.\scripts\synapse.ps1 start                   # add -RequireSignIn for packaged use
.\scripts\synapse.ps1 status
.\scripts\synapse.ps1 stop
```

`synapse.ps1 start` runs `uvicorn api.main:app` from the repository root and
points the voice and transcription workers at their own Python runtimes.
Settings come from `.env` (see `.env.example`; never commit `.env`).

- `GET /health`: the process is alive.
- `GET /ready`: per-component warm-up status (`voice`, `transcription`, `tts`,
  `modal`, `mistral`); `503` while local models are still loading.
- Interactive docs: http://127.0.0.1:8000/docs

## Layout

```
api/
├── main.py                 App: lifespan (background services), CORS, router mounting
├── dependencies.py         Shared dependencies: data dir, orchestrator, managers
├── errors.py               Service/LLM errors -> HTTP; ServiceErrorRoute
├── security.py             Browser-origin check, CORS, local-only transport
├── auth.py                 Local accounts (/auth) and session resolution
├── database.py, models.py  SQLAlchemy engine/session and ORM models
├── migrations.py           Alembic upgrade/backup helpers (migrations/ at repo root)
├── schemas.py, history_schemas.py   Pydantic request/response models
├── routers/                HTTP endpoints only (see below)
│
├── processing_jobs.py      Durable video-processing jobs (one active video at a time)
├── explanation_preparation.py  3-stage explanation queue: VLM -> text -> speech
├── preparation_types.py, preparation_queue.py   Its constants, records and queue
├── explanation_service.py  Generate/cache one explanation via the orchestrator
├── explanation_events.py   "Explanation committed" hook (personal storage listens)
├── on_demand.py            Learner-requested explanations at any timestamp
├── personal_storage.py     Saved explanation snapshots and managed media files
├── voice_notes.py          Voice-note upload: validate, store, link explanations
├── ask_context.py          Database access for Ask's current-moment context
├── model_warmup.py         Modal VLM / Mistral readiness probes
└── video_metadata.py, video_responses.py, youtube_search.py, urls.py, logging_setup.py
```

Shared helpers with no web dependencies live in `common/` at the repository
root (time, env parsing, output modes, `ServiceError`, the memory guard and the
model-worker process client).

## Endpoints

| Router (`api/routers/`) | Endpoints |
|---|---|
| `processing_jobs.py` | `POST /video/processing-jobs`, `GET /video/processing-jobs/{job_id}`, `POST .../{job_id}/retry`, `.../cancel`, `.../resume`, `POST /video/process` |
| `videos.py` | `GET /video/search`, `GET /video/meta/{video_id}`, `GET /video/{video_id}/interventions`, `POST /video/intervention/bookmark/{id}` |
| `explanations.py` | `POST /video/intervention/explain`, `POST /video/intervention/explain/stream` (NDJSON audio), `GET /video/{video_id}/explanations/status`, `POST /video/{video_id}/interventions/{id}/explanations/{retry,request}`, `POST /video/{video_id}/explanations/{cancel,open}`, `GET /video/intervention/{id}/explanation`, `GET /video/intervention/{id}/audio` |
| `ask.py` | `POST /video/ask` |
| `quiz.py` | `POST /video/quiz` (on in development, off when `SYNAPSE_ENV=production`; `QUIZ_ENABLED` overrides; see `quiz/config.py`) |
| `learning_history.py` | `/me/lectures/...`, `/me/playback/{video_id}`, `/me/explanations/...` |
| `library.py` | `/me/library[/{video_id}]`, `/me/saved-library[/{video_id}]` |
| `personal_storage.py` | `/me/saved-explanations/...`, `/me/saved-lectures/{video_id}`, `/me/voice-notes/...` |
| `explanation_requests.py` | `/me/lecture-sessions/...`, `/me/explanation-requests/...` |

Also mounted: `/auth/{signup,login,session,logout}` from `api/auth.py` and
`/voice/{transcribe,interpret,speak,warmup}` from `voice/routes.py`.
`routers/video.py` combines the four `/video` feature routers; their include
order decides which route matches first and is covered by a test.

## Rules for changes

- **Layering:** code outside `api/` must not import `api` (enforced by
  `tests/contracts/test_import_boundaries.py`). Pass what the pipeline needs in
  from the API layer instead.
- **Services stay framework-free:** raise `common.errors.ServiceError(status,
  detail)` instead of FastAPI's `HTTPException`; routers built with
  `route_class=ServiceErrorRoute` turn it into the HTTP response.
- **API contract:** `tests/contracts/` snapshots every route (path, method,
  status code, response model, security dependencies), the OpenAPI schemas and
  route precedence. An intended contract change is re-recorded deliberately with
  `SYNAPSE_UPDATE_SNAPSHOTS=1 python -m pytest tests/contracts`.
- **Schema changes** need an Alembic migration in `migrations/versions/`; the API
  refuses to start on an out-of-date database.

## Tests

```powershell
C:\Users\PMLS\miniconda3\python.exe -m pytest              # whole backend suite
C:\Users\PMLS\miniconda3\python.exe -m pytest tests/contracts
```

The root `conftest.py` stops tests from reading `.env`, turns local model
warm-ups off, and marks failures that predate the refactor as expected
(each with its reason). See `pytest.ini` for the test paths and known
differences between the test interpreter and the pinned runtime.

## Data on disk

`data/<video_id>/` holds `transcript.json`, `keyframes/`, and
`interventions/<id>/` (`<mode>.mp3`, `<mode>.txt`, `vlm_snapshot.json`). Personal
media lives under `data/saved-assets/` and `data/users/<id>/voice_notes/`. The
database (`synapse.db`, SQLite by default; `DATABASE_URL` to override) stores
paths and metadata, not media.
