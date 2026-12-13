# SeedSense AI – Backend

FastAPI + SQLite backend for seed X-ray inspection. Until the agents package
(Member 3) is ready, a **mock agent** returns placeholder results so the
frontend can be built and tested.

> Image analysis is experimental. Results are not from a validated X-ray damage
> classifier, so every result carries `"experimental": true`, and low-confidence
> cases are sent for human review.

## Run

```bash
uv venv .venv && uv pip install -r requirements.txt   # or: python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env
.venv/bin/uvicorn backend.main:app --reload
```

Interactive docs: http://localhost:8000/docs

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET  | `/health` | Status, and whether mock agents are in use |
| POST | `/upload` | Upload one or more images (`files` form field). Returns image ids; invalid files are listed under `rejected` |
| GET  | `/images/{image_id}` | Original image file (for thumbnails) |
| POST | `/inspect` | `{"image_id": 1}` → inspect one image and wait for the result |
| POST | `/batch` | `{"image_ids": [1,2,3], "name": "Lot 42"}` → returns `202` at once with `status: "processing"` |
| GET  | `/batch` | List batches |
| GET  | `/batch/{batch_id}` | Progress, statistics (damage distribution, uncertain cases) and all results. Poll this until `status` is `completed` |
| GET  | `/history` | Past inspections. Filters: `status`, `category`, `needs_review`, `batch_id`, `limit`, `offset` |
| GET  | `/inspections/{id}` | One inspection with its human reviews |
| POST | `/review/{inspection_id}` | `{"reviewer": "ali", "decision": "approve"}` or `{"reviewer": "ali", "decision": "override", "final_category": "MD", "comment": "..."}` |
| POST | `/report/{batch_id}` | Generate the report for a finished batch (`409` while still processing). Run again after reviews to refresh it |
| GET  | `/report/{batch_id}` | Latest report for a batch |
| GET  | `/audit` | Audit log: uploads, inspections, reviews, reports |

Review queue for the dashboard: `GET /history?status=pending_review`.

### Inspection statuses

| Status | Meaning |
|---|---|
| `completed` | Confident prediction, no review needed |
| `pending_review` | Needs a human: confidence below `REVIEW_CONFIDENCE_THRESHOLD` (0.7), agent flagged it, or the agent's answer was unusable |
| `approved` | A human confirmed the predicted category |
| `overridden` | A human set a different category (`final_category`) |
| `failed` | The agent call failed after retries; see `error`. Can be resolved with an `override` review |

Batch statistics count a reviewed inspection under the human's `final_category`.

## Agent contract (for Member 3)

The backend imports `run_inspection` and `generate_report` from the `agents`
package (`agents/__init__.py`). See the docstring at the top of
`backend/agent_bridge.py` for the exact input and output. With `AGENT_MODE=auto`
(default), the real agents are used as soon as that import works.

## Settings (`.env`)

See `.env.example`. Notable: `AGENT_MODE` (`auto` / `mock` / `real`),
`REVIEW_CONFIDENCE_THRESHOLD`, `MAX_UPLOAD_MB`, and `MOCK_DELAY_SECONDS` (makes
the mock slow, so batch progress can be seen in the dashboard).

Uploaded images go to `data/uploads/` and the database to `data/seedsense.db`;
neither is committed.
