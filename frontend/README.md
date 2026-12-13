# SeedSense AI – Dashboard

Streamlit dashboard for the SeedSense backend. It only talks to the backend
API (see `backend/README.md`); every call is in `frontend/api_client.py`.

## Run

Start the backend first, then the dashboard, from the project root:

```bash
.venv/bin/uvicorn backend.main:app --reload
```

```bash
.venv/bin/streamlit run frontend/app.py
```

The dashboard opens at http://localhost:8501. If the backend runs somewhere
other than `http://127.0.0.1:8000`, set `BACKEND_URL` before starting it.

## Pages

| Page | What it does |
|---|---|
| **Upload & Inspect** | Upload X-ray images (PNG, JPG, TIFF, BMP, up to 10 MB each). One image is inspected straight away and shown as a result card; several images start a batch with a live progress bar. Invalid files are listed with the reason. |
| **Batch Results** | Pick a batch to see its key numbers, the damage distribution (chart and table), the cases that still need human review, every result with confidence, image thumbnails, and the inspection report (generate, regenerate after reviews, download as Markdown). A batch that is still running updates by itself. |

The sidebar shows whether the backend is reachable and whether it is using
mock agents.

## Notes

- Results are **experimental**: the dashboard labels them that way and
  highlights everything that needs a human decision.
- Images without a category (what the current agents return) show as
  *Unclassified*; the damage chart appears once images have categories.
- Not built yet: a page for reviewers to approve/override results
  (`POST /review/{id}`), and a history/audit page (`GET /history`, `GET /audit`).
- Theme and per-file upload limit are set in `.streamlit/config.toml`.
