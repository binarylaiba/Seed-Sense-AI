"""SQLite storage for images, batches, inspections, reviews, reports and the audit log.

Each function opens its own short-lived connection, so it is safe to call from
FastAPI request handlers and from background tasks running in other threads.
Images are stored on disk; the database only keeps their paths.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from backend import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    filename      TEXT NOT NULL,
    stored_path   TEXT NOT NULL,
    content_type  TEXT,
    width         INTEGER,
    height        INTEGER,
    size_bytes    INTEGER,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batches (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    name              TEXT,
    status            TEXT NOT NULL,          -- processing | completed | interrupted
    total_images      INTEGER NOT NULL,
    processed_images  INTEGER NOT NULL DEFAULT 0,
    created_at        TEXT NOT NULL,
    completed_at      TEXT
);

CREATE TABLE IF NOT EXISTS inspections (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id            INTEGER NOT NULL REFERENCES images(id),
    batch_id            INTEGER REFERENCES batches(id),
    predicted_category  TEXT,                 -- ND | LD | MD | HD, NULL if failed
    confidence          REAL,
    needs_review        INTEGER NOT NULL,
    reasoning           TEXT,
    model               TEXT,
    status              TEXT NOT NULL,        -- completed | pending_review | approved | overridden | failed
    final_category      TEXT,                 -- set by human review
    error               TEXT,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reviews (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id   INTEGER NOT NULL REFERENCES inspections(id),
    reviewer        TEXT NOT NULL,
    decision        TEXT NOT NULL,            -- approve | override
    final_category  TEXT NOT NULL,
    comment         TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reports (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id    INTEGER NOT NULL REFERENCES batches(id),
    content     TEXT NOT NULL,                -- JSON
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    action      TEXT NOT NULL,
    entity      TEXT NOT NULL,
    entity_id   INTEGER,
    actor       TEXT NOT NULL,
    details     TEXT,                         -- JSON
    created_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_inspections_batch  ON inspections(batch_id);
CREATE INDEX IF NOT EXISTS idx_inspections_status ON inspections(status);
CREATE INDEX IF NOT EXISTS idx_reports_batch      ON reports(batch_id);
"""

# Columns returned for an inspection, joined with its image's filename.
_INSPECTION_SELECT = """
SELECT i.*, im.filename AS filename
FROM inspections i JOIN images im ON im.id = i.image_id
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(config.DATABASE_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    config.DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_conn() as conn:
        # WAL lets the frontend read history while a batch is being written.
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)


def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def _inspection(row: sqlite3.Row | None) -> dict[str, Any] | None:
    d = _row(row)
    if d is not None:
        d["needs_review"] = bool(d["needs_review"])
    return d


# ---------------------------------------------------------------- audit log

def log_audit(
    conn: sqlite3.Connection,
    action: str,
    entity: str,
    entity_id: int | None,
    actor: str = "system",
    details: dict | None = None,
) -> None:
    conn.execute(
        "INSERT INTO audit_log (action, entity, entity_id, actor, details, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (action, entity, entity_id, actor, json.dumps(details) if details else None, now()),
    )


def list_audit(limit: int = 100, offset: int = 0, entity: str | None = None) -> list[dict]:
    sql = "SELECT * FROM audit_log"
    params: list[Any] = []
    if entity:
        sql += " WHERE entity = ?"
        params.append(entity)
    sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
    params += [limit, offset]
    with get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["details"] = json.loads(d["details"]) if d["details"] else None
        out.append(d)
    return out


# ------------------------------------------------------------------- images

def insert_image(
    filename: str,
    stored_path: str,
    content_type: str | None,
    width: int,
    height: int,
    size_bytes: int,
) -> dict:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO images (filename, stored_path, content_type, width, height, size_bytes, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (filename, stored_path, content_type, width, height, size_bytes, now()),
        )
        image_id = cur.lastrowid
        log_audit(conn, "image_uploaded", "image", image_id, details={"filename": filename})
        return _row(conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone())


def get_image(image_id: int) -> dict | None:
    with get_conn() as conn:
        return _row(conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone())


def missing_image_ids(image_ids: list[int]) -> list[int]:
    if not image_ids:
        return []
    placeholders = ",".join("?" * len(image_ids))
    with get_conn() as conn:
        found = {
            r["id"]
            for r in conn.execute(f"SELECT id FROM images WHERE id IN ({placeholders})", image_ids)
        }
    return [i for i in image_ids if i not in found]


# ------------------------------------------------------------------ batches

def create_batch(name: str | None, total_images: int, actor: str) -> dict:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO batches (name, status, total_images, created_at) VALUES (?, 'processing', ?, ?)",
            (name, total_images, now()),
        )
        batch_id = cur.lastrowid
        log_audit(conn, "batch_started", "batch", batch_id, actor, {"total_images": total_images})
        return _row(conn.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone())


def mark_interrupted_batches() -> int:
    """Batches left 'processing' by a server restart will never finish; flag them."""
    with get_conn() as conn:
        rows = conn.execute("SELECT id FROM batches WHERE status = 'processing'").fetchall()
        for r in rows:
            conn.execute("UPDATE batches SET status = 'interrupted' WHERE id = ?", (r["id"],))
            log_audit(conn, "batch_interrupted", "batch", r["id"],
                      details={"reason": "server restarted while batch was processing"})
    return len(rows)


def increment_batch_progress(batch_id: int) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE batches SET processed_images = processed_images + 1 WHERE id = ?", (batch_id,)
        )


def complete_batch(batch_id: int) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE batches SET status = 'completed', completed_at = ? WHERE id = ?",
            (now(), batch_id),
        )
        log_audit(conn, "batch_completed", "batch", batch_id)


def get_batch(batch_id: int) -> dict | None:
    with get_conn() as conn:
        return _row(conn.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone())


def list_batches(limit: int = 50, offset: int = 0) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM batches ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset)
        ).fetchall()
    return [dict(r) for r in rows]


# -------------------------------------------------------------- inspections

def insert_inspection(
    image_id: int,
    batch_id: int | None,
    predicted_category: str | None,
    confidence: float | None,
    needs_review: bool,
    reasoning: str | None,
    model: str | None,
    status: str,
    error: str | None = None,
) -> dict:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO inspections (image_id, batch_id, predicted_category, confidence, needs_review, "
            "reasoning, model, status, error, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (image_id, batch_id, predicted_category, confidence, int(needs_review),
             reasoning, model, status, error, now()),
        )
        inspection_id = cur.lastrowid
        log_audit(
            conn,
            "inspection_failed" if status == "failed" else "inspection_created",
            "inspection",
            inspection_id,
            details={
                "image_id": image_id,
                "batch_id": batch_id,
                "predicted_category": predicted_category,
                "confidence": confidence,
                "needs_review": needs_review,
                "model": model,
                **({"error": error} if error else {}),
            },
        )
        return _inspection(
            conn.execute(_INSPECTION_SELECT + " WHERE i.id = ?", (inspection_id,)).fetchone()
        )


def get_inspection(inspection_id: int) -> dict | None:
    with get_conn() as conn:
        return _inspection(
            conn.execute(_INSPECTION_SELECT + " WHERE i.id = ?", (inspection_id,)).fetchone()
        )


def list_inspections(
    limit: int = 50,
    offset: int = 0,
    status: str | None = None,
    category: str | None = None,
    needs_review: bool | None = None,
    batch_id: int | None = None,
) -> tuple[list[dict], int]:
    where, params = [], []
    if status:
        where.append("i.status = ?")
        params.append(status)
    if category:
        where.append("COALESCE(i.final_category, i.predicted_category) = ?")
        params.append(category)
    if needs_review is not None:
        where.append("i.needs_review = ?")
        params.append(int(needs_review))
    if batch_id is not None:
        where.append("i.batch_id = ?")
        params.append(batch_id)
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    with get_conn() as conn:
        total = conn.execute(
            "SELECT COUNT(*) FROM inspections i" + clause, params
        ).fetchone()[0]
        rows = conn.execute(
            _INSPECTION_SELECT + clause + " ORDER BY i.id DESC LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()
    return [_inspection(r) for r in rows], total


def batch_inspections(batch_id: int) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            _INSPECTION_SELECT + " WHERE i.batch_id = ? ORDER BY i.id", (batch_id,)
        ).fetchall()
    return [_inspection(r) for r in rows]


# ------------------------------------------------------------------ reviews

def add_review(
    inspection_id: int,
    reviewer: str,
    decision: str,
    final_category: str,
    comment: str | None,
) -> dict:
    new_status = "approved" if decision == "approve" else "overridden"
    with get_conn() as conn:
        before = conn.execute(
            "SELECT status, predicted_category, final_category FROM inspections WHERE id = ?",
            (inspection_id,),
        ).fetchone()
        cur = conn.execute(
            "INSERT INTO reviews (inspection_id, reviewer, decision, final_category, comment, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (inspection_id, reviewer, decision, final_category, comment, now()),
        )
        review_id = cur.lastrowid
        conn.execute(
            "UPDATE inspections SET status = ?, final_category = ? WHERE id = ?",
            (new_status, final_category, inspection_id),
        )
        log_audit(
            conn,
            f"review_{decision}",
            "inspection",
            inspection_id,
            actor=reviewer,
            details={
                "review_id": review_id,
                "previous_status": before["status"],
                "predicted_category": before["predicted_category"],
                "previous_final_category": before["final_category"],
                "final_category": final_category,
                "comment": comment,
            },
        )
        return _row(conn.execute("SELECT * FROM reviews WHERE id = ?", (review_id,)).fetchone())


def list_reviews(inspection_id: int) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM reviews WHERE inspection_id = ? ORDER BY id", (inspection_id,)
        ).fetchall()
    return [dict(r) for r in rows]


# ------------------------------------------------------------------ reports

def save_report(batch_id: int, content: dict, actor: str) -> dict:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO reports (batch_id, content, created_at) VALUES (?, ?, ?)",
            (batch_id, json.dumps(content), now()),
        )
        report_id = cur.lastrowid
        log_audit(conn, "report_generated", "report", report_id, actor, {"batch_id": batch_id})
        row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    return _report(row)


def latest_report(batch_id: int) -> dict | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM reports WHERE batch_id = ? ORDER BY id DESC LIMIT 1", (batch_id,)
        ).fetchone()
    return _report(row) if row else None


def _report(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["content"] = json.loads(d["content"])
    return d
