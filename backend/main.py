"""SeedSense AI backend.

Run from the project root:
    uvicorn backend.main:app --reload

Interactive API docs: http://localhost:8000/docs
"""

import io
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from PIL import Image, UnidentifiedImageError

from backend import agent_bridge, config, database as db
from backend.schemas import (
    AuditEntry,
    BatchDetail,
    BatchOut,
    BatchRequest,
    BatchSummary,
    Category,
    HealthResponse,
    HistoryResponse,
    InspectionDetail,
    InspectionOut,
    InspectionStatus,
    InspectRequest,
    RejectedFile,
    ReportOut,
    ReportRequest,
    ReviewRequest,
    ReviewResponse,
    UploadResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("seedsense.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    db.init_db()
    interrupted = db.mark_interrupted_batches()
    if interrupted:
        log.warning("Marked %d unfinished batch(es) as interrupted.", interrupted)
    log.info("Agents: %s", "MOCK" if agent_bridge.USING_MOCK else "real")
    yield


app = FastAPI(
    title="SeedSense AI API",
    description=(
        "Backend for canola seed X-ray inspection. Image analysis is experimental: "
        "results are not from a validated classifier, and uncertain cases are flagged "
        "for human review."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


# ------------------------------------------------------------------ helpers

def _run_and_store(image: dict, batch_id: int | None) -> dict:
    """Inspect one image with the agents and save the result (or the failure)."""
    try:
        result = agent_bridge.inspect_image(image["stored_path"])
    except Exception as exc:
        log.exception("Inspection failed for image %s", image["id"])
        return db.insert_inspection(
            image_id=image["id"], batch_id=batch_id, predicted_category=None,
            confidence=None, needs_review=True, reasoning=None,
            model=agent_bridge.MODEL_NAME, status="failed", error=str(exc)[:500],
        )
    return db.insert_inspection(
        image_id=image["id"],
        batch_id=batch_id,
        predicted_category=result["category"],
        confidence=result["confidence"],
        needs_review=result["needs_review"],
        reasoning=result["reasoning"],
        model=result["model"],
        status="pending_review" if result["needs_review"] else "completed",
    )


def _process_batch(batch_id: int, image_ids: list[int]) -> None:
    """Background task: inspect each image in turn (sequential, to respect Groq rate limits)."""
    try:
        for image_id in image_ids:
            image = db.get_image(image_id)
            if image is not None:
                _run_and_store(image, batch_id)
            db.increment_batch_progress(batch_id)
    finally:
        db.complete_batch(batch_id)


def build_batch_summary(batch: dict, inspections: list[dict]) -> dict:
    """Statistics for a batch. Reviewed inspections count under the human's category."""
    counts = {c: 0 for c in config.CATEGORIES}
    confidences = []
    failed = pending = reviewed = 0
    for ins in inspections:
        if ins["status"] == "failed":
            failed += 1
        if ins["status"] == "pending_review":
            pending += 1
        if ins["status"] in ("approved", "overridden"):
            reviewed += 1
        effective = ins["final_category"] or ins["predicted_category"]
        if effective:
            counts[effective] += 1
        if ins["confidence"] is not None:
            confidences.append(ins["confidence"])

    categorized = sum(counts.values())
    return {
        "batch_id": batch["id"],
        "total_images": batch["total_images"],
        "processed": len(inspections),
        "failed": failed,
        "pending_review": pending,
        "reviewed": reviewed,
        "average_confidence": round(sum(confidences) / len(confidences), 3) if confidences else None,
        "distribution": {
            c: {
                "name": config.CATEGORY_NAMES[c],
                "count": counts[c],
                "percent": round(100 * counts[c] / categorized, 1) if categorized else 0.0,
            }
            for c in config.CATEGORIES
        },
        "uncertain_cases": [
            {
                "inspection_id": ins["id"],
                "filename": ins["filename"],
                "predicted_category": ins["predicted_category"],
                "confidence": ins["confidence"],
                "status": ins["status"],
            }
            for ins in inspections
            if ins["needs_review"]
        ],
    }


def _get_batch_or_404(batch_id: int) -> dict:
    batch = db.get_batch(batch_id)
    if batch is None:
        raise HTTPException(404, f"Batch {batch_id} not found")
    return batch


# ---------------------------------------------------------------- endpoints

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    return {
        "status": "ok",
        "agents": agent_bridge.MODEL_NAME,
        "using_mock_agents": agent_bridge.USING_MOCK,
        "review_confidence_threshold": config.REVIEW_CONFIDENCE_THRESHOLD,
    }


@app.post("/upload", response_model=UploadResponse, tags=["images"])
async def upload(files: list[UploadFile] = File(..., description="One or more seed X-ray images")):
    """Store X-ray images. Returns an id for each accepted image; use them with /inspect or /batch."""
    if len(files) > config.MAX_FILES_PER_UPLOAD:
        raise HTTPException(400, f"At most {config.MAX_FILES_PER_UPLOAD} files per upload")

    max_bytes = int(config.MAX_UPLOAD_MB * 1024 * 1024)
    accepted, rejected = [], []
    for f in files:
        name = Path(f.filename or "unnamed").name
        ext = Path(name).suffix.lower()
        if ext not in config.ALLOWED_EXTENSIONS:
            rejected.append({"filename": name, "reason": f"Unsupported file type '{ext or 'none'}'"})
            continue
        data = await f.read(max_bytes + 1)
        if len(data) > max_bytes:
            rejected.append({"filename": name, "reason": f"Larger than {config.MAX_UPLOAD_MB:g} MB"})
            continue
        if not data:
            rejected.append({"filename": name, "reason": "Empty file"})
            continue
        try:
            with Image.open(io.BytesIO(data)) as img:
                img.verify()
            with Image.open(io.BytesIO(data)) as img:
                width, height = img.size
                content_type = Image.MIME.get(img.format or "", f.content_type)
        except (UnidentifiedImageError, OSError, SyntaxError):
            rejected.append({"filename": name, "reason": "File content is not a readable image"})
            continue

        stored = config.UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
        stored.write_bytes(data)
        accepted.append(
            db.insert_image(name, str(stored), content_type, width, height, len(data))
        )

    if not accepted:
        raise HTTPException(400, {"message": "No valid images uploaded", "rejected": rejected})
    return {"images": accepted, "rejected": rejected}


@app.get("/images/{image_id}", tags=["images"])
def get_image_file(image_id: int):
    """The original uploaded image file (for thumbnails in the dashboard)."""
    image = db.get_image(image_id)
    if image is None or not Path(image["stored_path"]).exists():
        raise HTTPException(404, f"Image {image_id} not found")
    return FileResponse(image["stored_path"], media_type=image["content_type"], filename=image["filename"])


@app.post("/inspect", response_model=InspectionOut, tags=["inspection"])
def inspect(req: InspectRequest):
    """Inspect a single uploaded image and wait for the result."""
    image = db.get_image(req.image_id)
    if image is None:
        raise HTTPException(404, f"Image {req.image_id} not found")
    inspection = _run_and_store(image, batch_id=None)
    if inspection["status"] == "failed":
        raise HTTPException(
            502,
            {"message": "Inspection agent failed", "inspection_id": inspection["id"],
             "error": inspection["error"]},
        )
    return inspection


@app.post("/batch", response_model=BatchOut, status_code=202, tags=["batch"])
def start_batch(req: BatchRequest, background: BackgroundTasks):
    """Start inspecting several uploaded images. Returns at once with status 'processing';
    poll GET /batch/{id} for progress and results."""
    image_ids = list(dict.fromkeys(req.image_ids))  # drop duplicates, keep order
    if len(image_ids) > config.MAX_FILES_PER_UPLOAD:
        raise HTTPException(400, f"At most {config.MAX_FILES_PER_UPLOAD} images per batch")
    missing = db.missing_image_ids(image_ids)
    if missing:
        raise HTTPException(404, f"Images not found: {missing}")
    batch = db.create_batch(req.name, len(image_ids), req.actor)
    background.add_task(_process_batch, batch["id"], image_ids)
    return batch


@app.get("/batch", response_model=list[BatchOut], tags=["batch"])
def list_batches(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    return db.list_batches(limit, offset)


@app.get("/batch/{batch_id}", response_model=BatchDetail, tags=["batch"])
def get_batch(batch_id: int):
    """Batch progress, statistics (damage distribution, uncertain cases) and every result."""
    batch = _get_batch_or_404(batch_id)
    inspections = db.batch_inspections(batch_id)
    return {**batch, "summary": build_batch_summary(batch, inspections), "inspections": inspections}


@app.get("/history", response_model=HistoryResponse, tags=["inspection"])
def history(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    status: InspectionStatus | None = None,
    category: Category | None = Query(None, description="Matches the reviewed category if any, else the predicted one"),
    needs_review: bool | None = None,
    batch_id: int | None = None,
):
    """Past inspections, newest first. Use status=pending_review for the review queue."""
    items, total = db.list_inspections(limit, offset, status, category, needs_review, batch_id)
    return {"total": total, "limit": limit, "offset": offset, "items": items}


@app.get("/inspections/{inspection_id}", response_model=InspectionDetail, tags=["inspection"])
def get_inspection(inspection_id: int):
    inspection = db.get_inspection(inspection_id)
    if inspection is None:
        raise HTTPException(404, f"Inspection {inspection_id} not found")
    return {**inspection, "reviews": db.list_reviews(inspection_id)}


@app.post("/review/{inspection_id}", response_model=ReviewResponse, tags=["review"])
def review(inspection_id: int, req: ReviewRequest):
    """Human decision on an inspection: approve the predicted category, or override it."""
    inspection = db.get_inspection(inspection_id)
    if inspection is None:
        raise HTTPException(404, f"Inspection {inspection_id} not found")

    if req.decision == "approve":
        if inspection["predicted_category"] is None:
            raise HTTPException(400, "Nothing to approve: this inspection has no prediction. Use 'override'.")
        final_category = inspection["predicted_category"]
    else:
        if req.final_category is None:
            raise HTTPException(400, "final_category is required when overriding")
        final_category = req.final_category

    review_row = db.add_review(inspection_id, req.reviewer, req.decision, final_category, req.comment)
    return {"review": review_row, "inspection": db.get_inspection(inspection_id)}


@app.post("/report/{batch_id}", response_model=ReportOut, status_code=201, tags=["report"])
def create_report(batch_id: int, req: ReportRequest | None = None):
    """Generate the inspection report for a finished batch (again after reviews, if needed)."""
    batch = _get_batch_or_404(batch_id)
    if batch["status"] == "processing":
        raise HTTPException(409, "Batch is still processing")
    summary = build_batch_summary(batch, db.batch_inspections(batch_id))
    try:
        text = agent_bridge.write_report(summary)
    except Exception as exc:
        log.exception("Report generation failed for batch %s", batch_id)
        raise HTTPException(502, f"Report agent failed: {exc}")
    content = {
        "summary": summary,
        "report_markdown": text,
        "generated_by": agent_bridge.MODEL_NAME,
        "experimental": True,
    }
    return db.save_report(batch_id, content, (req.actor if req else "inspector"))


@app.get("/report/{batch_id}", response_model=ReportOut, tags=["report"])
def get_report(batch_id: int):
    """The latest report generated for a batch."""
    _get_batch_or_404(batch_id)
    report = db.latest_report(batch_id)
    if report is None:
        raise HTTPException(404, f"No report yet for batch {batch_id}; POST /report/{batch_id} to create one")
    return report


@app.get("/audit", response_model=list[AuditEntry], tags=["system"])
def audit(
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    entity: str | None = Query(None, description="image, batch, inspection or report"),
):
    """Audit log of uploads, inspections, human reviews and reports, newest first."""
    return db.list_audit(limit, offset, entity)
