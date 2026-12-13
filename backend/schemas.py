"""Request and response shapes. These are the contract with the frontend (Member 5);
FastAPI shows them at http://localhost:8000/docs."""

from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["ND", "LD", "MD", "HD"]
InspectionStatus = Literal["completed", "pending_review", "approved", "overridden", "failed"]
BatchStatus = Literal["processing", "completed", "interrupted"]


# ----------------------------------------------------------------- requests

class InspectRequest(BaseModel):
    image_id: int


class BatchRequest(BaseModel):
    image_ids: list[int] = Field(min_length=1)
    name: str | None = None
    actor: str = "inspector"


class ReviewRequest(BaseModel):
    reviewer: str = Field(min_length=1)
    decision: Literal["approve", "override"]
    final_category: Category | None = Field(
        default=None, description="Required for 'override'; ignored for 'approve'."
    )
    comment: str | None = None


class ReportRequest(BaseModel):
    actor: str = "inspector"


# ---------------------------------------------------------------- responses

class ImageOut(BaseModel):
    id: int
    filename: str
    content_type: str | None
    width: int
    height: int
    size_bytes: int
    created_at: str


class RejectedFile(BaseModel):
    filename: str
    reason: str


class UploadResponse(BaseModel):
    images: list[ImageOut]
    rejected: list[RejectedFile]


class InspectionOut(BaseModel):
    id: int
    image_id: int
    batch_id: int | None
    filename: str
    predicted_category: Category | None
    confidence: float | None
    needs_review: bool
    reasoning: str | None
    model: str | None
    status: InspectionStatus
    final_category: Category | None = Field(description="Set once a human has reviewed it.")
    error: str | None
    created_at: str
    experimental: bool = Field(
        default=True,
        description="Always true: image analysis is not a validated X-ray damage classifier.",
    )


class ReviewOut(BaseModel):
    id: int
    inspection_id: int
    reviewer: str
    decision: Literal["approve", "override"]
    final_category: Category
    comment: str | None
    created_at: str


class InspectionDetail(InspectionOut):
    reviews: list[ReviewOut]


class ReviewResponse(BaseModel):
    review: ReviewOut
    inspection: InspectionOut


class HistoryResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[InspectionOut]


class CategoryCount(BaseModel):
    name: str
    count: int
    percent: float


class UncertainCase(BaseModel):
    inspection_id: int
    filename: str
    predicted_category: Category | None
    confidence: float | None
    status: InspectionStatus


class BatchSummary(BaseModel):
    batch_id: int
    total_images: int
    processed: int
    failed: int
    pending_review: int
    reviewed: int
    average_confidence: float | None
    distribution: dict[Category, CategoryCount]
    uncertain_cases: list[UncertainCase]


class BatchOut(BaseModel):
    id: int
    name: str | None
    status: BatchStatus
    total_images: int
    processed_images: int
    created_at: str
    completed_at: str | None


class BatchDetail(BatchOut):
    summary: BatchSummary
    inspections: list[InspectionOut]


class ReportOut(BaseModel):
    id: int
    batch_id: int
    created_at: str
    content: dict


class AuditEntry(BaseModel):
    id: int
    action: str
    entity: str
    entity_id: int | None
    actor: str
    details: dict | None
    created_at: str


class HealthResponse(BaseModel):
    status: str
    agents: str
    using_mock_agents: bool
    review_confidence_threshold: float
