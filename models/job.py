"""Job domain models for the Aether Worker Pool.

This module defines all Pydantic v2 data models representing the lifecycle
of a job as it moves through the distributed orchestration mesh.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class JobStatus(str, Enum):
    """Lifecycle states for an Aether job."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"


class Job(BaseModel):
    """Represents a single unit of work dispatched through the orchestration mesh.

    Attributes:
        id: Globally unique job identifier (UUID4).
        session_id: Logical grouping identifier shared across related jobs.
        source_app: The originating application or service name.
        payloads: List of raw payload dictionaries to be processed.
        status: Current lifecycle status of the job.
        created_at: UTC timestamp at which the job was created.
        processed_at: UTC timestamp at which the job completed processing (if done).
        result: Optional raw result produced by the worker.
        error: Human-readable error message if the job failed.
    """

    id: uuid.UUID = Field(default_factory=uuid.uuid4, description="Unique job identifier")
    session_id: str = Field(..., description="Session grouping identifier", min_length=1)
    source_app: str = Field(..., description="Originating application name", min_length=1)
    payloads: list[dict[str, Any]] = Field(
        default_factory=list,
        description="List of payload dictionaries to process",
    )
    status: JobStatus = Field(default=JobStatus.PENDING, description="Current job lifecycle status")
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC creation timestamp",
    )
    processed_at: Optional[datetime] = Field(
        default=None,
        description="UTC timestamp when processing completed",
    )
    result: Optional[Any] = Field(default=None, description="Raw processing result")
    error: Optional[str] = Field(default=None, description="Error message if job failed")

    model_config = {
        "json_schema_extra": {
            "example": {
                "session_id": "session-abc-123",
                "source_app": "aether-ingest",
                "payloads": [{"type": "code", "content": "def hello(): pass"}],
            }
        }
    }

    @field_validator("payloads")
    @classmethod
    def validate_payloads_not_empty(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Ensure payloads list is not composed of empty dicts only."""
        return v

    def mark_running(self) -> None:
        """Transition job to RUNNING status."""
        self.status = JobStatus.RUNNING

    def mark_done(self, result: Any, processed_at: Optional[datetime] = None) -> None:
        """Transition job to DONE status with an attached result."""
        self.status = JobStatus.DONE
        self.result = result
        self.processed_at = processed_at or datetime.now(timezone.utc)

    def mark_failed(self, error: str, processed_at: Optional[datetime] = None) -> None:
        """Transition job to FAILED status with an error description."""
        self.status = JobStatus.FAILED
        self.error = error
        self.processed_at = processed_at or datetime.now(timezone.utc)


class JobResult(BaseModel):
    """The output produced by a worker upon successful job completion.

    Attributes:
        job_id: UUID of the originating job.
        session_id: Session grouping identifier inherited from the job.
        summary: LLM-generated textual summary of the analysed context.
        token_count: Total tokens consumed by the LLM call.
        latency_ms: End-to-end processing latency in milliseconds.
    """

    job_id: uuid.UUID = Field(..., description="UUID of the originating job")
    session_id: str = Field(..., description="Session grouping identifier")
    summary: str = Field(..., description="LLM-generated context summary", min_length=1)
    token_count: int = Field(..., description="Total tokens consumed", ge=0)
    latency_ms: float = Field(..., description="Processing latency in milliseconds", ge=0.0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "job_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
                "session_id": "session-abc-123",
                "summary": "Workspace contains Python service with async patterns.",
                "token_count": 512,
                "latency_ms": 1234.5,
            }
        }
    }
