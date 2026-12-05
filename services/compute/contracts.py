"""Shared request and error contracts for the HTTP service and one-shot CLI."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import Field

from uncertaintycat_core.contracts import AnalysisRequest, StrictModel


class ValidationRequest(StrictModel):
    source: str
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    validation_sample_size: int = Field(default=8, ge=1, le=100)


class ExecuteRequest(StrictModel):
    source: str
    analysis: AnalysisRequest
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    run_id: UUID | None = None


def invalid_request_body() -> dict[str, Any]:
    """Return a fixed error without user-provided model or request values."""
    return {
        "error": {
            "code": "invalid_request",
            "message": (
                "The compute request does not match the required schema. "
                "Check the analysis settings and saved model, then retry."
            ),
        }
    }
