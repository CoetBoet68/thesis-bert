from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class InferenceRequest(BaseModel):
    text: str = Field(..., description="User question / prompt")
    top_k: Optional[int] = Field(
        default=None,
        description="Optional: limit to top K intents; defaults to all",
    )


class ScoreItem(BaseModel):
    label: str
    score: float


class InferenceResponse(BaseModel):
    prediction: str | None
    scores: List[ScoreItem]
