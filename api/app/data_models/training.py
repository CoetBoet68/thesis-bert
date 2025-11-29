from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class TrainingExampleIn(BaseModel):
    prompt: str
    label: str = Field(..., description="Ground-truth intent label")
    source: Optional[str] = Field(
        default="chat",
        description='Source of the example, e.g. "chat" or "initial_csv"',
    )
    created_at: Optional[datetime] = Field(
        default=None,
        description="Optional creation timestamp; if omitted, DB default or now() is used",
    )


class TrainingExampleOut(BaseModel):
    id: int
    prompt: str
    label: str
    source: Optional[str] = None
    created_at: datetime
