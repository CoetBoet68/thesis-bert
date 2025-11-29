from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends
from app.core.security import verify_api_key
from app.core.db import get_db_pool
from app.data_models import TrainingExampleIn, TrainingExampleOut

router = APIRouter(
    prefix="/training-examples",
    tags=["training"],
    dependencies=[Depends(verify_api_key)],
)


@router.post("", response_model=TrainingExampleOut, status_code=201)
async def add_training_example(payload: TrainingExampleIn) -> TrainingExampleOut:
    pool = await get_db_pool()

    created_at = payload.created_at or datetime.utcnow()

    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO bert_training (text, label, source, created_at)
            VALUES ($1, $2, $3, $4)
            RETURNING id, text, label, source, created_at
            """,
            payload.prompt,
            payload.label,
            payload.source,
            created_at,
        )

    return TrainingExampleOut(
        id=row["id"],
        prompt=row["text"],
        label=row["label"],
        source=row["source"],
        created_at=row["created_at"],
    )
