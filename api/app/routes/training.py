from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Response

from app.core.db import get_db_pool
from app.core.security import verify_api_key
from app.data_models.training import TrainingExampleIn, TrainingExampleOut

router = APIRouter(
    prefix="/training-examples",
    tags=["training"],
    dependencies=[Depends(verify_api_key)],
)


@router.post(
    "", response_model=TrainingExampleOut, status_code=201,
    responses={200: {"model": TrainingExampleOut, "description": "Already stored"},
               409: {"description": "The input has a different target"}},
)
async def add_training_example(payload: TrainingExampleIn, response: Response) -> TrainingExampleOut:
    pool = await get_db_pool()
    date_added = payload.created_at or datetime.now(timezone.utc).replace(tzinfo=None)
    async with pool.acquire() as conn, conn.transaction(isolation="read_committed"):
        # The service role can only SELECT and INSERT. Serialise equal prompts
        # through commit so a concurrent retry observes the first insertion.
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 741))", payload.prompt
        )
        row = await conn.fetchrow(
            """
            SELECT id, text AS prompt, label, source, date_added AS created_at, label = $2 AS same
              FROM bert_training WHERE text = $1
             ORDER BY same, id LIMIT 1
            """,
            payload.prompt, payload.label,
        )
        if row is not None:
            if not row["same"]:
                raise HTTPException(409, "Conflicting correction. Review the existing example first.")
            response.status_code = 200
        else:
            row = await conn.fetchrow(
                """
                INSERT INTO bert_training (text, label, source, date_added)
                VALUES ($1, $2, $3, $4)
                RETURNING id, text AS prompt, label, source, date_added AS created_at
                """,
                payload.prompt, payload.label, payload.source, date_added,
            )
    return TrainingExampleOut(**dict(row))
