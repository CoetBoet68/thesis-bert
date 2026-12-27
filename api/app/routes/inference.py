from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.security import verify_api_key
from app.data_models import InferenceRequest, InferenceResponse, ScoreItem
from app.services.model_loader import IntentInputTooLong, infer_labels

router = APIRouter(
    prefix="/infer",
    tags=["inference"],
    dependencies=[Depends(verify_api_key)],
)


@router.post("", response_model=InferenceResponse)
async def infer_endpoint(payload: InferenceRequest) -> InferenceResponse:
    if not payload.text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="text must not be empty",
        )

    try:
        prediction, scores_raw = infer_labels(payload.text, payload.top_k)
    except IntentInputTooLong:
        raise HTTPException(
            status_code=422,
            detail="intent input exceeds model token limit",
        ) from None
    scores = [ScoreItem(**s) for s in scores_raw]
    return InferenceResponse(prediction=prediction, scores=scores)
