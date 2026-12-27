from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import boto3
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.core.config import settings
import logging
logger = logging.getLogger("bert.model")

_MODEL = None
_TOKENIZER = None
_ID2LABEL: Dict[int, str] | None = None

CACHE_ROOT = Path(settings.model_cache_dir)


def _build_s3_client():
    if not (settings.scw_endpoint and settings.scw_access_key and settings.scw_secret_key):
        raise RuntimeError(
            "Missing SCW_S3_ENDPOINT / SCW_S3_ACCESS_KEY / SCW_S3_SECRET_KEY env vars"
        )

    session = boto3.session.Session()
    return session.client(
        "s3",
        region_name=settings.scw_region,
        endpoint_url=settings.scw_endpoint,
        aws_access_key_id=settings.scw_access_key,
        aws_secret_access_key=settings.scw_secret_key,
    )


def _download_model_run_if_needed(run_name: str) -> Path:
    if not settings.scw_bucket:
        raise RuntimeError("SCW_S3_BUCKET env var is required to load model from S3")

    local_dir = CACHE_ROOT / run_name
    if (local_dir / "config.json").exists():
        return local_dir

    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    local_dir.mkdir(parents=True, exist_ok=True)

    base_key = f"{settings.scw_prefix}/{run_name}".strip("/") + "/"

    s3 = _build_s3_client()
    continuation_token: Optional[str] = None

    while True:
        kwargs = {"Bucket": settings.scw_bucket, "Prefix": base_key}
        if continuation_token:
            kwargs["ContinuationToken"] = continuation_token

        resp = s3.list_objects_v2(**kwargs)
        contents = resp.get("Contents", [])
        if not contents and not continuation_token:
            raise RuntimeError(
                f"No objects found under s3://{settings.scw_bucket}/{base_key} "
                f"(check BERT_MODEL_RUN_NAME / SCW_S3_PREFIX)"
            )

        for obj in contents:
            key = obj["Key"]
            if key.endswith("/"):
                continue

            rel = key[len(base_key) :]
            target_path = local_dir / rel
            target_path.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(settings.scw_bucket, key, str(target_path))

        if resp.get("IsTruncated"):
            continuation_token = resp.get("NextContinuationToken")
        else:
            break

    return local_dir


def load_model() -> None:
    global _MODEL, _TOKENIZER, _ID2LABEL

    if _MODEL is not None and _TOKENIZER is not None:
        logger.info("[Model] Already loaded, skipping.")
        return

    logger.info(
        "[Model] Env snapshot: "
        f"BERT_MODEL_RUN_NAME={settings.bert_model_run_name!r}, "
        f"BERT_MODEL_PATH={settings.bert_model_path!r}, "
        f"BERT_MODEL_NAME={settings.bert_model_name!r}"
    )

    if settings.bert_model_run_name:
        model_base = _download_model_run_if_needed(settings.bert_model_run_name)
        load_path = str(model_base)
    elif settings.bert_model_path:
        load_path = settings.bert_model_path
    elif settings.bert_model_name:
        load_path = settings.bert_model_name
    else:
        raise RuntimeError(
            "Set BERT_MODEL_RUN_NAME (preferred) or BERT_MODEL_PATH / BERT_MODEL_NAME"
        )

    _TOKENIZER = AutoTokenizer.from_pretrained(load_path)
    _MODEL = AutoModelForSequenceClassification.from_pretrained(load_path)
    _MODEL.eval()

    if torch.cuda.is_available():
        _MODEL.to("cuda")

    cfg_id2label = getattr(_MODEL.config, "id2label", None) or {}
    if cfg_id2label:
        _ID2LABEL = {int(k): v for k, v in cfg_id2label.items()}
    else:
        num_labels = _MODEL.config.num_labels
        _ID2LABEL = {i: str(i) for i in range(num_labels)}


def get_model() -> Tuple[Any, Any, Dict[int, str]]:
    if _MODEL is None or _TOKENIZER is None or _ID2LABEL is None:
        load_model()
    return _MODEL, _TOKENIZER, _ID2LABEL  # type: ignore[return-value]


class IntentInputTooLong(ValueError):
    """The entire intent must fit, including tokenizer-added special tokens."""


def infer_labels(text: str, top_k: int | None = None):
    import torch.nn.functional as F

    model, tokenizer, id2label = get_model()

    # Some tokenizers advertise an unlimited context. Allow one extra token as
    # a sentinel so no truncated prompt can ever reach the classifier.
    limit = model.config.max_position_embeddings
    inputs = tokenizer(
        text, return_tensors="pt", add_special_tokens=True,
        truncation=True, max_length=limit + 1, padding=False,
    )
    if inputs["input_ids"].shape[-1] > limit:
        raise IntentInputTooLong()

    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    probs = F.softmax(logits, dim=-1)[0].cpu().tolist()

    scores = [
        {"label": id2label.get(i, str(i)), "score": float(score)}
        for i, score in enumerate(probs)
    ]
    scores.sort(key=lambda x: x["score"], reverse=True)

    if top_k is not None:
        scores = scores[:top_k]

    prediction = scores[0]["label"] if scores else None
    return prediction, scores
