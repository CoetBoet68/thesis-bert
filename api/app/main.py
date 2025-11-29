from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.db import init_db_pool, close_db_pool
from app.routes import (
    inference_router,
    training_router,
    auth_router,
    health_router,
)
from app.services.model_loader import load_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("bert.app")

app = FastAPI(title="BERT Intent Microservice")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def on_startup() -> None:
    logger.info("[App] Startup: loading model + DB")
    load_model()
    await init_db_pool()
    logger.info("[App] Startup complete")


@app.on_event("shutdown")
async def on_shutdown() -> None:
    logger.info("[App] Shutdown: closing DB")
    await close_db_pool()
    logger.info("[App] Shutdown complete")


app.include_router(health_router)
app.include_router(auth_router)
app.include_router(inference_router)
app.include_router(training_router)
