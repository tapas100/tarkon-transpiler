"""
FastAPI application — Conversational Transpiler Layer.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .config import settings
from .llm_client import llm_client
from .models import TranspileRequest, TranspileResponse
from .transpiler import transpiler

logging.basicConfig(level=settings.LOG_LEVEL)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("tarkon-transpiler starting (model=%s, llm_enabled=%s)",
                settings.LLM_MODEL, settings.LLM_ENABLED)
    yield
    await llm_client.aclose()
    logger.info("tarkon-transpiler shut down")


app = FastAPI(
    title=settings.APP_NAME,
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Auth dependency
# ---------------------------------------------------------------------------

async def verify_api_key(request: Request) -> None:
    """Skip auth if API_KEY not configured."""
    if not settings.API_KEY:
        return
    key = request.headers.get("X-API-Key", "")
    if key != settings.API_KEY:
        raise HTTPException(status_code=403, detail="Invalid or missing API key")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "llm_enabled": settings.LLM_ENABLED,
        "model": settings.LLM_MODEL,
    }


@app.post("/transpile", response_model=TranspileResponse)
async def transpile(
    req: TranspileRequest,
    _: None = Depends(verify_api_key),
) -> TranspileResponse:
    return await transpiler.transpile(req)


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    return PlainTextResponse(
        content=generate_latest().decode("utf-8"),
        media_type=CONTENT_TYPE_LATEST,
    )
