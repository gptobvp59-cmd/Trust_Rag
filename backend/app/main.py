import hmac
import time
from collections import defaultdict, deque
from typing import Deque, Dict
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from backend.app.api.routes import (
    chat,
    correction,
    dashboard,
    documents,
    evaluation,
    experiments,
    health,
    multimodal,
    queries,
    retrieval,
    settings,
    verification,
)
from backend.app.config import get_settings
from backend.app.database.database import Base, engine, resolve_sqlite_path
from backend.app.database.migrations import apply_sqlite_migrations

app_settings = get_settings()
if app_settings.database_url.startswith("sqlite:///"):
    apply_sqlite_migrations(resolve_sqlite_path(app_settings.database_url))
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="TrustRAG Research API",
    description="Adaptive Self-Correcting Retrieval-Augmented Generation Framework for Reducing Hallucinations in Large Language Models",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=app_settings.cors_origins_list(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

_rate_buckets: Dict[str, Deque[float]] = defaultdict(deque)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    path = request.url.path
    if request.method == "OPTIONS":
        return await call_next(request)

    if app_settings.require_api_auth and path.startswith("/api") and path != "/api/health":
        expected = app_settings.api_auth_token.strip()
        auth_header = request.headers.get("authorization", "")
        token = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        if not expected or not hmac.compare_digest(token, expected):
            return JSONResponse(status_code=401, content={"detail": "Valid Bearer API token required."})

    client_ip = request.client.host if request.client else "local"
    now = time.monotonic()
    bucket = _rate_buckets[client_ip]
    while bucket and (now - bucket[0]) > 60.0:
        bucket.popleft()
    if len(bucket) >= max(10, app_settings.rate_limit_per_minute):
        return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded. Try again shortly."})
    bucket.append(now)
    return await call_next(request)


app.include_router(health.router)
app.include_router(dashboard.router)
app.include_router(documents.router)
app.include_router(queries.router)
app.include_router(retrieval.router)
app.include_router(verification.router)
app.include_router(correction.router)
app.include_router(chat.router)
app.include_router(multimodal.router)
app.include_router(multimodal.ws_router)
app.include_router(evaluation.router)
app.include_router(experiments.router)
app.include_router(settings.router)

