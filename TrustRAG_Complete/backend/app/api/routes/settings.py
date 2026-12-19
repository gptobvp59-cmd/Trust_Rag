import time
from datetime import datetime, timezone
from typing import Optional
from fastapi import APIRouter, Body, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session
from backend.app.api.serializers import serialize_model_config
from backend.app.config import get_settings
from backend.app.database.database import get_db
from backend.app.dependencies import get_llm_provider, get_or_create_model_config, get_embedding_service, get_nli_verifier

router = APIRouter(prefix="/api/settings", tags=["Settings"])


class ProviderTestRequest(BaseModel):
    provider: str
    model: Optional[str] = None


@router.get("/models")
def get_model_settings(db: Session = Depends(get_db)):
    s = get_settings()
    cfg = get_or_create_model_config(db)
    return {
        "config": serialize_model_config(cfg),
        "envStatus": {
            "geminiConfigured": bool(s.gemini_api_key.strip()),
            "groqConfigured": bool(s.groq_api_key.strip()),
            "huggingfaceConfigured": bool(s.huggingface_api_token.strip()),
            "ollamaBaseUrl": cfg.ollama_base_url,
        },
    }


@router.put("/models")
def update_model_settings(payload: dict = Body(default={}), db: Session = Depends(get_db)):
    cfg = get_or_create_model_config(db)
    int_fields = {
        "semantic_top_k",
        "bm25_top_k",
        "final_top_k",
        "chunk_size",
        "chunk_overlap",
        "max_correction_iterations",
        "max_retrieval_attempts",
    }
    float_fields = {
        "semantic_weight",
        "bm25_weight",
        "support_threshold",
        "contradiction_threshold",
        "min_claim_support_ratio",
    }
    str_fields = {
        "active_provider",
        "gemini_model",
        "groq_model",
        "ollama_base_url",
        "ollama_model",
        "huggingface_model",
        "embedding_model",
        "verifier_model",
        "fusion_method",
    }
    for k, v in payload.items():
        if v is None:
            continue
        if k in int_fields:
            setattr(cfg, k, int(v))
        elif k in float_fields:
            setattr(cfg, k, float(v))
        elif k in str_fields:
            setattr(cfg, k, str(v))
    cfg.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(cfg)
    return {"config": serialize_model_config(cfg)}


@router.post("/test-provider")
def test_provider(payload: ProviderTestRequest, db: Session = Depends(get_db)):
    t0 = time.perf_counter()
    provider = get_llm_provider(payload.provider, db=db)
    ok, message = provider.test_connection()
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "ok": ok,
        "provider": payload.provider,
        "model": payload.model or getattr(provider, "default_model", ""),
        "latencyMs": latency_ms,
        "message": message,
    }
