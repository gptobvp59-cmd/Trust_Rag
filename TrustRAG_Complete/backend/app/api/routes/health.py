from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from backend.app.config import get_settings
from backend.app.database.database import backup_sqlite_db, get_db
from backend.app.dependencies import get_embedding_service, get_nli_verifier, get_or_create_model_config

router = APIRouter(prefix="/api", tags=["Health"])


@router.get("/health")
def health_check(db: Session = Depends(get_db)):
    s = get_settings()
    cfg = get_or_create_model_config(db)
    emb = get_embedding_service(cfg.embedding_model, s.device)
    verifier = get_nli_verifier(cfg.verifier_model, s.device)
    return {
        "status": "ok",
        "backend": "fastapi",
        "database": "sqlite",
        "app": s.app_name,
        "device": s.device,
        "geminiConfigured": bool(s.gemini_api_key.strip()),
        "groqConfigured": bool(s.groq_api_key.strip()),
        "huggingfaceConfigured": bool(s.huggingface_api_token.strip()),
        "activeProvider": cfg.active_provider,
        "llm_provider": cfg.active_provider,
        "embeddingModel": cfg.embedding_model,
        "embedding_model": cfg.embedding_model,
        "embeddingMode": emb.last_mode,
        "verifierModel": cfg.verifier_model,
        "verifier_model": cfg.verifier_model,
        "verificationMode": verifier.last_mode,
        "authRequired": s.require_api_auth,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.post("/system/backup")
def create_database_backup():
    s = get_settings()
    if not s.database_url.startswith("sqlite:///"):
        raise HTTPException(status_code=400, detail="SQLite backup only supported for sqlite:/// URLs.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dst = backup_sqlite_db(f"backups/trustrag_{stamp}.db")
    return {"ok": True, "backupPath": str(dst.name), "timestamp": stamp}

