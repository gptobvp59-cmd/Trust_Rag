import os
from functools import lru_cache
from typing import List
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "TrustRAG"
    environment: str = os.getenv("ENVIRONMENT", "development")
    # Single authoritative SQLite database shared across migrations and runtime
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./trustrag.db")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    verifier_model: str = os.getenv("VERIFIER_MODEL", "cross-encoder/nli-deberta-v3-small")
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    huggingface_api_token: str = os.getenv("HUGGINGFACE_API_TOKEN", "")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", os.getenv("DEFAULT_CHUNK_SIZE", "500")))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", os.getenv("DEFAULT_CHUNK_OVERLAP", "100")))
    semantic_top_k: int = int(os.getenv("SEMANTIC_TOP_K", "5"))
    bm25_top_k: int = int(os.getenv("BM25_TOP_K", "5"))
    final_top_k: int = int(os.getenv("FINAL_TOP_K", "5"))
    max_correction_iterations: int = int(os.getenv("MAX_CORRECTION_ITERATIONS", "2"))
    max_retrieval_attempts: int = int(os.getenv("MAX_RETRIEVAL_ATTEMPTS", "3"))
    min_claim_support_threshold: float = float(os.getenv("MIN_CLAIM_SUPPORT_THRESHOLD", "0.70"))
    support_entailment_threshold: float = float(os.getenv("SUPPORT_THRESHOLD", "0.65"))
    contradiction_threshold: float = float(os.getenv("CONTRADICTION_THRESHOLD", "0.55"))
    device: str = os.getenv("DEVICE", "cpu")
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
    allowed_origins: str = os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
    )
    require_api_auth: bool = os.getenv("REQUIRE_API_AUTH", "false").lower() == "true"
    api_auth_token: str = os.getenv("API_AUTH_TOKEN", "")
    rate_limit_per_minute: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))
    enable_ocr: bool = os.getenv("ENABLE_OCR", "false").lower() == "true"

    class Config:
        env_file = ".env"
        extra = "ignore"

    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache()
def get_settings() -> Settings:
    return Settings()

