import json
from functools import lru_cache
from typing import Dict, Optional
from sqlalchemy.orm import Session
from backend.app.config import get_settings
from backend.app.core.query_processor import QueryProcessor
from backend.app.correction.adaptive_controller import AdaptiveCorrectionController
from backend.app.database.models import Document, DocumentChunk, ModelConfiguration
from backend.app.generation.gemini_provider import GeminiProvider
from backend.app.generation.groq_provider import GroqProvider
from backend.app.generation.huggingface_provider import HuggingFaceProvider
from backend.app.generation.llm_interface import LLMProvider
from backend.app.generation.ollama_provider import OllamaProvider
from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.embeddings import EmbeddingService
from backend.app.retrieval.hybrid_retriever import HybridRetriever
from backend.app.retrieval.semantic_retriever import SemanticRetriever
from backend.app.retrieval.vector_store import FaissVectorStore
from backend.app.verification.evidence_matcher import EvidenceMatcher
from backend.app.verification.nli_verifier import CrossEncoderNLIVerifier
from backend.app.verification.verification_report import VerificationPipeline


@lru_cache(maxsize=4)
def get_embedding_service(model_name: Optional[str] = None, device: Optional[str] = None) -> EmbeddingService:
    s = get_settings()
    return EmbeddingService(model_name=model_name or s.embedding_model, device=device or s.device)


@lru_cache(maxsize=4)
def get_nli_verifier(model_name: Optional[str] = None, device: Optional[str] = None) -> CrossEncoderNLIVerifier:
    s = get_settings()
    return CrossEncoderNLIVerifier(model_name=model_name or s.verifier_model, device=device or s.device)


def get_or_create_model_config(db: Session) -> ModelConfiguration:
    cfg = db.query(ModelConfiguration).filter(ModelConfiguration.id == "default").first()
    if cfg is not None:
        return cfg
    s = get_settings()
    default_provider = (
        "groq"
        if s.groq_api_key
        else ("gemini" if s.gemini_api_key else s.llm_provider)
    )
    cfg = ModelConfiguration(
        id="default",
        active_provider=default_provider,
        gemini_model=s.gemini_model,
        groq_model=s.groq_model,
        ollama_base_url=s.ollama_base_url,
        ollama_model=s.ollama_model,
        huggingface_model="Qwen/Qwen2.5-1.5B-Instruct",
        embedding_model=s.embedding_model,
        verifier_model=s.verifier_model,
        semantic_top_k=s.semantic_top_k,
        bm25_top_k=s.bm25_top_k,
        final_top_k=s.final_top_k,
        fusion_method="rrf",
        semantic_weight=0.6,
        bm25_weight=0.4,
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        support_threshold=s.support_entailment_threshold,
        contradiction_threshold=s.contradiction_threshold,
        min_claim_support_ratio=s.min_claim_support_threshold,
        max_correction_iterations=s.max_correction_iterations,
        max_retrieval_attempts=s.max_retrieval_attempts,
    )
    db.add(cfg)
    db.commit()
    db.refresh(cfg)
    return cfg


def get_llm_provider(provider_name: Optional[str] = None, db: Optional[Session] = None) -> LLMProvider:
    s = get_settings()
    cfg = get_or_create_model_config(db) if db is not None else None
    chosen = (provider_name or (cfg.active_provider if cfg else s.llm_provider)).lower()
    if chosen == "gemini":
        return GeminiProvider(
            api_key=s.gemini_api_key,
            default_model=(cfg.gemini_model if cfg else s.gemini_model),
        )
    if chosen == "groq":
        return GroqProvider(
            api_key=s.groq_api_key,
            default_model=(cfg.groq_model if cfg else s.groq_model),
        )
    if chosen == "huggingface":
        return HuggingFaceProvider(
            api_token=s.huggingface_api_token,
            default_model=(cfg.huggingface_model if cfg else "Qwen/Qwen2.5-1.5B-Instruct"),
        )
    return OllamaProvider(
        base_url=(cfg.ollama_base_url if cfg else s.ollama_base_url),
        default_model=(cfg.ollama_model if cfg else s.ollama_model),
    )


def build_hybrid_retriever(db: Session, persist_vector_store: bool = False) -> HybridRetriever:
    cfg = get_or_create_model_config(db)
    settings = get_settings()
    emb_service = get_embedding_service(cfg.embedding_model, settings.device)
    # Resolve MODEL vs HASH_FALLBACK before validating persisted vectors.
    emb_service._lazy_load()
    rows = (
        db.query(DocumentChunk, Document.filename, Document.embedding_model, Document.embedding_mode)
        .join(Document, Document.id == DocumentChunk.document_id)
        .filter(Document.status == "processed")
        .order_by(DocumentChunk.document_id, DocumentChunk.chunk_index)
        .all()
    )
    chunk_ids = [ch.id for ch, _, _, _ in rows]
    texts = [ch.chunk_text for ch, _, _, _ in rows]
    meta: Dict[str, Dict] = {}
    vectors: List[List[float]] = []
    stored_models = set()
    stored_modes = set()
    valid_vectors = True
    for ch, fname, doc_model, doc_mode in rows:
        stored_models.add(doc_model or "")
        stored_modes.add(doc_mode or "")
        try:
            vec = json.loads(ch.embedding_json)
            if not isinstance(vec, list) or not vec or any(not isinstance(v, (int, float)) for v in vec):
                raise ValueError("invalid embedding vector")
            vectors.append([float(v) for v in vec])
        except Exception:
            valid_vectors = False
            vectors.append([])
        meta[ch.id] = {
            "document_id": ch.document_id, "filename": fname,
            "page_number": ch.page_number, "chunk_index": ch.chunk_index,
            "chunk_text": ch.chunk_text,
        }

    dims = {len(v) for v in vectors if v}
    needs_reembedding = (
        not valid_vectors or len(dims) > 1 or len(vectors) != len(rows)
        or (bool(rows) and stored_models != {cfg.embedding_model})
        or (bool(rows) and stored_modes != {emb_service.last_mode})
        or (bool(rows) and dims != {emb_service.embedding_dim})
    )
    if needs_reembedding and rows:
        # Re-embed every chunk with one model. Never mix vectors from different models/dimensions.
        vectors = emb_service.encode(texts)
        if len(vectors) != len(rows) or not vectors or len({len(v) for v in vectors}) != 1:
            raise RuntimeError("Embedding rebuild did not produce a consistent vector set; no index was built.")
        try:
            for (ch, _, _, _), vec in zip(rows, vectors):
                ch.embedding_json = json.dumps(vec)
            for doc_id in {ch.document_id for ch, _, _, _ in rows}:
                doc = db.query(Document).filter(Document.id == doc_id).first()
                if doc:
                    doc.embedding_model = cfg.embedding_model
                    doc.embedding_mode = emb_service.last_mode
            db.commit()
        except Exception:
            db.rollback()
            raise

    vs = FaissVectorStore()
    loaded = False
    if not persist_vector_store and chunk_ids and not needs_reembedding:
        loaded = vs.load(
            expected_model_name=emb_service.model_name,
            expected_dim=(len(vectors[0]) if vectors else None),
            fallback_vectors=vectors,
        )
        if loaded and (vs._ids != chunk_ids or len(vs._ids) != len(chunk_ids)):
            loaded = False
    if not loaded:
        vs.build(
            chunk_ids, vectors, persist=persist_vector_store,
            model_name=emb_service.model_name, embedding_mode=emb_service.last_mode,
        )

    bm25 = BM25Retriever()
    if chunk_ids:
        bm25.fit(chunk_ids, texts)
    semantic = SemanticRetriever(emb_service, vs)
    hybrid = HybridRetriever(semantic, bm25)
    hybrid.set_metadata(meta)
    return hybrid


def build_controller(db: Session, provider_name: Optional[str] = None) -> AdaptiveCorrectionController:
    cfg = get_or_create_model_config(db)
    retriever = build_hybrid_retriever(db)
    matcher = EvidenceMatcher(
        get_nli_verifier(),
        support_threshold=cfg.support_threshold,
        contradiction_threshold=cfg.contradiction_threshold,
    )
    verifier = VerificationPipeline(matcher, min_support_ratio=cfg.min_claim_support_ratio)
    return AdaptiveCorrectionController(
        query_processor=QueryProcessor(),
        retriever=retriever,
        llm_provider=get_llm_provider(provider_name, db=db),
        verifier=verifier,
        max_iterations=cfg.max_correction_iterations,
        max_retrievals=cfg.max_retrieval_attempts,
        min_support_ratio=cfg.min_claim_support_ratio,
    )
