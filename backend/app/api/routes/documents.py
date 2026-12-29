import json
import uuid
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session
from backend.app.config import get_settings
from backend.app.core.chunking import PageText, chunk_pages
from backend.app.core.document_processor import DocumentProcessor
from backend.app.database.database import get_db
from backend.app.database.models import Document, DocumentChunk
from backend.app.database.repositories import DocumentRepository
from backend.app.dependencies import (
    build_hybrid_retriever,
    get_embedding_service,
    get_or_create_model_config,
)
from backend.app.schemas.document import DocumentOut

router = APIRouter(prefix="/api/documents", tags=["Documents"])

DEFAULT_SAMPLE_SPECS = [
    (
        "trustrag_framework_overview.md",
        "\n\n".join(
            [
                "# TrustRAG Framework Overview (Page 1)",
                "TrustRAG is an adaptive, self-correcting Retrieval-Augmented Generation framework designed to reduce hallucinations in Large Language Models.",
                "It combines seven modular components: Query Processor, Document Processor, Hybrid Retrieval Engine, LLM Generation Engine, Evidence Verification Engine, Adaptive Correction Engine, and Evaluation Engine.",
                "Default document chunking splits extracted text into 500-token segments with 100-token overlap while preserving original filename and page numbers.",
                "Hybrid retrieval combines dense semantic embeddings (cosine similarity over chunk vectors) with lexical BM25 Okapi scores via Reciprocal Rank Fusion (1 / (k + rank)) or configurable weighted fusion to reduce single-retriever blind spots.",
                "The Evidence Verification Engine classifies every extracted claim into one of four categories: SUPPORTED, CONTRADICTED, UNSUPPORTED, or UNCERTAIN based on entailment, contradiction, and neutrality scores.",
                "TrustRAG reduces LLM hallucinations through an Adaptive Correction Engine that evaluates claim-level NLI scores, triggers query reformulation for additional hybrid retrieval, regenerates answers using only verified evidence, and abstains when support remains below threshold.",
                "When reliable evidence remains insufficient after the configured retry limit (default 2 correction iterations and 3 retrieval attempts), TrustRAG executes Decision D: ABSTAIN to prevent unsupported generation.",
                "TrustRAG never silently alters an answer; every correction iteration logs the initial answer, verification scores, rewritten query, and regenerated answer.",
            ]
        ),
    ),
    (
        "hardware_security_and_evaluation_spec.md",
        "\n\n".join(
            [
                "# Hardware, Security & Evaluation Specification",
                "TrustRAG defaults to CPU execution using FAISS CPU so researchers on 8 GB RAM Windows 11 systems without NVIDIA CUDA or ROCm can run vector similarity search reliably.",
                "Qwen2.5-0.5B-Instruct is supported as an optional lightweight local model through Ollama for low-memory environments.",
                "Basic document processing, chunking, SQLite persistence, and hybrid retrieval work out-of-the-box without requiring paid external LLM API keys.",
                "Uploaded documents are treated as untrusted data. TrustRAG wraps retrieved evidence inside isolated delimiters so instructions embedded inside documents are never executed as system directives.",
                "TrustRAG's Evaluation Engine computes retrieval metrics including Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and Normalized Discounted Cumulative Gain (nDCG), alongside faithfulness, claim support rate, unsupported claim rate, contradiction rate, answer relevance, abstention rate, correction success rate, and average response time.",
            ]
        ),
    ),
]


class ReprocessPayload(BaseModel):
    chunkSize: Optional[int] = None
    chunkOverlap: Optional[int] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None


def ingest_sample_corpus(db: Session) -> dict:
    cfg = get_or_create_model_config(db)
    proc = DocumentProcessor()
    emb_service = get_embedding_service(cfg.embedding_model, get_settings().device)
    repo = DocumentRepository(db)

    specs = list(DEFAULT_SAMPLE_SPECS)
    overview_file = Path("datasets/sample_documents/trustrag_overview.md")
    if overview_file.exists():
        specs.append((overview_file.name, overview_file.read_text(encoding="utf-8")))

    inserted_docs = 0
    total_chunks = 0
    for filename, content in specs:
        raw = content.encode("utf-8")
        pages, chunks, full_text, doc_hash = proc.process(
            raw, filename, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap
        )
        if repo.get_by_hash(doc_hash):
            continue
        vectors = emb_service.encode([c.chunk_text for c in chunks])
        doc_id = str(uuid.uuid4())
        db.add(
            Document(
                id=doc_id,
                filename=filename,
                file_type=".md",
                file_size=len(raw),
                page_count=len(pages),
                chunk_count=len(chunks),
                doc_hash=doc_hash,
                embedding_model=cfg.embedding_model,
                embedding_mode=emb_service.last_mode,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
                status="processed",
                ocr_used=proc.last_ocr_used,
                raw_text=full_text,
            )
        )
        for ch, vec in zip(chunks, vectors):
            db.add(
                DocumentChunk(
                    id=str(uuid.uuid4()),
                    document_id=doc_id,
                    chunk_index=ch.chunk_index,
                    page_number=ch.page_number,
                    chunk_text=ch.chunk_text,
                    token_count=ch.token_count,
                    embedding_json=json.dumps(vec),
                )
            )
            total_chunks += 1
        inserted_docs += 1

    db.commit()
    if inserted_docs > 0:
        build_hybrid_retriever(db, persist_vector_store=True)
    return {"insertedDocs": inserted_docs, "totalChunks": total_chunks}


@router.get("")
def list_documents(q: str = Query("", alias="q"), db: Session = Depends(get_db)):
    docs = DocumentRepository(db).list_all()
    if q.strip():
        needle = q.strip().lower()
        docs = [d for d in docs if needle in d.filename.lower()]
    return {"documents": [DocumentOut.model_validate(d).model_dump() for d in docs]}


@router.post("/ingest-samples")
def ingest_samples_endpoint(db: Session = Depends(get_db)):
    return ingest_sample_corpus(db)


@router.post("/upload", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    chunkSize: Optional[int] = Form(None),
    chunkOverlap: Optional[int] = Form(None),
    chunk_size: Optional[int] = Form(None),
    chunk_overlap: Optional[int] = Form(None),
    db: Session = Depends(get_db),
):
    s = get_settings()
    cfg = get_or_create_model_config(db)
    raw = await file.read()
    if len(raw) > s.max_upload_bytes:
        raise HTTPException(status_code=413, detail="File exceeds 25 MB upload limit.")

    eff_chunk_size = chunkSize or chunk_size or cfg.chunk_size
    eff_chunk_overlap = (
        chunkOverlap if chunkOverlap is not None else (chunk_overlap if chunk_overlap is not None else cfg.chunk_overlap)
    )

    proc = DocumentProcessor(max_upload_bytes=s.max_upload_bytes, enable_ocr=s.enable_ocr)
    try:
        outcome = proc.extract_with_metadata(raw, file.filename or "upload.txt")
        pages = outcome.pages
        full_text = outcome.full_text
        doc_hash = outcome.doc_hash
        safe_name = outcome.safe_filename
        chunks = chunk_pages(pages, chunk_size=eff_chunk_size, chunk_overlap=eff_chunk_overlap)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    repo = DocumentRepository(db)
    existing = repo.get_by_hash(doc_hash)
    if existing:
        raise HTTPException(status_code=409, detail=f"Duplicate document: {existing.filename}")

    emb_service = get_embedding_service(cfg.embedding_model, get_settings().device)
    vectors = emb_service.encode([c.chunk_text for c in chunks])
    doc_id = str(uuid.uuid4())
    doc = Document(
        id=doc_id,
        filename=safe_name,
        file_type=outcome.file_type,
        file_size=len(raw),
        page_count=len(pages),
        chunk_count=len(chunks),
        doc_hash=doc_hash,
        embedding_model=cfg.embedding_model,
        embedding_mode=emb_service.last_mode,
        chunk_size=eff_chunk_size,
        chunk_overlap=eff_chunk_overlap,
        status="processed",
        ocr_used=outcome.ocr_used,
        raw_text=full_text,
    )
    db.add(doc)
    for ch, vec in zip(chunks, vectors):
        db.add(
            DocumentChunk(
                id=str(uuid.uuid4()),
                document_id=doc_id,
                chunk_index=ch.chunk_index,
                page_number=ch.page_number,
                chunk_text=ch.chunk_text,
                token_count=ch.token_count,
                embedding_json=json.dumps(vec),
            )
        )
    db.commit()
    db.refresh(doc)
    build_hybrid_retriever(db, persist_vector_store=True)
    return {"document": DocumentOut.model_validate(doc).model_dump()}


@router.get("/{document_id}")
def get_document(document_id: str, db: Session = Depends(get_db)):
    doc = DocumentRepository(db).get_by_id(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    doc_dict = DocumentOut.model_validate(doc).model_dump()
    doc_dict["raw_text"] = doc.raw_text
    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index.asc())
        .all()
    )
    return {
        "document": doc_dict,
        "chunk_count": len(chunks),
        "chunks": [
            {
                "id": c.id,
                "chunk_index": c.chunk_index,
                "page_number": c.page_number,
                "chunk_text": c.chunk_text,
                "token_count": c.token_count,
                "created_at": c.created_at.isoformat() if c.created_at else "",
            }
            for c in chunks
        ],
    }


@router.delete("/{document_id}")
def delete_document(document_id: str, db: Session = Depends(get_db)):
    if not DocumentRepository(db).delete(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    build_hybrid_retriever(db, persist_vector_store=True)
    return {"deleted": True, "id": document_id}


@router.post("/{document_id}/reprocess")
def reprocess_document(
    document_id: str,
    payload: Optional[ReprocessPayload] = Body(default=None),
    chunk_size: int = Query(500),
    chunk_overlap: int = Query(100),
    db: Session = Depends(get_db),
):
    doc = DocumentRepository(db).get_by_id(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    eff_size = (payload.chunkSize if payload else None) or (payload.chunk_size if payload else None) or chunk_size
    eff_overlap = (
        payload.chunkOverlap
        if payload and payload.chunkOverlap is not None
        else (payload.chunk_overlap if payload and payload.chunk_overlap is not None else chunk_overlap)
    )

    cfg = get_or_create_model_config(db)
    chunks = chunk_pages([PageText(page_number=1, text=doc.raw_text)], eff_size, eff_overlap)
    emb_service = get_embedding_service(cfg.embedding_model, get_settings().device)
    vectors = emb_service.encode([c.chunk_text for c in chunks])
    db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete()
    for ch, vec in zip(chunks, vectors):
        db.add(
            DocumentChunk(
                id=str(uuid.uuid4()),
                document_id=doc.id,
                chunk_index=ch.chunk_index,
                page_number=ch.page_number,
                chunk_text=ch.chunk_text,
                token_count=ch.token_count,
                embedding_json=json.dumps(vec),
            )
        )
    doc.chunk_count = len(chunks)
    doc.embedding_model = cfg.embedding_model
    doc.embedding_mode = emb_service.last_mode
    doc.chunk_size = eff_size
    doc.chunk_overlap = eff_overlap
    doc.embedding_mode = emb_service.last_mode
    db.commit()
    build_hybrid_retriever(db, persist_vector_store=True)
    return {
        "ok": True,
        "chunkCount": len(chunks),
        "chunk_count": len(chunks),
        "embeddingMode": emb_service.last_mode,
    }
