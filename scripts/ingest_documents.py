"""CLI script to ingest sample or custom documents into the TrustRAG SQLite database."""
import json
import uuid
from pathlib import Path
from backend.app.config import get_settings
from backend.app.core.document_processor import DocumentProcessor
from backend.app.database.database import Base, SessionLocal, engine
from backend.app.database.models import Document, DocumentChunk
from backend.app.dependencies import get_embedding_service


def ingest_directory(folder: str = "datasets/sample_documents"):
    Base.metadata.create_all(bind=engine)
    s = get_settings()
    proc = DocumentProcessor()
    emb = get_embedding_service()
    db = SessionLocal()
    try:
        for file_path in Path(folder).glob("*"):
            if not file_path.is_file():
                continue
            raw = file_path.read_bytes()
            pages, chunks, full_text, doc_hash = proc.process(raw, file_path.name, s.chunk_size, s.chunk_overlap)
            if db.query(Document).filter(Document.doc_hash == doc_hash).first():
                print(f"Skipping duplicate: {file_path.name}")
                continue
            vectors = emb.encode([c.chunk_text for c in chunks])
            doc_id = str(uuid.uuid4())
            db.add(
                Document(
                    id=doc_id,
                    filename=file_path.name,
                    file_type=file_path.suffix.lower(),
                    file_size=len(raw),
                    page_count=len(pages),
                    chunk_count=len(chunks),
                    doc_hash=doc_hash,
                    embedding_model=s.embedding_model,
                    chunk_size=s.chunk_size,
                    chunk_overlap=s.chunk_overlap,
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
            db.commit()
            print(f"Ingested {file_path.name}: {len(chunks)} chunks")
    finally:
        db.close()


if __name__ == "__main__":
    ingest_directory()
