from datetime import datetime
from typing import Optional
from pydantic import BaseModel


class DocumentOut(BaseModel):
    id: str
    filename: str
    file_type: str
    file_size: int
    page_count: int
    chunk_count: int
    doc_hash: str
    embedding_model: str
    embedding_mode: str = "HASH_FALLBACK"
    chunk_size: int
    chunk_overlap: int
    status: str
    ocr_used: bool = False
    created_at: Optional[datetime] = None

    class Config:
        from_attributes = True

