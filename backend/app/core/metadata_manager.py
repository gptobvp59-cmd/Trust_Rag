from typing import Dict, Any


class MetadataManager:
    @staticmethod
    def build_chunk_metadata(
        document_id: str,
        filename: str,
        page_number: int,
        chunk_id: str,
        embedding_model: str,
        doc_hash: str,
    ) -> Dict[str, Any]:
        return {
            "document_id": document_id,
            "filename": filename,
            "page_number": page_number,
            "chunk_id": chunk_id,
            "embedding_model": embedding_model,
            "doc_hash": doc_hash,
        }
