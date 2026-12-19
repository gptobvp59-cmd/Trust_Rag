import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from backend.app.utils.logging import get_logger

logger = get_logger(__name__)

VECTOR_INDEX_SCHEMA_VERSION = "2.0"


class FaissVectorStore:
    def __init__(self, index_dir: str = "vector_store"):
        self.index_dir = Path(index_dir)
        self._ids: List[str] = []
        self._vectors: List[List[float]] = []
        self._index = None
        self.vector_dim: int = 0
        self.metadata: Dict[str, Any] = {}

    @property
    def chunk_ids(self) -> List[str]:
        return list(self._ids)

    def _validate_vectors(self, chunk_ids: List[str], vectors: List[List[float]]) -> int:
        if len(chunk_ids) != len(vectors):
            raise ValueError(
                f"Chunk ID count ({len(chunk_ids)}) does not match vector count ({len(vectors)})."
            )
        if not vectors:
            return 0
        dim = len(vectors[0])
        if dim <= 0:
            raise ValueError("Embedding vectors must have positive dimension (> 0).")
        for idx, vec in enumerate(vectors):
            if len(vec) != dim:
                raise ValueError(
                    f"Vector dimension mismatch at index {idx}: expected {dim}, got {len(vec)}."
                )
        return dim

    def build(
        self,
        chunk_ids: List[str],
        vectors: List[List[float]],
        persist: bool = False,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_mode: str = "HASH_FALLBACK",
    ) -> None:
        dim = self._validate_vectors(chunk_ids, vectors)
        self._ids = list(chunk_ids)
        self._vectors = [list(v) for v in vectors]
        self.vector_dim = dim
        self._index = None
        self.metadata = {
            "schema_version": VECTOR_INDEX_SCHEMA_VERSION,
            "model_name": model_name,
            "embedding_mode": embedding_mode,
            "vector_dim": dim,
            "chunk_count": len(self._ids),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        if not vectors:
            if persist:
                self._clear_disk()
            return

        try:
            import faiss
            import numpy as np

            arr = np.array(self._vectors, dtype="float32")
            faiss.normalize_L2(arr)
            index = faiss.IndexFlatIP(arr.shape[1])
            index.add(arr)
            self._index = index
            if persist:
                self._persist_disk(faiss, index)
        except ImportError:
            logger.info("faiss-cpu unavailable; keeping pure-Python vector cosine index in memory (dim=%d).", dim)
            if persist:
                self._persist_metadata_only()
        except Exception as exc:
            logger.exception("Failed building FAISS index (falling back to pure-Python cosine search): %s", exc)
            self._index = None
            if persist:
                self._persist_metadata_only()

    def _persist_metadata_only(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        (self.index_dir / "chunk_ids.json").write_text(json.dumps(self._ids), encoding="utf-8")
        (self.index_dir / "index_meta.json").write_text(
            json.dumps(self.metadata, indent=2), encoding="utf-8"
        )

    def _persist_disk(self, faiss_mod, index) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss_mod.write_index(index, str(self.index_dir / "trustrag.faiss"))
        self._persist_metadata_only()

    def load(
        self,
        expected_model_name: Optional[str] = None,
        expected_dim: Optional[int] = None,
        fallback_vectors: Optional[List[List[float]]] = None,
    ) -> bool:
        ids_path = self.index_dir / "chunk_ids.json"
        meta_path = self.index_dir / "index_meta.json"
        faiss_path = self.index_dir / "trustrag.faiss"
        if not ids_path.exists() or not meta_path.exists():
            return False

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            ids = json.loads(ids_path.read_text(encoding="utf-8"))
            if expected_model_name and meta.get("model_name") != expected_model_name:
                logger.warning(
                    "Persisted index model mismatch (%s != %s); rebuild required.",
                    meta.get("model_name"),
                    expected_model_name,
                )
                return False
            if expected_dim and int(meta.get("vector_dim", 0)) != expected_dim:
                logger.warning(
                    "Persisted index vector_dim mismatch (%s != %s); rebuild required.",
                    meta.get("vector_dim"),
                    expected_dim,
                )
                return False
            if int(meta.get("chunk_count", -1)) != len(ids):
                logger.warning("Persisted index chunk_count mismatch; rebuild required.")
                return False

            self._ids = ids
            self.vector_dim = int(meta.get("vector_dim", 0))
            self.metadata = meta
            if fallback_vectors is not None:
                self._vectors = [list(v) for v in fallback_vectors]

            if faiss_path.exists():
                import faiss

                loaded = faiss.read_index(str(faiss_path))
                if loaded.d != self.vector_dim or loaded.ntotal != len(ids):
                    logger.warning("FAISS on-disk dimensions/count mismatch; rebuild required.")
                    return False
                self._index = loaded
            return True
        except Exception as exc:
            logger.exception("Error loading persisted vector index from %s: %s", self.index_dir, exc)
            return False

    def _clear_disk(self) -> None:
        for fname in ("trustrag.faiss", "chunk_ids.json", "index_meta.json"):
            p = self.index_dir / fname
            if p.exists():
                p.unlink()

    def search(self, query_vec: List[float], top_k: int = 5) -> List[Tuple[str, float]]:
        if not self._ids:
            return []
        if self.vector_dim and len(query_vec) != self.vector_dim:
            raise ValueError(
                f"Query embedding dimension mismatch: index expects {self.vector_dim}, got {len(query_vec)}."
            )
        k = min(top_k, len(self._ids))
        if self._index is not None:
            try:
                import faiss
                import numpy as np

                q = np.array([query_vec], dtype="float32")
                faiss.normalize_L2(q)
                scores, indices = self._index.search(q, k)
                results = []
                for score, idx in zip(scores[0], indices[0]):
                    if idx >= 0:
                        results.append((self._ids[idx], float(max(0.0, score))))
                return results
            except Exception as exc:
                logger.exception("FAISS search failed; falling back to exact cosine scan: %s", exc)

        scored: List[Tuple[str, float]] = []
        q_norm = math.sqrt(sum(v * v for v in query_vec)) or 1.0
        for cid, vec in zip(self._ids, self._vectors):
            if len(vec) != len(query_vec):
                scored.append((cid, 0.0))
                continue
            dot = sum(a * b for a, b in zip(query_vec, vec))
            v_norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            scored.append((cid, max(0.0, dot / (q_norm * v_norm))))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

