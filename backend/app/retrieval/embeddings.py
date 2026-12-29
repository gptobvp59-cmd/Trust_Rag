import hashlib
import math
from typing import List, Optional
from backend.app.utils.helpers import tokenize_simple
from backend.app.utils.logging import get_logger

logger = get_logger(__name__)


def _fallback_hash_embedding(text: str, dims: int = 384) -> List[float]:
    vec = [0.0] * dims
    for tok in tokenize_simple(text):
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dims
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class EmbeddingService:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model: Optional[object] = None
        self._load_attempted = False
        self.last_mode: str = "HASH_FALLBACK"
        self.last_error: Optional[str] = None
        self.embedding_dim: int = 384

    def _lazy_load(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
            self.last_mode = "MODEL"
            self.last_error = None
            dim = getattr(self._model, "get_sentence_embedding_dimension", lambda: 384)()
            if isinstance(dim, int) and dim > 0:
                self.embedding_dim = dim
            logger.info("Loaded SentenceTransformer model %s on %s (dim=%d)", self.model_name, self.device, self.embedding_dim)
        except Exception as exc:
            self.last_mode = "HASH_FALLBACK"
            self.last_error = str(exc)
            logger.warning(
                "SentenceTransformer model '%s' unavailable locally (%s); using deterministic hash fallback (HASH_FALLBACK).",
                self.model_name,
                exc,
            )
            self._model = None

    def unload(self) -> None:
        self._model = None
        self._load_attempted = False

    def encode(self, texts: List[str], batch_size: int = 16) -> List[List[float]]:
        if not texts:
            return []
        self._lazy_load()
        if self._model is not None:
            vectors = self._model.encode(
                texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
            )
            self.last_mode = "MODEL"
            out = [v.tolist() for v in vectors]
            if out and out[0]:
                self.embedding_dim = len(out[0])
            return out
        self.last_mode = "HASH_FALLBACK"
        self.embedding_dim = 384
        return [_fallback_hash_embedding(t, dims=384) for t in texts]

    def encode_query(self, text: str) -> List[float]:
        vectors = self.encode([text])
        return vectors[0] if vectors else [0.0] * self.embedding_dim

