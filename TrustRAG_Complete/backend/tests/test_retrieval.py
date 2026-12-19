import tempfile
import unittest
from pathlib import Path
from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.embeddings import EmbeddingService
from backend.app.retrieval.hybrid_retriever import HybridRetriever
from backend.app.retrieval.semantic_retriever import SemanticRetriever
from backend.app.retrieval.vector_store import FaissVectorStore


class TestHybridRetrieval(unittest.TestCase):
    def test_bm25_semantic_and_hybrid_ranking_and_fusion_modes(self):
        chunk_ids = ["c1", "c2", "c3"]
        texts = [
            "TrustRAG uses FAISS CPU and BM25 hybrid retrieval for evidence search.",
            "Solar panels convert sunlight into direct current electricity.",
            "NLI cross-encoders classify claims as supported, contradicted, or unsupported.",
        ]
        emb = EmbeddingService()
        vectors = emb.encode(texts)
        self.assertIn(emb.last_mode, {"MODEL", "HASH_FALLBACK"})
        self.assertGreater(len(vectors[0]), 0)

        vs = FaissVectorStore()
        vs.build(chunk_ids, vectors)
        bm25 = BM25Retriever()
        bm25.fit(chunk_ids, texts)

        for fusion in ("rrf", "weighted"):
            hybrid = HybridRetriever(SemanticRetriever(emb, vs), bm25)
            hybrid.set_metadata(
                {
                    cid: {
                        "document_id": "d1",
                        "filename": "spec.md",
                        "page_number": i + 1,
                        "chunk_text": txt,
                    }
                    for i, (cid, txt) in enumerate(zip(chunk_ids, texts))
                }
            )
            hits = hybrid.search("FAISS CPU hybrid retrieval", final_top_k=2, fusion_method=fusion)
            self.assertEqual(len(hits), 2)
            self.assertEqual(hits[0].chunk_id, "c1")
            self.assertGreaterEqual(hybrid.last_latency_ms, 0)

    def test_vector_store_disk_persistence_reload_and_dimension_validation(self):
        emb = EmbeddingService()
        chunk_ids = ["a1", "a2"]
        vectors = emb.encode(["alpha trustrag evidence", "beta verification pipeline"])

        with tempfile.TemporaryDirectory() as tmp:
            index_dir = Path(tmp) / "faiss_idx"
            vs = FaissVectorStore(index_dir=str(index_dir))
            vs.build(chunk_ids, vectors, persist=True, model_name=emb.model_name, embedding_mode=emb.last_mode)

            self.assertTrue((index_dir / "chunk_ids.json").exists())
            self.assertTrue((index_dir / "index_meta.json").exists())

            reloaded = FaissVectorStore(index_dir=str(index_dir))
            loaded_ok = reloaded.load(
                expected_model_name=emb.model_name,
                expected_dim=len(vectors[0]),
                fallback_vectors=vectors,
            )
            self.assertTrue(loaded_ok)
            self.assertEqual(reloaded.chunk_ids, chunk_ids)

            qvec = emb.encode_query("alpha trustrag")
            hits = reloaded.search(qvec, top_k=2)
            self.assertEqual(hits[0][0], "a1")

            # Dimension mismatch rejected cleanly
            with self.assertRaises(ValueError):
                reloaded.search([0.1, 0.2, 0.3], top_k=2)

            wrong_dim = FaissVectorStore(index_dir=str(index_dir))
            self.assertFalse(wrong_dim.load(expected_dim=999))

    def test_200_chunk_indexing_latency_under_budget(self):
        emb = EmbeddingService()
        chunk_ids = [f"chunk-{i}" for i in range(200)]
        texts = [f"Research passage number {i} discussing retrieval faithfulness and FAISS CPU latency." for i in range(200)]
        vectors = emb.encode(texts)
        vs = FaissVectorStore()
        vs.build(chunk_ids, vectors)
        bm25 = BM25Retriever()
        bm25.fit(chunk_ids, texts)
        hybrid = HybridRetriever(SemanticRetriever(emb, vs), bm25)
        hybrid.set_metadata(
            {
                cid: {"document_id": "d200", "filename": "large.txt", "page_number": 1, "chunk_text": t}
                for cid, t in zip(chunk_ids, texts)
            }
        )
        hits = hybrid.search("FAISS CPU latency passage 42", final_top_k=5)
        self.assertEqual(len(hits), 5)
        self.assertLess(hybrid.last_latency_ms, 5000)


if __name__ == "__main__":
    unittest.main()
