import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from backend.app.core.chunking import chunk_pages
from backend.app.core.document_processor import DocumentProcessor
from backend.app.core.query_processor import QueryProcessor
from backend.app.correction.adaptive_controller import AdaptiveCorrectionController
from backend.app.database.migrations import apply_sqlite_migrations
from backend.app.evaluation.benchmark_runner import BenchmarkRunner
from backend.app.generation.llm_interface import LLMProvider, LLMResponse
from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.embeddings import EmbeddingService
from backend.app.retrieval.hybrid_retriever import HybridRetriever
from backend.app.retrieval.semantic_retriever import SemanticRetriever
from backend.app.retrieval.vector_store import FaissVectorStore
from backend.app.verification.evidence_matcher import EvidenceMatcher
from backend.app.verification.nli_verifier import CrossEncoderNLIVerifier
from backend.app.verification.verification_report import VerificationPipeline


class _PipelineTestLLM(LLMProvider):
    name = "e2e-scripted"

    def generate(self, prompt: str, system_instruction: str = "", model=None) -> LLMResponse:
        if "insufficient" in prompt.lower() and "trustrag" in prompt.lower():
            return LLMResponse(
                text="TrustRAG performs calibrated abstention when evidence remains insufficient.",
                provider=self.name,
                model="e2e-v1",
            )
        return LLMResponse(
            text="TrustRAG combines hybrid retrieval and NLI verification to reduce hallucinations.",
            provider=self.name,
            model="e2e-v1",
        )

    def test_connection(self):
        return True, "ok"


class TestEndToEndWorkflow(unittest.TestCase):
    def test_full_e2e_ingestion_retrieval_verification_correction_and_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "e2e.db"
            index_dir = tmp_path / "faiss"
            apply_sqlite_migrations(db_path)

            # 1. Process real document
            proc = DocumentProcessor()
            raw = (
                b"TrustRAG combines hybrid retrieval and NLI verification to reduce hallucinations.\n"
                b"TrustRAG performs calibrated abstention when evidence remains insufficient.\n"
            )
            outcome = proc.extract_with_metadata(raw, "trustrag_overview.md")
            chunks = chunk_pages(outcome.pages, chunk_size=300, chunk_overlap=50)

            # 2. Embed & persist FAISS + SQLite records
            emb = EmbeddingService()
            chunk_texts = [c.chunk_text for c in chunks]
            vectors = emb.encode(chunk_texts)
            chunk_ids = [f"e2e-c-{i}" for i in range(len(chunk_texts))]

            vs = FaissVectorStore(index_dir=str(index_dir))
            vs.build(chunk_ids, vectors, persist=True, model_name=emb.model_name, embedding_mode=emb.last_mode)

            conn = sqlite3.connect(db_path)
            conn.execute(
                "INSERT INTO documents (id, filename, file_type, file_size, page_count, chunk_count, doc_hash, embedding_model, embedding_mode, status, raw_text, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "e2e-doc-1",
                    outcome.safe_filename,
                    outcome.file_type,
                    len(raw),
                    len(outcome.pages),
                    len(chunks),
                    outcome.doc_hash,
                    emb.model_name,
                    emb.last_mode,
                    "processed",
                    outcome.full_text,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
            conn.close()

            # 3. Reload FAISS store & run Hybrid Search + NLI + Adaptive Controller
            reloaded_vs = FaissVectorStore(index_dir=str(index_dir))
            self.assertTrue(
                reloaded_vs.load(
                    expected_model_name=emb.model_name,
                    expected_dim=len(vectors[0]),
                    fallback_vectors=vectors,
                )
            )
            bm25 = BM25Retriever()
            bm25.fit(chunk_ids, chunk_texts)
            hybrid = HybridRetriever(SemanticRetriever(emb, reloaded_vs), bm25)
            hybrid.set_metadata(
                {
                    cid: {
                        "document_id": "e2e-doc-1",
                        "filename": outcome.safe_filename,
                        "page_number": 1,
                        "chunk_text": txt,
                    }
                    for cid, txt in zip(chunk_ids, chunk_texts)
                }
            )

            verifier = VerificationPipeline(
                EvidenceMatcher(CrossEncoderNLIVerifier(), support_threshold=0.35), min_support_ratio=0.6
            )
            ctrl = AdaptiveCorrectionController(QueryProcessor(), hybrid, _PipelineTestLLM(), verifier)

            # 4. Compare Baseline vs TrustRAG via BenchmarkRunner
            runner = BenchmarkRunner(ctrl)
            samples = [
                {
                    "id": "e2e-s1",
                    "question": "How does TrustRAG reduce hallucinations?",
                    "reference_answer": "Hybrid retrieval and NLI verification.",
                    "supporting_context": chunk_texts[0],
                    "relevant_doc_ids": ["trustrag_overview.md"],
                    "relevant_passage_ids": [],
                }
            ]
            baseline = runner.evaluate_samples(samples, adaptive=False, top_k=3)
            trustrag = runner.evaluate_samples(samples, adaptive=True, top_k=3)
            self.assertTrue(baseline["is_ground_truth_based"])
            self.assertTrue(trustrag["is_ground_truth_based"])
            self.assertEqual(trustrag["recall_at_k"], 1.0)
            self.assertGreater(trustrag["answer_faithfulness"], 0.0)


if __name__ == "__main__":
    unittest.main()
