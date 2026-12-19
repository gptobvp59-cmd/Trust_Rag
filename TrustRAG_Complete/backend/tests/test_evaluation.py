import unittest
from backend.app.core.query_processor import QueryProcessor
from backend.app.correction.adaptive_controller import AdaptiveCorrectionController
from backend.app.evaluation.benchmark_runner import BenchmarkRunner
from backend.app.evaluation.retrieval_metrics import (
    mean_and_ci95,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from backend.app.generation.llm_interface import LLMProvider, LLMResponse
from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.embeddings import EmbeddingService
from backend.app.retrieval.hybrid_retriever import HybridRetriever
from backend.app.retrieval.semantic_retriever import SemanticRetriever
from backend.app.retrieval.vector_store import FaissVectorStore
from backend.app.verification.evidence_matcher import EvidenceMatcher
from backend.app.verification.nli_verifier import CrossEncoderNLIVerifier
from backend.app.verification.verification_report import VerificationPipeline


class _EchoLLM(LLMProvider):
    name = "eval-test"

    def generate(self, prompt: str, system_instruction: str = "", model=None) -> LLMResponse:
        return LLMResponse(
            text="TrustRAG uses FAISS CPU and BM25 hybrid retrieval.",
            provider=self.name,
            model="test",
        )

    def test_connection(self):
        return True, "ok"


class TestEvaluationMetricsAndRunner(unittest.TestCase):
    def test_ir_metrics_and_edge_cases(self):
        flags = [1, 0, 1, 0]
        self.assertAlmostEqual(precision_at_k(flags, 4), 0.5)
        self.assertAlmostEqual(recall_at_k(flags, 2, 4), 1.0)
        self.assertAlmostEqual(recall_at_k(flags, 4, 4), 0.5)
        self.assertAlmostEqual(mean_reciprocal_rank(flags), 1.0)
        self.assertAlmostEqual(mean_reciprocal_rank([0, 0, 1]), 1.0 / 3.0)
        self.assertEqual(precision_at_k([], 5), 0.0)
        self.assertEqual(recall_at_k([1, 1], 0, 5), 0.0)
        self.assertEqual(mean_reciprocal_rank([0, 0, 0]), 0.0)
        # Multi-relevant ideal DCG: only 1 of 3 relevant retrieved at rank 1 -> nDCG < 1.0
        self.assertLess(ndcg_at_k([1, 0, 0, 0], k=4, total_relevant=3), 0.6)
        self.assertAlmostEqual(ndcg_at_k([1, 1, 0, 0], k=4, total_relevant=2), 1.0)

    def test_mean_and_ci95(self):
        single = mean_and_ci95([0.8])
        self.assertEqual(single["mean"], 0.8)
        self.assertEqual(single["ci95"], 0.0)
        multi = mean_and_ci95([0.6, 0.8, 0.7, 0.9])
        self.assertAlmostEqual(multi["mean"], 0.75)
        self.assertGreater(multi["ci95"], 0.0)

    def test_runner_does_not_fabricate_gt_metrics_without_relevant_ids(self):
        emb = EmbeddingService()
        texts = ["TrustRAG uses FAISS CPU and BM25 hybrid retrieval."]
        vs = FaissVectorStore()
        vs.build(["c1"], emb.encode(texts))
        bm25 = BM25Retriever()
        bm25.fit(["c1"], texts)
        hybrid = HybridRetriever(SemanticRetriever(emb, vs), bm25)
        hybrid.set_metadata(
            {"c1": {"document_id": "d1", "filename": "trustrag_overview.md", "page_number": 1, "chunk_text": texts[0]}}
        )
        ctrl = AdaptiveCorrectionController(
            QueryProcessor(),
            hybrid,
            _EchoLLM(),
            VerificationPipeline(EvidenceMatcher(CrossEncoderNLIVerifier(), support_threshold=0.35)),
        )
        runner = BenchmarkRunner(ctrl)

        # Sample WITHOUT relevant_doc_ids -> must NOT fabricate precision/recall from token overlap
        no_gt_samples = [
            {
                "id": "no-gt-1",
                "question": "How does retrieval work?",
                "reference_answer": "FAISS CPU and BM25 hybrid retrieval",
                "supporting_context": texts[0],
                "relevant_doc_ids": [],
                "relevant_passage_ids": [],
            }
        ]
        res_no_gt = runner.evaluate_samples(no_gt_samples, adaptive=True, top_k=3)
        self.assertFalse(res_no_gt["is_ground_truth_based"])
        self.assertEqual(res_no_gt["precision_at_k"], 0.0)
        self.assertEqual(res_no_gt["recall_at_k"], 0.0)
        self.assertIn("heuristic_answer_lexical_overlap", res_no_gt["heuristic_metrics"])

        # Sample WITH ground-truth relevant_doc_ids -> computes real GT metrics
        gt_samples = [
            {
                "id": "gt-1",
                "question": "How does retrieval work?",
                "reference_answer": "FAISS CPU and BM25 hybrid retrieval",
                "supporting_context": texts[0],
                "relevant_doc_ids": ["trustrag_overview.md"],
                "relevant_passage_ids": [],
            }
        ]
        res_gt = runner.evaluate_repeated(gt_samples, adaptive=True, top_k=3, num_runs=2)
        self.assertTrue(res_gt["is_ground_truth_based"])
        self.assertGreater(res_gt["precision_at_k"], 0.0)
        self.assertEqual(res_gt["recall_at_k"], 1.0)
        self.assertEqual(res_gt["num_runs"], 2)


if __name__ == "__main__":
    unittest.main()
