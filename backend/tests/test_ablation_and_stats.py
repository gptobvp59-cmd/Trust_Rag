import csv
import io
import unittest

from backend.app.core.query_processor import QueryProcessor
from backend.app.correction.adaptive_controller import AdaptiveCorrectionController
from backend.app.evaluation.ablation_runner import ABLATION_VARIANTS, AblationStudyRunner
from backend.app.evaluation.paper_generator import generate_research_paper_package
from backend.app.evaluation.statistics import (
    build_reproducibility_report,
    compare_paired_variants,
    mcnemar_test,
    paired_t_test,
    summarize_values,
    wilcoxon_signed_rank_test,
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


class _DeterministicStubLLM(LLMProvider):
    name = "ablation-stub"

    def generate(self, prompt: str, system_instruction: str = "", model=None) -> LLMResponse:
        if "rewrite" in prompt.lower():
            return LLMResponse(text="TrustRAG hybrid retrieval FAISS BM25", provider=self.name, model="stub")
        return LLMResponse(
            text="TrustRAG combines dense semantic search with BM25 lexical retrieval and verifies claims.",
            provider=self.name,
            model="stub",
        )

    def test_connection(self):
        return True, "ok"


class TestStatisticsAndAblation(unittest.TestCase):
    def test_statistical_tests_and_validity_guardrails(self):
        # 1. Zero variance -> never claim significance
        same_a = [0.75, 0.75, 0.75, 0.75, 0.75, 0.75]
        same_b = [0.75, 0.75, 0.75, 0.75, 0.75, 0.75]
        res_zero = compare_paired_variants("base", "full", same_a, same_b)
        self.assertFalse(res_zero["statistically_significant"])
        self.assertEqual(res_zero["verdict"], "INSUFFICIENT_DATA_OR_ZERO_VARIANCE")

        # 2. Underpowered n = 3 -> valid=False and statistically_significant=False even with huge delta
        small_a = [0.20, 0.25, 0.22]
        small_b = [0.95, 0.96, 0.94]
        res_small = compare_paired_variants("base", "full", small_a, small_b)
        self.assertFalse(res_small["paired_t_test"]["valid"])
        self.assertFalse(res_small["wilcoxon_signed_rank"]["valid"])
        self.assertFalse(res_small["statistically_significant"])
        self.assertTrue(any("underpowered" in w.lower() for w in res_small["warnings"]))

        # 3. Well-powered n = 8 consistent tie-free improvement -> significant on both exact Wilcoxon and paired t-test
        a = [0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50]
        b = [0.60, 0.64, 0.68, 0.72, 0.76, 0.80, 0.84, 0.88]
        t_res = paired_t_test(a, b)
        w_res = wilcoxon_signed_rank_test(a, b)
        self.assertTrue(t_res["valid"])
        self.assertTrue(w_res["valid"])
        self.assertEqual(w_res["method"], "wilcoxon_exact")
        self.assertLess(t_res["p_value"], 0.001)
        self.assertLess(w_res["p_value"], 0.01)
        self.assertGreater(t_res["cohens_dz"], 2.0)
        self.assertAlmostEqual(w_res["effect_size_r"], 1.0)

        comp = compare_paired_variants(
            "base",
            "full",
            a,
            b,
            binary_a=[False] * 8,
            binary_b=[True] * 8,
        )
        self.assertTrue(comp["statistically_significant"])
        self.assertEqual(comp["verdict"], "SIGNIFICANT_PAIRED_DIFFERENCE")
        self.assertEqual(comp["mcnemar_test"]["discordant"], 8)
        self.assertLess(comp["mcnemar_test"]["p_value"], 0.01)

        # 4. Summary & McNemar edge case
        summary = summarize_values(b)
        self.assertEqual(summary["n"], 8)
        self.assertGreater(summary["ci95"], 0.0)
        mc_none = mcnemar_test([True, False], [True, False])
        self.assertFalse(mc_none["valid"])

        report = build_reproducibility_report(
            experiment_id="exp-1",
            experiment_name="Test Ablation",
            dataset_meta={"name": "hotpotqa", "isOfficial": True},
            model_config={"topK": 5},
            seed=42,
            num_runs=3,
            runtime_modes={"embedding_mode": "HASH_FALLBACK", "verification_mode": "HEURISTIC_FALLBACK", "device": "cpu"},
            statistical_comparisons=[comp],
        )
        self.assertEqual(report["random_seed"], 42)
        self.assertTrue(report["reproducibility_checklist"]["ground_truth_provenance_checked"])

    def test_six_variant_ablation_runner_and_exports(self):
        emb = EmbeddingService()
        texts = [
            "TrustRAG combines dense semantic search with BM25 lexical retrieval and verifies claims.",
            "FAISS CPU indexes dense embeddings for semantic document chunk search.",
            "Okapi BM25 scores lexical term frequency across indexed passages.",
        ]
        chunk_ids = ["c1", "c2", "c3"]
        vs = FaissVectorStore()
        vs.build(chunk_ids, emb.encode(texts))
        bm25 = BM25Retriever()
        bm25.fit(chunk_ids, texts)
        hybrid = HybridRetriever(SemanticRetriever(emb, vs), bm25)
        hybrid.set_metadata(
            {
                "c1": {"document_id": "d1", "filename": "arch.md", "page_number": 1, "chunk_text": texts[0]},
                "c2": {"document_id": "d2", "filename": "faiss.md", "page_number": 1, "chunk_text": texts[1]},
                "c3": {"document_id": "d3", "filename": "bm25.md", "page_number": 1, "chunk_text": texts[2]},
            }
        )
        ctrl = AdaptiveCorrectionController(
            QueryProcessor(),
            hybrid,
            _DeterministicStubLLM(),
            VerificationPipeline(EvidenceMatcher(CrossEncoderNLIVerifier(), support_threshold=0.35)),
        )
        runner = AblationStudyRunner(ctrl)
        samples = [
            {
                "id": "s1",
                "question": "How does TrustRAG retrieve and verify information?",
                "reference_answer": "Dense semantic search and BM25 lexical retrieval.",
                "supporting_context": texts[0],
                "relevant_doc_ids": ["arch.md"],
                "relevant_passage_ids": [],
            },
            {
                "id": "s2",
                "question": "What indexes dense embeddings in TrustRAG?",
                "reference_answer": "FAISS CPU.",
                "supporting_context": texts[1],
                "relevant_doc_ids": ["faiss.md"],
                "relevant_passage_ids": [],
            },
        ]
        study = runner.run_study(samples, top_k=2, num_runs=2, seed=123)
        variants = study["variants"]
        self.assertEqual(len(variants), len(ABLATION_VARIANTS))
        self.assertEqual([v["variant"] for v in variants], [c.variant_id for c in ABLATION_VARIANTS])

        for v in variants:
            self.assertEqual(v["num_runs"], 2)
            self.assertEqual(len(v["raw_runs"]), 2)
            self.assertTrue(v["is_ground_truth_based"])
            self.assertIn("std_faithfulness", v)
            self.assertIn("std_support_rate", v)
            self.assertIn("ablation_config", v)

        # Verify SVG, Markdown, and CSV outputs are valid and contain all 6 rows
        self.assertIn("<svg", study["svg_chart"])
        self.assertIn("</svg>", study["svg_chart"])
        self.assertIn("6. Full TrustRAG", study["markdown_table"])
        csv_rows = list(csv.DictReader(io.StringIO(study["csv_content"])))
        self.assertEqual(len(csv_rows), 6)
        self.assertIn("full_trustrag", [r["variant_id"] for r in csv_rows])
        self.assertGreaterEqual(len(study["statistical_comparisons"]), 5)

    def test_paper_generator_produces_all_19_sections_with_honest_flags(self):
        pkg = generate_research_paper_package(
            model_config={"active_provider": "gemini", "gemini_model": "gemini-2.5-flash", "final_top_k": 5},
            datasets=[{"name": "synthetic_sanity", "datasetType": "synthetic", "isOfficial": False, "sampleCount": 3, "version": "1.0", "license": "MIT", "split": "sanity"}],
            baseline_experiment={"id": "e1", "dataset_name": "synthetic_sanity", "dataset_source": "synthetic_sanity", "random_seed": 42, "repeated_runs": 1, "statistical_analysis_json": "{}"},
            baseline_metrics=[],
            ablation_experiment=None,
            ablation_metrics=[],
            runtime_modes={"embedding_mode": "HASH_FALLBACK", "verification_mode": "HEURISTIC_FALLBACK", "device": "cpu"},
        )
        self.assertEqual(len(pkg["sections"]), 19)
        self.assertEqual(pkg["sections"][0]["id"], "abstract")
        self.assertEqual(pkg["sections"][-1]["id"], "references")
        # Must flag synthetic baseline as requiring review / not claiming official benchmark results
        abl_sec = next(s for s in pkg["sections"] if s["id"] == "ablation_studies")
        self.assertTrue(abl_sec["requires_human_review"])
        self.assertIn("HUMAN REVIEW REQUIRED", pkg["markdown"])
        self.assertGreaterEqual(len(pkg["references"]), 7)


if __name__ == "__main__":
    unittest.main()
