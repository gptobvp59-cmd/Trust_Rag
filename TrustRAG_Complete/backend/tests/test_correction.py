import unittest
from backend.app.core.query_processor import QueryProcessor
from backend.app.correction.adaptive_controller import AdaptiveCorrectionController
from backend.app.generation.llm_interface import LLMProvider, LLMResponse
from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.embeddings import EmbeddingService
from backend.app.retrieval.hybrid_retriever import HybridRetriever
from backend.app.retrieval.semantic_retriever import SemanticRetriever
from backend.app.retrieval.vector_store import FaissVectorStore
from backend.app.utils.exceptions import ProviderUnavailableError
from backend.app.verification.evidence_matcher import EvidenceMatcher
from backend.app.verification.nli_verifier import CrossEncoderNLIVerifier
from backend.app.verification.verification_report import VerificationPipeline


class ScriptedLLM(LLMProvider):
    name = "scripted-test"

    def __init__(self, responses):
        self.responses = list(responses)
        self.idx = 0

    def generate(self, prompt: str, system_instruction: str = "", model=None) -> LLMResponse:
        text = self.responses[min(self.idx, len(self.responses) - 1)]
        self.idx += 1
        return LLMResponse(text=text, provider=self.name, model="test")

    def test_connection(self):
        return True, "ok"


class OfflineLLM(LLMProvider):
    name = "offline-test"

    def generate(self, prompt: str, system_instruction: str = "", model=None) -> LLMResponse:
        raise ProviderUnavailableError("Provider offline")

    def test_connection(self):
        return False, "offline"


class TestAdaptiveCorrection(unittest.TestCase):
    def _build_retriever(self, texts):
        emb = EmbeddingService()
        cids = [f"c{i}" for i in range(len(texts))]
        vs = FaissVectorStore()
        vs.build(cids, emb.encode(texts))
        bm25 = BM25Retriever()
        bm25.fit(cids, texts)
        hybrid = HybridRetriever(SemanticRetriever(emb, vs), bm25)
        hybrid.set_metadata(
            {
                cid: {"document_id": "d1", "filename": "corpus.md", "page_number": 1, "chunk_text": t}
                for cid, t in zip(cids, texts)
            }
        )
        return hybrid

    def test_supported_immediate_accept_and_initial_report_preserved(self):
        retriever = self._build_retriever(
            ["TrustRAG uses hybrid retrieval combining semantic vectors and BM25 rankings."]
        )
        verifier = VerificationPipeline(
            EvidenceMatcher(CrossEncoderNLIVerifier(), support_threshold=0.35), min_support_ratio=0.7
        )
        llm = ScriptedLLM(["TrustRAG uses hybrid retrieval combining semantic vectors and BM25 rankings."])
        ctrl = AdaptiveCorrectionController(QueryProcessor(), retriever, llm, verifier, max_iterations=2)
        res = ctrl.run("How does TrustRAG retrieve evidence?")
        self.assertEqual(res.status, "ACCEPTED")
        self.assertEqual(res.generation_mode, "LLM")
        self.assertIsNotNone(res.initial_verification_report)
        self.assertEqual(res.correction_history[0].decision, "ACCEPT")

    def test_baseline_non_adaptive_skips_correction_loop(self):
        retriever = self._build_retriever(["TrustRAG preserves correction history."])
        verifier = VerificationPipeline(
            EvidenceMatcher(CrossEncoderNLIVerifier(), support_threshold=0.35), min_support_ratio=0.7
        )
        llm = ScriptedLLM(["Completely hallucinated statement about dolphins."])
        ctrl = AdaptiveCorrectionController(QueryProcessor(), retriever, llm, verifier, max_iterations=2)
        res = ctrl.run("Does TrustRAG preserve history?", adaptive=False)
        self.assertEqual(res.status, "ACCEPTED")
        self.assertEqual(len(res.correction_history), 0)
        self.assertEqual(res.initial_answer, res.final_answer)

    def test_contradicted_corrected_on_regeneration(self):
        retriever = self._build_retriever(
            ["TrustRAG preserves correction history on CPU with 500 tokens chunk size."]
        )
        verifier = VerificationPipeline(
            EvidenceMatcher(CrossEncoderNLIVerifier(), support_threshold=0.35, contradiction_threshold=0.55),
            min_support_ratio=0.65,
        )
        llm = ScriptedLLM(
            [
                "TrustRAG deletes correction history on GPU with 9999 tokens chunk size.",
                "TrustRAG preserves correction history on CPU with 500 tokens chunk size.",
            ]
        )
        ctrl = AdaptiveCorrectionController(QueryProcessor(), retriever, llm, verifier, max_iterations=2)
        res = ctrl.run("Does TrustRAG preserve correction history?")
        self.assertEqual(res.status, "CORRECTED")
        self.assertEqual(res.initial_verification_report.contradicted_count, 1)
        self.assertEqual(res.verification_report.contradicted_count, 0)
        decisions = [s.decision for s in res.correction_history]
        self.assertIn("RETRIEVE_AGAIN", decisions)
        self.assertIn("REGENERATE", decisions)
        self.assertEqual(decisions[-1], "ACCEPT")

    def test_unsupported_corrected_and_insufficient_evidence_abstains(self):
        retriever = self._build_retriever(
            ["TrustRAG uses adaptive correction with a maximum of 2 correction iterations."]
        )
        verifier = VerificationPipeline(
            EvidenceMatcher(CrossEncoderNLIVerifier(), support_threshold=0.35), min_support_ratio=0.6
        )
        llm = ScriptedLLM(
            [
                "Completely unrelated fabricated zebra migration pattern in Antarctica.",
                "TrustRAG uses adaptive correction with a maximum of 2 correction iterations.",
            ]
        )
        ctrl = AdaptiveCorrectionController(QueryProcessor(), retriever, llm, verifier, max_iterations=2)
        res = ctrl.run("How many correction iterations does TrustRAG use?")
        self.assertEqual(res.status, "CORRECTED")
        self.assertGreaterEqual(len(res.correction_history), 2)

        empty_retriever = self._build_retriever([])
        llm2 = ScriptedLLM(["Made up claim with no corpus backing."])
        ctrl2 = AdaptiveCorrectionController(QueryProcessor(), empty_retriever, llm2, verifier, max_iterations=1)
        res2 = ctrl2.run("What happened in 2099?")
        self.assertEqual(res2.status, "ABSTAINED")
        self.assertEqual(res2.correction_history[-1].decision, "ABSTAIN")

    def test_provider_unavailable_sets_extractive_fallback_mode_honestly(self):
        retriever = self._build_retriever(
            ["TrustRAG supports offline document extraction and hybrid retrieval."]
        )
        verifier = VerificationPipeline(
            EvidenceMatcher(CrossEncoderNLIVerifier(), support_threshold=0.35), min_support_ratio=0.6
        )
        ctrl = AdaptiveCorrectionController(QueryProcessor(), retriever, OfflineLLM(), verifier, max_iterations=1)
        res = ctrl.run("Does TrustRAG support offline extraction?")
        self.assertEqual(res.generation_mode, "EXTRACTIVE_FALLBACK")
        self.assertEqual(res.provider, "extractive-fallback")
        self.assertIn("corpus.md", res.final_answer)


if __name__ == "__main__":
    unittest.main()
