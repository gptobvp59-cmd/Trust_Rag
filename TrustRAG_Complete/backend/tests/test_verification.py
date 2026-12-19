import unittest
from backend.app.retrieval.hybrid_retriever import RetrievedChunk
from backend.app.verification.evidence_matcher import EvidenceMatcher
from backend.app.verification.nli_verifier import (
    BaseNLIVerifier,
    CrossEncoderNLIVerifier,
    NLIScores,
    map_nli_logits,
)
from backend.app.verification.verification_report import VerificationPipeline


class DeterministicTestVerifier(BaseNLIVerifier):
    model_name = "test-nli"
    last_mode = "MODEL"

    def score(self, premise: str, hypothesis: str) -> NLIScores:
        if "quantum" in hypothesis.lower():
            return NLIScores(entailment=0.05, contradiction=0.05, neutral=0.90)
        if "never" in hypothesis.lower():
            return NLIScores(entailment=0.05, contradiction=0.85, neutral=0.10)
        return NLIScores(entailment=0.90, contradiction=0.05, neutral=0.05)


class ConflictingEvidenceVerifier(BaseNLIVerifier):
    model_name = "conflict-test-nli"
    last_mode = "MODEL"

    def score(self, premise: str, hypothesis: str) -> NLIScores:
        p = premise.lower()
        if "supports cpu" in p:
            return NLIScores(entailment=0.92, contradiction=0.03, neutral=0.05)
        if "never runs on cpu" in p:
            return NLIScores(entailment=0.04, contradiction=0.91, neutral=0.05)
        return NLIScores(entailment=0.1, contradiction=0.1, neutral=0.8)


class TestVerification(unittest.TestCase):
    def test_nli_logit_label_mapping_permutations(self):
        # CrossEncoder DeBERTa order: 0=contradiction, 1=entailment, 2=neutral
        deberta_map = {0: "contradiction", 1: "entailment", 2: "neutral"}
        scores = map_nli_logits([0.1, 4.5, 0.2], deberta_map)
        self.assertGreater(scores.entailment, 0.9)
        self.assertLess(scores.contradiction, 0.1)

        # Standard MNLI order: 0=CONTRADICTION, 1=NEUTRAL, 2=ENTAILMENT
        mnli_map = {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}
        scores2 = map_nli_logits([4.0, 0.1, 0.1], mnli_map)
        self.assertGreater(scores2.contradiction, 0.9)

    def test_claim_extraction_and_classification(self):
        evidence = [
            RetrievedChunk("c1", "d1", "guide.md", 2, "TrustRAG verifies every factual claim.", 0.9, 2.0, 0.9, 1, "rrf")
        ]
        pipeline = VerificationPipeline(EvidenceMatcher(DeterministicTestVerifier()), min_support_ratio=0.7)
        report = pipeline.verify(
            "TrustRAG verifies every factual claim. Quantum processors run on Mars. TrustRAG never checks evidence.",
            evidence,
        )
        self.assertEqual(report.total_claims, 3)
        self.assertEqual(report.supported_count, 1)
        self.assertEqual(report.unsupported_count, 1)
        self.assertEqual(report.contradicted_count, 1)
        self.assertEqual(report.overall_status, "NEEDS_CORRECTION")
        self.assertEqual(report.verification_mode, "MODEL")

    def test_conflicting_evidence_detection_retains_both_sides(self):
        evidence = [
            RetrievedChunk("c1", "d1", "doc_a.md", 1, "TrustRAG supports CPU execution out of the box.", 0.9, 2.0, 0.9, 1, "rrf"),
            RetrievedChunk("c2", "d2", "doc_b.md", 3, "TrustRAG never runs on CPU hardware.", 0.85, 1.8, 0.85, 2, "rrf"),
        ]
        pipeline = VerificationPipeline(
            EvidenceMatcher(ConflictingEvidenceVerifier(), support_threshold=0.65, contradiction_threshold=0.55),
            min_support_ratio=0.7,
        )
        report = pipeline.verify("TrustRAG supports CPU execution.", evidence)
        self.assertEqual(report.total_claims, 1)
        self.assertEqual(report.conflict_count, 1)
        self.assertEqual(report.uncertain_count, 1)
        claim = report.claims[0]
        self.assertEqual(claim.label, "UNCERTAIN")
        self.assertTrue(claim.has_conflict)
        self.assertIsNotNone(claim.supporting_evidence)
        self.assertIsNotNone(claim.contradicting_evidence)
        self.assertIn("Conflicting", claim.classification_reason)

    def test_nli_antonym_numeric_and_insufficient_evidence(self):
        evidence = [
            RetrievedChunk(
                "c1",
                "d1",
                "spec.md",
                1,
                "TrustRAG preserves complete correction history and uses 500 tokens chunk size on CPU.",
                0.9,
                2.0,
                0.9,
                1,
                "rrf",
            )
        ]
        verifier = CrossEncoderNLIVerifier()
        pipeline = VerificationPipeline(
            EvidenceMatcher(verifier, support_threshold=0.45, contradiction_threshold=0.55),
            min_support_ratio=0.7,
        )

        # Supported
        rep_sup = pipeline.verify("TrustRAG preserves complete correction history on CPU.", evidence)
        self.assertEqual(rep_sup.supported_count, 1)
        self.assertEqual(rep_sup.overall_status, "VERIFIED")
        self.assertIn(rep_sup.verification_mode, {"MODEL", "HEURISTIC_FALLBACK"})

        # Contradicted (antonym + negation + numeric mismatch)
        rep_con = pipeline.verify("TrustRAG deletes correction history and uses 9999 tokens on GPU.", evidence)
        self.assertEqual(rep_con.contradicted_count, 1)

        # Unsupported
        rep_unsup = pipeline.verify("Deep sea submarines navigate beneath Europa ice.", evidence)
        self.assertEqual(rep_unsup.unsupported_count, 1)

        # Insufficient evidence (empty corpus)
        rep_empty = pipeline.verify("TrustRAG preserves complete correction history.", [])
        self.assertEqual(rep_empty.overall_status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(rep_empty.unsupported_count, 1)


if __name__ == "__main__":
    unittest.main()
