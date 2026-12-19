from dataclasses import dataclass
from typing import List, Optional
from backend.app.retrieval.hybrid_retriever import RetrievedChunk
from backend.app.verification.nli_verifier import BaseNLIVerifier, NLIScores


@dataclass
class ClaimVerificationResult:
    claim_index: int
    claim_text: str
    label: str
    confidence: float
    entailment_score: float
    contradiction_score: float
    neutral_score: float
    source_document: Optional[str]
    source_page: Optional[int]
    supporting_evidence: Optional[str]
    contradicting_evidence: Optional[str]
    has_conflict: bool = False
    classification_reason: str = ""


class EvidenceMatcher:
    def __init__(self, verifier: BaseNLIVerifier, support_threshold: float = 0.65, contradiction_threshold: float = 0.55):
        self.verifier = verifier
        self.support_threshold = support_threshold
        self.contradiction_threshold = contradiction_threshold

    def match(self, claim_index: int, claim_text: str, evidence_chunks: List[RetrievedChunk]) -> ClaimVerificationResult:
        if not evidence_chunks:
            return ClaimVerificationResult(
                claim_index=claim_index,
                claim_text=claim_text,
                label="UNSUPPORTED",
                confidence=0.90,
                entailment_score=0.05,
                contradiction_score=0.05,
                neutral_score=0.90,
                source_document=None,
                source_page=None,
                supporting_evidence=None,
                contradicting_evidence=None,
                has_conflict=False,
                classification_reason="No retrieved evidence passages available to verify this claim.",
            )

        best_sup_chunk: Optional[RetrievedChunk] = None
        best_sup_scores = NLIScores(entailment=-1.0, contradiction=0.0, neutral=1.0)
        best_con_chunk: Optional[RetrievedChunk] = None
        best_con_scores = NLIScores(entailment=0.0, contradiction=-1.0, neutral=1.0)
        best_chunk = evidence_chunks[0]
        best_scores = NLIScores(entailment=0.0, contradiction=0.0, neutral=1.0)
        best_signal = -1.0

        for chunk in evidence_chunks:
            scores = self.verifier.score(chunk.chunk_text, claim_text)
            if scores.entailment > best_sup_scores.entailment:
                best_sup_scores = scores
                best_sup_chunk = chunk
            if scores.contradiction > best_con_scores.contradiction:
                best_con_scores = scores
                best_con_chunk = chunk
            signal = max(scores.entailment, scores.contradiction)
            if signal > best_signal:
                best_signal = signal
                best_scores = scores
                best_chunk = chunk

        has_support = best_sup_chunk is not None and best_sup_scores.entailment >= self.support_threshold
        has_contradict = best_con_chunk is not None and best_con_scores.contradiction >= self.contradiction_threshold
        has_conflict = bool(has_support and has_contradict)

        sup_snippet = (
            f"[{best_sup_chunk.filename} p.{best_sup_chunk.page_number}] {best_sup_chunk.chunk_text[:280]}"
            if best_sup_chunk and best_sup_scores.entailment >= self.support_threshold * 0.65
            else None
        )
        con_snippet = (
            f"[{best_con_chunk.filename} p.{best_con_chunk.page_number}] {best_con_chunk.chunk_text[:280]}"
            if best_con_chunk and has_contradict
            else None
        )

        if has_conflict:
            label = "UNCERTAIN"
            ent_out = best_sup_scores.entailment
            con_out = best_con_scores.contradiction
            neu_out = max(best_sup_scores.neutral, best_con_scores.neutral)
            chosen_chunk = best_sup_chunk or best_chunk
            conf = max(0.35, 1.0 - abs(ent_out - con_out) * 0.5 - 0.3)
            reason = (
                f"Conflicting evidence detected: {best_sup_chunk.filename} (p.{best_sup_chunk.page_number}) supports "
                f"({ent_out:.2f}) while {best_con_chunk.filename} (p.{best_con_chunk.page_number}) contradicts ({con_out:.2f})."
            )
        elif has_contradict:
            label = "CONTRADICTED"
            ent_out = best_con_scores.entailment
            con_out = best_con_scores.contradiction
            neu_out = best_con_scores.neutral
            chosen_chunk = best_con_chunk or best_chunk
            conf = max(con_out, 1.0 - ent_out)
            reason = f"Contradicted by {chosen_chunk.filename} (p.{chosen_chunk.page_number}) with contradiction score {con_out:.2f} >= {self.contradiction_threshold:.2f}."
        elif has_support:
            label = "SUPPORTED"
            ent_out = best_sup_scores.entailment
            con_out = best_sup_scores.contradiction
            neu_out = best_sup_scores.neutral
            chosen_chunk = best_sup_chunk or best_chunk
            conf = max(ent_out, 1.0 - con_out)
            reason = f"Entailed by {chosen_chunk.filename} (p.{chosen_chunk.page_number}) with entailment score {ent_out:.2f} >= {self.support_threshold:.2f}."
        elif best_sup_scores.entailment >= self.support_threshold * 0.65:
            label = "UNCERTAIN"
            ent_out = best_sup_scores.entailment
            con_out = best_sup_scores.contradiction
            neu_out = best_sup_scores.neutral
            chosen_chunk = best_sup_chunk or best_chunk
            conf = max(ent_out, neu_out)
            reason = f"Partial evidence signal ({ent_out:.2f}) fell below full support threshold ({self.support_threshold:.2f})."
        else:
            label = "UNSUPPORTED"
            ent_out = best_scores.entailment
            con_out = best_scores.contradiction
            neu_out = best_scores.neutral
            chosen_chunk = best_chunk
            conf = max(neu_out, 1.0 - best_sup_scores.entailment)
            reason = f"No retrieved passage reached support ({self.support_threshold:.2f}) or contradiction ({self.contradiction_threshold:.2f}) threshold."

        return ClaimVerificationResult(
            claim_index=claim_index,
            claim_text=claim_text,
            label=label,
            confidence=round(min(1.0, max(0.0, conf)), 4),
            entailment_score=round(max(0.0, ent_out), 4),
            contradiction_score=round(max(0.0, con_out), 4),
            neutral_score=round(max(0.0, neu_out), 4),
            source_document=chosen_chunk.filename if chosen_chunk else None,
            source_page=chosen_chunk.page_number if chosen_chunk else None,
            supporting_evidence=sup_snippet if label in ("SUPPORTED", "UNCERTAIN") or has_conflict else None,
            contradicting_evidence=con_snippet if label == "CONTRADICTED" or has_conflict else None,
            has_conflict=has_conflict,
            classification_reason=reason,
        )

