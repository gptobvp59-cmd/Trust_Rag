import time
from dataclasses import dataclass, field
from typing import List, Optional
from backend.app.core.query_processor import ProcessedQuery, QueryProcessor
from backend.app.correction.abstention import AbstentionHandler
from backend.app.correction.answer_corrector import AnswerCorrector
from backend.app.correction.query_rewriter import QueryRewriter
from backend.app.correction.retry_manager import RetryManager
from backend.app.generation.llm_interface import LLMProvider
from backend.app.generation.prompt_templates import SYSTEM_INSTRUCTION, build_grounded_prompt
from backend.app.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk
from backend.app.utils.exceptions import ProviderUnavailableError
from backend.app.verification.verification_report import VerificationPipeline, VerificationReportData


@dataclass
class CorrectionStep:
    iteration_number: int
    decision: str
    reason: str
    rewritten_query: Optional[str]
    additional_chunks_count: int
    candidate_answer: str
    support_rate_before: float
    support_rate_after: float
    report: VerificationReportData


@dataclass
class PipelineResult:
    query: str
    normalized_query: str
    initial_answer: str
    final_answer: str
    status: str
    confidence: float
    latency_ms: int
    retrieval_attempts: int
    evidence: List[RetrievedChunk]
    verification_report: VerificationReportData
    correction_history: List[CorrectionStep]
    initial_verification_report: Optional[VerificationReportData] = None
    query_analysis: Optional[ProcessedQuery] = None
    semantic_results: List[RetrievedChunk] = field(default_factory=list)
    bm25_results: List[RetrievedChunk] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    generation_mode: str = "LLM"


def _build_extractive_fallback(query: str, evidence: List[RetrievedChunk]) -> str:
    if not evidence:
        return f'No documents are currently indexed in the Knowledge Base to answer "{query}".'
    snippets = [
        f"According to {e.filename} (page {e.page_number}), {e.chunk_text[:240].strip()} [Source {idx + 1}]."
        for idx, e in enumerate(evidence[:3])
    ]
    return " ".join(snippets)


class AdaptiveCorrectionController:
    def __init__(
        self,
        query_processor: QueryProcessor,
        retriever: HybridRetriever,
        llm_provider: LLMProvider,
        verifier: VerificationPipeline,
        max_iterations: int = 2,
        max_retrievals: int = 3,
        min_support_ratio: float = 0.70,
    ):
        self.query_processor = query_processor
        self.retriever = retriever
        self.llm_provider = llm_provider
        self.verifier = verifier
        self.max_iterations = max(0, max_iterations)
        self.max_retrievals = max(1, max_retrievals)
        self.min_support_ratio = min_support_ratio

    def _meets_acceptance_gate(self, report: VerificationReportData, evidence: List[RetrievedChunk]) -> bool:
        return bool(
            evidence
            and report.total_claims > 0
            and report.support_rate >= self.min_support_ratio
            and report.contradicted_count == 0
            and report.conflict_count == 0
        )

    def run(
        self,
        query: str,
        model: Optional[str] = None,
        adaptive: bool = True,
        context: Optional[str] = None,
        retrieval_mode: str = "hybrid",
        verify_in_pipeline: bool = True,
        adaptive_retrieval_enabled: Optional[bool] = None,
        regeneration_enabled: Optional[bool] = None,
        abstention_enabled: Optional[bool] = None,
        top_k: Optional[int] = None,
    ) -> PipelineResult:
        t0 = time.perf_counter()
        q_info = self.query_processor.process(query, context=context)
        retry = RetryManager(self.max_iterations, self.max_retrievals)

        use_adaptive_ret = adaptive if adaptive_retrieval_enabled is None else adaptive_retrieval_enabled
        use_regen = adaptive if regeneration_enabled is None else regeneration_enabled
        use_abstain = adaptive if abstention_enabled is None else abstention_enabled
        k_val = max(1, top_k) if top_k else 5

        sem_list, bm25_list, evidence = self.retriever.search_detailed(
            q_info.normalized_query,
            semantic_top_k=k_val,
            bm25_top_k=k_val,
            final_top_k=k_val,
            retrieval_mode=retrieval_mode,
        )
        seen = {c.chunk_id for c in evidence}

        if (
            use_adaptive_ret
            and q_info.requires_multi_doc
            and len(q_info.expanded_queries) > 1
            and retry.can_retrieve_again()
        ):
            extra = self.retriever.search(
                q_info.expanded_queries[1],
                semantic_top_k=k_val,
                bm25_top_k=k_val,
                final_top_k=k_val,
                retrieval_mode=retrieval_mode,
            )
            retry.record_retrieval()
            for item in extra:
                if item.chunk_id not in seen:
                    seen.add(item.chunk_id)
                    evidence.append(item)

        used_provider = self.llm_provider.name
        used_model = model or getattr(self.llm_provider, "default_model", "configured")
        generation_mode = "LLM"

        if not evidence:
            initial_answer = "No relevant evidence chunks were found in the Knowledge Base."
            generation_mode = "EXTRACTIVE_FALLBACK"
            used_provider = "extractive-fallback"
            used_model = "no-evidence"
        else:
            prompt = build_grounded_prompt(q_info.normalized_query, evidence)
            try:
                gen = self.llm_provider.generate(prompt, SYSTEM_INSTRUCTION, model=model)
                initial_answer = gen.text
                used_provider = gen.provider
                used_model = gen.model
                generation_mode = "LLM"
            except ProviderUnavailableError:
                initial_answer = _build_extractive_fallback(q_info.normalized_query, evidence)
                used_provider = "extractive-fallback"
                used_model = "no-llm-key"
                generation_mode = "EXTRACTIVE_FALLBACK"

        current_answer = initial_answer
        history: List[CorrectionStep] = []
        status = "ACCEPTED"

        if verify_in_pipeline:
            initial_report = self.verifier.verify(current_answer, evidence)
            current_report = initial_report
        else:
            # Standard RAG ablation variants skip inline runtime NLI latency;
            # BenchmarkRunner measures post-hoc verification metrics separately without inflating pipeline latency.
            latency_ms = int((time.perf_counter() - t0) * 1000)
            posthoc_report = self.verifier.verify(current_answer, evidence)
            return PipelineResult(
                query=query,
                normalized_query=q_info.normalized_query,
                initial_answer=initial_answer,
                final_answer=current_answer,
                status="ACCEPTED",
                confidence=round(0.65 * posthoc_report.overall_faithfulness + 0.35 * posthoc_report.support_rate, 4),
                latency_ms=latency_ms,
                retrieval_attempts=retry.retrieval_attempts,
                evidence=evidence,
                verification_report=posthoc_report,
                initial_verification_report=posthoc_report,
                correction_history=[],
                query_analysis=q_info,
                semantic_results=sem_list,
                bm25_results=bm25_list,
                provider=used_provider,
                model=used_model,
                generation_mode=generation_mode,
            )

        if use_adaptive_ret or use_regen or use_abstain:
            if self._meets_acceptance_gate(current_report, evidence):
                history.append(
                    CorrectionStep(
                        iteration_number=0,
                        decision="ACCEPT",
                        reason="All key claims verified above threshold without contradictions or conflicts.",
                        rewritten_query=None,
                        additional_chunks_count=0,
                        candidate_answer=current_answer,
                        support_rate_before=current_report.support_rate,
                        support_rate_after=current_report.support_rate,
                        report=current_report,
                    )
                )
            else:
                corrector = AnswerCorrector(self.llm_provider)
                for it in range(1, self.max_iterations + 1):
                    before_rate = current_report.support_rate
                    unsupported = [c.claim_text for c in current_report.claims if c.label != "SUPPORTED"]
                    rewritten = None
                    added = 0

                    if (
                        use_adaptive_ret
                        and retry.can_retrieve_again()
                        and (
                            current_report.unsupported_count > 0
                            or current_report.contradicted_count > 0
                            or current_report.conflict_count > 0
                            or not evidence
                        )
                    ):
                        rewritten = QueryRewriter.rewrite(q_info.normalized_query, unsupported, q_info.keywords)
                        more = self.retriever.search(
                            rewritten,
                            semantic_top_k=k_val,
                            bm25_top_k=k_val,
                            final_top_k=k_val,
                            retrieval_mode=retrieval_mode,
                        )
                        retry.record_retrieval()
                        for m in more:
                            if m.chunk_id not in seen:
                                seen.add(m.chunk_id)
                                evidence.append(m)
                                added += 1
                        if not use_regen and added > 0:
                            current_report = self.verifier.verify(current_answer, evidence)
                        history.append(
                            CorrectionStep(
                                iteration_number=it,
                                decision="RETRIEVE_AGAIN",
                                reason=f"Expanded query retrieved {added} additional non-duplicate chunk(s).",
                                rewritten_query=rewritten,
                                additional_chunks_count=added,
                                candidate_answer=current_answer,
                                support_rate_before=before_rate,
                                support_rate_after=current_report.support_rate,
                                report=current_report,
                            )
                        )

                    if use_regen and evidence:
                        supported = [c.claim_text for c in current_report.claims if c.label == "SUPPORTED"]
                        rejected = [
                            c.claim_text
                            for c in current_report.claims
                            if c.label in ("UNSUPPORTED", "CONTRADICTED", "UNCERTAIN")
                        ]
                        if generation_mode == "EXTRACTIVE_FALLBACK":
                            current_answer = _build_extractive_fallback(q_info.normalized_query, evidence)
                        else:
                            try:
                                current_answer = corrector.regenerate(
                                    q_info.normalized_query, evidence, supported, rejected, model=model
                                )
                            except ProviderUnavailableError:
                                current_answer = _build_extractive_fallback(q_info.normalized_query, evidence)
                                used_provider = "extractive-fallback"
                                used_model = "no-llm-key"
                                generation_mode = "EXTRACTIVE_FALLBACK"
                        current_report = self.verifier.verify(current_answer, evidence)
                        history.append(
                            CorrectionStep(
                                iteration_number=it,
                                decision="REGENERATE",
                                reason=f"Regenerated grounded answer addressing {len(rejected)} unverified/conflicting claim(s).",
                                rewritten_query=rewritten,
                                additional_chunks_count=added,
                                candidate_answer=current_answer,
                                support_rate_before=before_rate,
                                support_rate_after=current_report.support_rate,
                                report=current_report,
                            )
                        )

                    if self._meets_acceptance_gate(current_report, evidence):
                        status = "CORRECTED"
                        history.append(
                            CorrectionStep(
                                iteration_number=it,
                                decision="ACCEPT",
                                reason="Corrected answer met verification threshold without contradictions.",
                                rewritten_query=None,
                                additional_chunks_count=0,
                                candidate_answer=current_answer,
                                support_rate_before=before_rate,
                                support_rate_after=current_report.support_rate,
                                report=current_report,
                            )
                        )
                        break

                if use_abstain and status != "CORRECTED" and not self._meets_acceptance_gate(current_report, evidence):
                    status = "ABSTAINED"
                    current_answer = AbstentionHandler.build_abstention_response(
                        q_info.normalized_query, current_report
                    )
                    history.append(
                        CorrectionStep(
                            iteration_number=self.max_iterations,
                            decision="ABSTAIN",
                            reason="Evidence remained insufficient, contradicted, or conflicting after retry limit.",
                            rewritten_query=None,
                            additional_chunks_count=0,
                            candidate_answer=current_answer,
                            support_rate_before=current_report.support_rate,
                            support_rate_after=current_report.support_rate,
                            report=current_report,
                        )
                    )

        latency_ms = int((time.perf_counter() - t0) * 1000)
        return PipelineResult(
            query=query,
            normalized_query=q_info.normalized_query,
            initial_answer=initial_answer,
            final_answer=current_answer,
            status=status,
            confidence=round(0.65 * current_report.overall_faithfulness + 0.35 * current_report.support_rate, 4),
            latency_ms=latency_ms,
            retrieval_attempts=retry.retrieval_attempts,
            evidence=evidence,
            verification_report=current_report,
            initial_verification_report=initial_report,
            correction_history=history,
            query_analysis=q_info,
            semantic_results=sem_list,
            bm25_results=bm25_list,
            provider=used_provider,
            model=used_model,
            generation_mode=generation_mode,
        )

