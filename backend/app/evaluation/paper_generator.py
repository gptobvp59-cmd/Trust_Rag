"""Generates a grounded Research Paper Preparation Package from TrustRAG's actual codebase and stored experiments.

Strictly enforces research honesty:
- Uses ONLY stored experimental metrics, statistical test results, dataset provenance, and implemented algorithms.
- Never fabricates citations, dataset splits, or improvements.
- Clearly flags all sections requiring human review or additional experimental runs.
"""
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from backend.app.evaluation.ablation_runner import format_ablation_markdown_table


VERIFIED_FOUNDATIONAL_REFERENCES = [
    {
        "key": "lewis2020rag",
        "citation": "Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS.",
        "needs_human_verification": True,
    },
    {
        "key": "robertson2009bm25",
        "citation": "Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval.",
        "needs_human_verification": True,
    },
    {
        "key": "cormack2009rrf",
        "citation": "Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR.",
        "needs_human_verification": True,
    },
    {
        "key": "reimers2019sbert",
        "citation": "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP.",
        "needs_human_verification": True,
    },
    {
        "key": "he2021debertav3",
        "citation": "He, P., Gao, J., & Chen, W. (2021). DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing. arXiv / ICLR.",
        "needs_human_verification": True,
    },
    {
        "key": "yang2018hotpotqa",
        "citation": "Yang, Z., Qi, P., Zhang, S., et al. (2018). HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering. EMNLP.",
        "needs_human_verification": True,
    },
    {
        "key": "thorne2018fever",
        "citation": "Thorne, J., Vlachos, A., Christodoulopoulos, C., & Mittal, A. (2018). FEVER: A Large-scale Dataset for Fact Extraction and VERification. NAACL.",
        "needs_human_verification": True,
    },
]


def _human_review_tag(reason: str) -> str:
    return f"> **[HUMAN REVIEW REQUIRED]** {reason}"


def _build_baseline_table(metrics: List[Dict[str, Any]]) -> str:
    if not metrics:
        return "_No completed Baseline vs. TrustRAG experiment rows exist in the database._"
    header = "| Variant | P@K | R@K | MRR | nDCG | Support Rate | Unsupported | Contradiction | Faithfulness (CI95) | Abstain | Latency (ms) |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [header, sep]
    for m in metrics:
        gt = bool(m.get("is_ground_truth_based"))
        pk = f"{m['precision_at_k']:.3f}" if gt else "N/A"
        rk = f"{m['recall_at_k']:.3f}" if gt else "N/A"
        mrr = f"{m['mrr']:.3f}" if gt else "N/A"
        ndcg = f"{m['ndcg']:.3f}" if gt else "N/A"
        ci_f = float(m.get("ci_95_faithfulness", 0.0))
        faith = f"{m['answer_faithfulness']:.3f}" + (f" ±{ci_f:.3f}" if ci_f > 0 else "")
        rows.append(
            f"| {m['system_variant']} | {pk} | {rk} | {mrr} | {ndcg} | "
            f"{m['claim_support_rate']:.3f} | {m['unsupported_claim_rate']:.3f} | {m['contradiction_rate']:.3f} | "
            f"{faith} | {m['abstention_rate']:.3f} | {m['avg_response_time_ms']:.1f} |"
        )
    return "\n".join(rows)


def generate_research_paper_package(
    model_config: Dict[str, Any],
    datasets: List[Dict[str, Any]],
    baseline_experiment: Optional[Dict[str, Any]],
    baseline_metrics: List[Dict[str, Any]],
    ablation_experiment: Optional[Dict[str, Any]],
    ablation_metrics: List[Dict[str, Any]],
    runtime_modes: Dict[str, Any],
    human_eval_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble a complete 19-section research paper preparation package."""
    stat_block: Dict[str, Any] = {}
    if ablation_experiment:
        try:
            stat_block = json.loads(ablation_experiment.get("statistical_analysis_json") or "{}")
        except Exception:
            stat_block = {}
    elif baseline_experiment:
        try:
            stat_block = json.loads(baseline_experiment.get("statistical_analysis_json") or "{}")
        except Exception:
            stat_block = {}

    comparisons: List[Dict[str, Any]] = stat_block.get("comparisons", []) if isinstance(stat_block, dict) else []
    emb_mode = runtime_modes.get("embedding_mode", "UNKNOWN")
    nli_mode = runtime_modes.get("verification_mode", "UNKNOWN")
    device = runtime_modes.get("device", "cpu")

    has_official_baseline = bool(
        baseline_experiment and baseline_experiment.get("dataset_source") not in ("synthetic_sanity", None, "")
    )
    has_official_ablation = bool(
        ablation_experiment and ablation_experiment.get("dataset_source") not in ("synthetic_sanity", None, "")
    )

    human_review_checklist = [
        {"section": "Abstract", "status": "REVIEW_REQUIRED", "reason": "Verify final empirical summary once official benchmark splits complete."},
        {"section": "Introduction & Literature Review Outline", "status": "REVIEW_REQUIRED", "reason": "Expand related-work synthesis and verify bibliographic venues/years."},
        {"section": "Baseline Comparisons", "status": "APPROVED_FOR_DRAFT" if has_official_baseline else "REVIEW_REQUIRED", "reason": "Current DB baseline uses synthetic sanity fixture or no run yet." if not has_official_baseline else "Grounded in official imported dataset."},
        {"section": "Ablation Studies", "status": "APPROVED_FOR_DRAFT" if has_official_ablation else "REVIEW_REQUIRED", "reason": "Current DB ablation uses synthetic sanity fixture or no run yet." if not has_official_ablation else "Grounded in official imported dataset."},
        {"section": "Statistical Analysis", "status": "REVIEW_REQUIRED", "reason": "Verify sample size adequacy (n >= 5 for Wilcoxon/paired t-test) and effect sizes before claiming significance."},
        {"section": "Results and Discussion", "status": "REVIEW_REQUIRED", "reason": f"Verify neural model modes (current runtime: embeddings={emb_mode}, verifier={nli_mode}) and interpret domain errors."},
        {"section": "References", "status": "REVIEW_REQUIRED", "reason": "Confirm exact publication metadata (authors, page numbers, DOIs) for every cited work."},
    ]

    # Build grounded summary snippets without inventing numbers
    base_summary = (
        f"Baseline experiment '{baseline_experiment.get('name', baseline_experiment.get('id', 'Baseline'))}' "
        f"ran on dataset '{baseline_experiment.get('dataset_name', 'unknown')}' "
        f"(source={baseline_experiment.get('dataset_source', 'synthetic_sanity')}, "
        f"n={baseline_experiment.get('sample_size', 0)}, "
        f"runs={baseline_experiment.get('repeated_runs', 1)})."
        if baseline_experiment
        else "No Baseline vs. TrustRAG experiment is currently stored in the database."
    )
    abl_summary = (
        f"Ablation experiment '{ablation_experiment.get('name', ablation_experiment.get('id', 'Ablation'))}' "
        f"evaluated {len(ablation_metrics)} system variants on "
        f"'{ablation_experiment.get('dataset_name', 'unknown')}' "
        f"(source={ablation_experiment.get('dataset_source', 'synthetic_sanity')}, "
        f"n={ablation_experiment.get('sample_size', 0)}, "
        f"runs={ablation_experiment.get('repeated_runs', 1)}, seed={ablation_experiment.get('random_seed', 42)})."
        if ablation_experiment
        else "No 6-configuration ablation study is currently stored in the database."
    )

    stat_lines = []
    for c in comparisons:
        t_p = c.get("paired_t_test", {}).get("p_value", 1.0)
        w_p = c.get("wilcoxon_signed_rank", {}).get("p_value", 1.0)
        stat_lines.append(
            f"- **{c.get('baseline_variant')} -> {c.get('comparison_variant')} ({c.get('metric')})**: "
            f"n={c.get('n_pairs')}, mean_delta={c.get('mean_delta')} ± {c.get('ci95_delta')} (95% CI), "
            f"paired t p={t_p}, Wilcoxon p={w_p}, Cohen's d_z={c.get('cohens_dz')}, "
            f"r={c.get('rank_biserial_r')}, verdict=`{c.get('verdict')}`"
        )
    stat_text = "\n".join(stat_lines) if stat_lines else "_No paired statistical comparisons have been recorded yet._"

    ds_lines = [
        f"- **{d.get('id', d.get('name', 'dataset'))}**: {d.get('name', 'unknown')} | "
        f"source=`{d.get('datasetSource', d.get('datasetType', 'synthetic_sanity'))}` | "
        f"version=`{d.get('datasetVersion', d.get('version', '1.0'))}` | "
        f"split=`{d.get('datasetSplit', d.get('split', 'sanity'))}` | "
        f"official=`{bool(d.get('isOfficial', False))}` | samples={d.get('sampleCount', 0)} | license={d.get('licenseNote', d.get('license', ''))}"
        for d in datasets
    ]

    heval_text = (
        f"Recorded human annotations: {human_eval_summary.get('totalAnnotations', 0)}. Variant breakdown: `{json.dumps(human_eval_summary.get('byVariant', {}))}`."
        if human_eval_summary and human_eval_summary.get("totalAnnotations", 0) > 0
        else "No researcher human-evaluation annotations have been recorded for the active experiments yet."
    )

    sections = [
        {
            "id": "abstract",
            "title": "1. Abstract",
            "requires_human_review": True,
            "content": (
                f"{_human_review_tag('Update abstract quantitative summary after executing official benchmark splits with full neural weights.')}\n\n"
                "Retrieval-Augmented Generation (RAG) reduces parametric hallucinations in Large Language Models (LLMs), yet single-pass RAG remains vulnerable to retrieval misses, unsupported extrapolation, and contradictory context synthesis. "
                "We present **TrustRAG**, a modular CPU-compatible adaptive self-correcting RAG architecture implemented with FastAPI, FAISS/BM25 hybrid retrieval, atomic claim decomposition, Natural Language Inference (NLI) multi-passage verification (`cross-encoder/nli-deberta-v3-small`), and bounded query-rewriting correction with calibrated abstention. "
                f"In the current repository database state, {base_summary} {abl_summary}"
            ),
        },
        {
            "id": "introduction",
            "title": "2. Introduction",
            "requires_human_review": True,
            "content": (
                f"{_human_review_tag('Add institutional context and target venue framing.')}\n\n"
                "Large Language Models generate fluent responses across open-domain tasks, yet hallucinated assertions limit deployment in research, healthcare, legal, and enterprise analytics workflows. "
                "Standard single-pass RAG retrieves top-k passages and conditions generation directly, assuming retrieval precision is sufficient and the generator stays strictly faithful. "
                "When multi-hop evidence is split across documents or passages contain conflicting facts, standard RAG propagates silent hallucinations without claim-level accountability."
            ),
        },
        {
            "id": "research_problem",
            "title": "3. Research Problem",
            "requires_human_review": False,
            "content": (
                "Standard RAG pipelines exhibit three coupled failure modes:\n"
                "1. **Retrieval Blind Spots**: Pure dense retrieval misses exact rare entities/acronyms, while pure BM25 misses semantic paraphrases.\n"
                "2. **Unverified Multi-Claim Synthesis**: Answers contain mixtures of supported, unsupported, and contradicted atomic claims that single answer-level scores obscure.\n"
                "3. **Absence of Closed-Loop Recovery**: Without iterative query reformulation and abstention thresholds, low-evidence answers are presented with misleading fluency."
            ),
        },
        {
            "id": "research_objectives",
            "title": "4. Research Objectives",
            "requires_human_review": False,
            "content": (
                "1. Implement deterministic hybrid semantic (FAISS CPU) + lexical (Okapi BM25) retrieval with Reciprocal Rank Fusion (RRF) and weighted fusion.\n"
                "2. Perform atomic claim decomposition and multi-chunk NLI verification (`SUPPORTED`, `CONTRADICTED`, `UNSUPPORTED`, `UNCERTAIN`) with explicit conflict detection.\n"
                "3. Enforce a bounded adaptive correction state machine (`ACCEPT`, `RETRIEVE_AGAIN`, `REGENERATE`, `ABSTAIN`).\n"
                "4. Provide reproducible 6-variant ablation evaluation, paired non-parametric/parametric statistical significance tests, and strict separation between synthetic sanity checks and official benchmarks."
            ),
        },
        {
            "id": "literature_review_outline",
            "title": "5. Literature Review Outline",
            "requires_human_review": True,
            "content": (
                f"{_human_review_tag('Expand each subsection with verified domain papers and comparative discussion.')}\n\n"
                "- **5.1 Dense, Sparse, and Hybrid Retrieval**: Contrast BM25 probabilistic matching (Robertson & Zaragoza, 2009), dense bi-encoder retrieval (Reimers & Gurevych, 2019), and Reciprocal Rank Fusion (Cormack et al., 2009).\n"
                "- **5.2 Retrieval-Augmented Generation**: Foundational RAG formulation (Lewis et al., 2020) and multi-hop reasoning benchmarks (HotpotQA; Yang et al., 2018).\n"
                "- **5.3 NLI-Based Fact Verification & Self-Correction**: Claim-level fact verification (FEVER; Thorne et al., 2018) and DeBERTaV3 cross-encoder NLI (He et al., 2021)."
            ),
        },
        {
            "id": "research_gap",
            "title": "6. Research Gap",
            "requires_human_review": True,
            "content": (
                f"{_human_review_tag('Contrast explicitly against recent corrective RAG papers read during literature survey.')}\n\n"
                "Many RAG prototypes either omit claim-level NLI verification, conflate lexical overlap with ground-truth IR relevance, hide heuristic fallback behavior, or lack reproducible component ablation across retrieval, verification, adaptive retrieval, regeneration, and abstention under CPU resource constraints."
            ),
        },
        {
            "id": "proposed_methodology",
            "title": "7. Proposed Methodology",
            "requires_human_review": False,
            "content": (
                "Given query $q$ and corpus chunks $D$:\n"
                "1. **Query Processing**: Normalize $q$, extract keywords, detect multi-document intent, and generate query expansions.\n"
                "2. **Hybrid Retrieval**: Rank $D$ via dense cosine similarity (`all-MiniLM-L6-v2`) and BM25, fused via RRF ($1/(60+r)$) or weighted score normalization.\n"
                "3. **Prompt-Bounded Generation**: Wrap retrieved excerpts in `<untrusted_document_evidence>` tags to mitigate prompt injection (`generation_mode`: `LLM` or `EXTRACTIVE_FALLBACK`).\n"
                "4. **Atomic Claim Verification**: Split candidate answer $A$ into atomic claims $C = \\{c_1, \\dots, c_m\\}$; score every $(e_j, c_i)$ pair with DeBERTaV3 NLI (`model.config.id2label`-aligned probabilities $(p_{\\text{ent}}, p_{\\text{con}}, p_{\\text{neu}})$).\n"
                "5. **Conflict Detection & Adaptive Control**: Flag conflicts whenever both $\\max p_{\\text{ent}} \\ge \\tau_{\\text{sup}}$ and $\\max p_{\\text{con}} \\ge \\tau_{\\text{con}}$ across different passages; accept when support ratio $\\ge \\tau_{\\text{ratio}}$ with zero contradictions/conflicts, otherwise rewrite query (`RETRIEVE_AGAIN`), regenerate constrained on verified claims (`REGENERATE`), or `ABSTAIN`."
            ),
        },
        {
            "id": "system_architecture",
            "title": "8. System Architecture",
            "requires_human_review": False,
            "content": (
                "TrustRAG uses a consolidated two-tier architecture:\n"
                "- **Authoritative Research Backend (`backend/app/main.py`, FastAPI)**: Owns document validation/OCR/chunking, disk-persisted FAISS + BM25 indexing, NLI verification, adaptive correction, SQLite persistence (`trustrag.db`, Alembic rev `0003_ablation_and_statistics`), and evaluation/statistics APIs.\n"
                "- **Frontend Dashboard & Proxy (`src/` + `server.ts`, React + Vite)**: Proxies `/api/*` and `/ws/*` to FastAPI and visualizes live stored experimental, ablation, error-analysis, and statistical telemetry."
            ),
        },
        {
            "id": "algorithm_pseudocode",
            "title": "9. Algorithm and Pseudocode",
            "requires_human_review": False,
            "content": (
                "```text\n"
                "Algorithm 1: TrustRAG Adaptive Verification & Correction\n"
                "Input: Query q, Corpus index I, Max iterations T_max, Max retrievals R_max,\n"
                "       Thresholds (tau_sup, tau_con, tau_ratio)\n"
                "1: q_info <- ProcessQuery(q)\n"
                "2: E <- HybridSearch(I, q_info.normalized_query)\n"
                "3: A <- GenerateGroundedAnswer(q_info.normalized_query, E)\n"
                "4: R_0 <- VerifyClaimsNLI(ExtractClaims(A), E, tau_sup, tau_con)\n"
                "5: if MeetsGate(R_0, tau_ratio) then return ACCEPT(A, R_0)\n"
                "6: for t = 1 to T_max do\n"
                "7:     if CanRetrieveAgain(R_max) and NeedsEvidence(R) then\n"
                "8:         q_rw <- RewriteQuery(q_info, UnsupportedClaims(R))\n"
                "9:         E <- MergeUnique(E, HybridSearch(I, q_rw))\n"
                "10:    A <- RegenerateConstrained(q_info, E, Supported(R), Rejected(R))\n"
                "11:    R <- VerifyClaimsNLI(ExtractClaims(A), E, tau_sup, tau_con)\n"
                "12:    if MeetsGate(R, tau_ratio) then return CORRECTED(A, R)\n"
                "13: return ABSTAIN(q_info, R)\n"
                "```"
            ),
        },
        {
            "id": "experimental_setup",
            "title": "10. Experimental Setup",
            "requires_human_review": False,
            "content": (
                "Derived directly from active `ModelConfiguration` and runtime diagnostics:\n"
                f"- **Active LLM Provider / Models**: `{model_config.get('active_provider')}` "
                f"(Gemini `{model_config.get('gemini_model')}`, Groq `{model_config.get('groq_model')}`, Ollama `{model_config.get('ollama_model')}`)\n"
                f"- **Embedding Model**: `{model_config.get('embedding_model')}` (observed runtime mode: `{emb_mode}` on `{device}`)\n"
                f"- **NLI Verifier Model**: `{model_config.get('verifier_model')}` (observed runtime mode: `{nli_mode}` on `{device}`)\n"
                f"- **Retrieval Parameters**: `fusion={model_config.get('fusion_method')}`, `semantic_top_k={model_config.get('semantic_top_k')}`, "
                f"`bm25_top_k={model_config.get('bm25_top_k')}`, `final_top_k={model_config.get('final_top_k')}`, "
                f"`chunk_size={model_config.get('chunk_size')}`, `chunk_overlap={model_config.get('chunk_overlap')}`\n"
                f"- **Verification & Correction Thresholds**: `support_threshold={model_config.get('support_threshold')}`, "
                f"`contradiction_threshold={model_config.get('contradiction_threshold')}`, "
                f"`min_claim_support_ratio={model_config.get('min_claim_support_ratio')}`, "
                f"`max_correction_iterations={model_config.get('max_correction_iterations')}`, "
                f"`max_retrieval_attempts={model_config.get('max_retrieval_attempts')}`"
            ),
        },
        {
            "id": "dataset_descriptions",
            "title": "11. Dataset Descriptions",
            "requires_human_review": not (has_official_baseline or has_official_ablation),
            "content": (
                f"{_human_review_tag('Import official HotpotQA / FEVER / RAGTruth evaluation splits for publication claims.') if not (has_official_baseline or has_official_ablation) else ''}\n\n"
                "TrustRAG strictly isolates internal synthetic sanity fixtures (`synthetic_sanity`) from imported official external benchmarks:\n"
                + ("\n".join(ds_lines) if ds_lines else "_No datasets found._")
            ),
        },
        {
            "id": "baseline_comparisons",
            "title": "12. Baseline Comparisons",
            "requires_human_review": not has_official_baseline,
            "content": (
                f"{_human_review_tag('Run and verify on an official imported benchmark dataset before reporting comparative superiority.') if not has_official_baseline else ''}\n\n"
                f"{base_summary}\n\n"
                f"{_build_baseline_table(baseline_metrics)}\n\n"
                f"**Human Evaluation Records:** {heval_text}"
            ),
        },
        {
            "id": "ablation_studies",
            "title": "13. Ablation Studies",
            "requires_human_review": not has_official_ablation,
            "content": (
                f"{_human_review_tag('Execute configs/ablation_study.json across an official benchmark split to populate publication-grade ablation tables.') if not has_official_ablation else ''}\n\n"
                f"{abl_summary}\n\n"
                + (format_ablation_markdown_table(ablation_metrics) if ablation_metrics else "_No 6-variant ablation rows persisted yet. Run `python scripts/run_ablation.py --save-db` or trigger Ablation Study in the Evaluation Center._")
            ),
        },
        {
            "id": "statistical_analysis",
            "title": "14. Statistical Analysis",
            "requires_human_review": True,
            "content": (
                f"{_human_review_tag('Verify sample counts (n >= 5 minimum, n >= 30 recommended), paired Wilcoxon / t-test assumptions, and Holm-Bonferroni correction if running multiple comparisons.')}\n\n"
                "TrustRAG computes repeated-run sample means, sample standard deviations ($n-1$), Student-$t$ 95% confidence intervals, paired Student-$t$ tests with Cohen's $d_z$, paired Wilcoxon signed-rank tests with rank-biserial correlation $r$, and McNemar's test on paired binary outcomes.\n\n"
                f"{stat_text}"
            ),
        },
        {
            "id": "results_and_discussion",
            "title": "15. Results and Discussion",
            "requires_human_review": True,
            "content": (
                f"{_human_review_tag('Interpret observed deltas, qualitative hallucination cases, and runtime/fallback modes carefully.')}\n\n"
                f"Runtime verification audit shows embedding mode=`{emb_mode}` and NLI mode=`{nli_mode}`. "
                "Any run performed under `HASH_FALLBACK` or `HEURISTIC_FALLBACK` validates software pipeline integrity and control flow, whereas publication claims about semantic recall or neural NLI accuracy require `MODEL` mode execution with `all-MiniLM-L6-v2` and `cross-encoder/nli-deberta-v3-small`."
            ),
        },
        {
            "id": "limitations",
            "title": "16. Limitations",
            "requires_human_review": True,
            "content": (
                f"{_human_review_tag('Verify domain-specific constraints and hardware throughput limits observed during final experiments.')}\n\n"
                "- **CPU Throughput Constraints**: Neural cross-encoder verification scales linearly with $(|\\text{claims}| \\times |\\text{evidence}|)$, increasing latency over single-pass RAG.\n"
                "- **Sentence-Level Claim Splitting**: Complex multi-clause sentences with pronouns or implicit coreference may reduce atomic decomposition granularity.\n"
                "- **Corpus Scope**: Ground-truth retrieval metrics (`Precision@K`, `Recall@K`, `MRR`, `nDCG`) require explicit relevance IDs matching indexed document/chunk IDs."
            ),
        },
        {
            "id": "conclusion",
            "title": "17. Conclusion",
            "requires_human_review": True,
            "content": (
                f"{_human_review_tag('Finalize conclusion statements strictly from completed official benchmark outcomes.')}\n\n"
                "TrustRAG delivers an end-to-end, auditable framework combining hybrid retrieval, claim-level NLI verification, conflict detection, bounded self-correction, calibrated abstention, reproducible 6-variant ablation, and validity-gated statistical testing."
            ),
        },
        {
            "id": "future_work",
            "title": "18. Future Work",
            "requires_human_review": True,
            "content": (
                f"{_human_review_tag('Prioritize future research directions based on observed failure analysis.')}\n\n"
                "- Cross-encoder reranking before NLI verification to reduce verification latency.\n"
                "- LLM/syntax-assisted coreference resolution prior to atomic claim splitting.\n"
                "- Multi-annotator inter-rater reliability (Cohen's kappa / Krippendorff's alpha) inside the human evaluation workflow."
            ),
        },
        {
            "id": "references",
            "title": "19. References",
            "requires_human_review": True,
            "content": (
                f"{_human_review_tag('Verify exact author lists, publication years, pages, and DOIs in BibTeX before submission.')}\n\n"
                + "\n".join(f"[{idx}] {ref['citation']}" for idx, ref in enumerate(VERIFIED_FOUNDATIONAL_REFERENCES, start=1))
            ),
        },
    ]

    md_parts = [
        "# TrustRAG Research Paper Preparation Package",
        f"_Generated UTC: {datetime.now(timezone.utc).isoformat()}_",
        "",
        "## Human Review Checklist",
        "| Section | Status | Review Note |",
        "| :--- | :--- | :--- |",
    ]
    for item in human_review_checklist:
        md_parts.append(f"| {item['section']} | `{item['status']}` | {item['reason']} |")
    md_parts.append("")
    for sec in sections:
        md_parts.append(f"## {sec['title']}")
        md_parts.append(sec["content"])
        md_parts.append("")

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_modes": runtime_modes,
        "human_review_checklist": human_review_checklist,
        "references": VERIFIED_FOUNDATIONAL_REFERENCES,
        "sections": sections,
        "markdown": "\n".join(md_parts),
    }
