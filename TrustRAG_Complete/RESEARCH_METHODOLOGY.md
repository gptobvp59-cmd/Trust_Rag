# TrustRAG Research Methodology

## 1. Evidence Verification Formulation
For a generated answer $A$ and retrieved passage set $E = \{e_1, \dots, e_k\}$, TrustRAG decomposes $A$ into atomic factual claims $C = \{c_1, \dots, c_m\}$. Each pair $(e_j, c_i)$ is scored by the NLI verifier (`cross-encoder/nli-deberta-v3-small` by default), mapping output logits dynamically via `model.config.id2label` into $(p_{\text{ent}}, p_{\text{con}}, p_{\text{neu}})$.

- **Mode Transparency**: Every report records `verification_mode` as `MODEL` (actual neural NLI cross-encoder) or `HEURISTIC_FALLBACK` (explicit lexical/antonym/numeric fallback when neural weights are unavailable).
- **Conflict Detection**: When at least one passage yields $p_{\text{con}} \ge \tau_{\text{con}}$ and another yields $p_{\text{ent}} \ge \tau_{\text{sup}}$ (`contradiction_score >= 0.55` and `entailment_score >= 0.65` by default), the claim is flagged `has_conflict = True`, marked `CONTRADICTED` or `UNCERTAIN` with an explicit `classification_reason`, and both strongest `supporting_evidence` and `contradicting_evidence` are retained.
- **Label Rules**:
  - `CONTRADICTED`: $\max_j p_{\text{con}} \ge \tau_{\text{con}}$ (unless outranked by clear entailment with conflict annotation).
  - `SUPPORTED`: $\max_j p_{\text{ent}} \ge \tau_{\text{sup}}$ and no strong contradiction conflict.
  - `UNCERTAIN`: borderline partial entailment or conflicting evidence.
  - `UNSUPPORTED`: neither entailment nor contradiction meets thresholds (including empty evidence).

## 2. Adaptive Correction State Machine
1. **Initial Verification**: Records `initial_verification_report` immediately after draft synthesis (`generation_mode`: `LLM` or `EXTRACTIVE_FALLBACK`).
2. **Decision A (`ACCEPT`)**: Support ratio $\ge \tau_{\text{ratio}}$ (default `0.70`), zero contradicted claims, and no unresolved conflicts.
3. **Decision B (`RETRIEVE_AGAIN`)**: Rewrites the query from unsupported/contradicted claim terms and expands retrieval (bounded by `max_retrieval_attempts`).
4. **Decision C (`REGENERATE`)**: Re-prompts the generator with verified facts retained and contradicted/unsupported statements excluded, then re-verifies.
5. **Decision D (`ABSTAIN`)**: When bounded retries (`max_correction_iterations`) exhaust without sufficient grounded support, emits a calibrated abstention notice.

## 3. Evaluation Integrity & Metric Separation
- **Synthetic Sanity vs. Official Benchmarks**: Bundled samples under `datasets/evaluation/` (`synthetic_trustrag_sanity`, `hotpotqa_sample`, `fever_sample`, `ragtruth_sample`) carry `dataset_source: "synthetic_sanity"` and `is_official: false`. Official HotpotQA, FEVER, and RAGTruth files must be validated (`POST /api/evaluation/datasets/validate`) and imported (`POST /api/evaluation/datasets/import`) with version, license, split, and record IDs.
- **Strict Ground-Truth IR Metrics**:
  - `Precision@K`, `Recall@K` (with exact multi-item `total_relevant = |R|`, never hardcoded to `1`), `MRR`, and `nDCG@K` (normalized by multi-relevant IDCG) are computed **only** when ground-truth `relevant_doc_ids` or `relevant_passage_ids` exist (`is_ground_truth_based = True`).
  - When ground-truth relevance IDs are absent, retrieval IR metrics are left at `0.0` (`is_ground_truth_based = False`) rather than fabricated via token overlap.
- **Heuristic & Faithfulness Metrics**: Reference-free claim support rate, contradiction rate, unsupported claim rate, faithfulness, abstention rate, and correction success rate, plus token-overlap heuristics (`heuristic_metrics_json`), are tracked independently from GT IR scores.
- **Statistical Rigor & Validity Guardrails**: Paired runs use identical samples, corpus index, random seed, and thresholds (`random_seed`, `numRuns` 1–5), reporting sample mean, sample standard deviation ($n-1$), 95% Student-$t$ confidence intervals, paired Student-$t$ tests with Cohen's $d_z$, paired Wilcoxon signed-rank tests with rank-biserial correlation $r$, and McNemar's test on paired binary outcomes. Statistical significance is explicitly gated (`statistically_significant = False`) when sample size $n < 5$ or paired differences have zero variance.
- **Human Evaluation**: Human annotations (`faithfulness_score`, `relevance_score`, `hallucination_present`) are stored in `human_evaluations` and never merged into automated metric rows.

## 4. Controlled 6-Variant Ablation Design
`configs/ablation_study.json` and `scripts/run_ablation.py` evaluate six controlled configurations on identical datasets and indexed corpora:
1. `semantic_rag`: Dense FAISS semantic retrieval only; single-pass generation; no inline NLI or correction.
2. `bm25_rag`: Okapi BM25 lexical retrieval only; single-pass generation; no inline NLI or correction.
3. `hybrid_rag`: Semantic + BM25 hybrid retrieval; single-pass generation; no inline NLI or correction.
4. `hybrid_nli_rag`: Hybrid retrieval + inline NLI claim decomposition and verification report (no re-retrieval/regeneration).
5. `hybrid_nli_adaptive_rag`: Hybrid retrieval + NLI verification + query-rewritten adaptive re-retrieval.
6. `full_trustrag`: Full TrustRAG with hybrid retrieval, NLI verification, adaptive re-retrieval, grounded regeneration, and calibrated abstention.
