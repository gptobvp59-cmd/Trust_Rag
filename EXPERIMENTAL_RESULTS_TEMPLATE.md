# Experimental Results Template

> Record ONLY verified measurements exported directly from `/api/evaluation/experiments/{id}/export`. Do not manually fabricate values.

## Experiment Metadata
- **Experiment ID**: `[Exported UUID]`
- **Dataset**: `[hotpotqa_sample | fever_sample | ragtruth_sample]`
- **Sample Size**: `[N]`
- **Top-K / Chunk Size / Overlap**: `[5 / 500 / 100]`
- **Embedding & Verifier Models**: `[Model IDs]`

## Quantitative Comparison Table

| Metric | Computation Type | Baseline RAG | TrustRAG | Delta |
| :--- | :--- | :--- | :--- | :--- |
| Retrieval Precision@K | Ground-Truth | — | — | — |
| Retrieval Recall@K | Ground-Truth | — | — | — |
| Mean Reciprocal Rank (MRR) | Ground-Truth | — | — | — |
| nDCG | Ground-Truth | — | — | — |
| Answer Faithfulness | Automatic | — | — | — |
| Claim Support Rate | Automatic | — | — | — |
| Unsupported Claim Rate | Automatic | — | — | — |
| Contradiction Rate | Automatic | — | — | — |
| Answer Relevance | Ground-Truth | — | — | — |
| Abstention Rate | Automatic | — | — | — |
| Correction Success Rate | Automatic | — | — | — |
| Average Response Time (ms) | Automatic | — | — | — |

## 6-Variant Ablation Study Table
_Exported directly from `POST /api/evaluation/ablation` or `python scripts/run_ablation.py`._

| Configuration | P@K | R@K | MRR | nDCG | Support | Unsupported | Contradiction | Faithfulness ± CI95 | Abstain | Corr. Success | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Standard RAG (Semantic) | — | — | — | — | — | — | — | — | — | — | — |
| 2. Standard RAG (BM25) | — | — | — | — | — | — | — | — | — | — | — |
| 3. Hybrid RAG (Semantic + BM25) | — | — | — | — | — | — | — | — | — | — | — |
| 4. Hybrid RAG + NLI Verification | — | — | — | — | — | — | — | — | — | — | — |
| 5. Hybrid + NLI + Adaptive Retrieval | — | — | — | — | — | — | — | — | — | — | — |
| 6. Full TrustRAG | — | — | — | — | — | — | — | — | — | — | — |

## Paired Statistical Tests
- **Paired Comparison (`baseline` vs. `full_trustrag`)**: `[n_pairs=..., mean_delta=..., paired t p=..., Wilcoxon p=..., Cohen's d_z=..., rank-biserial r=..., verdict=...]`
