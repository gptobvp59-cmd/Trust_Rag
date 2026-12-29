# TrustRAG Experimental & Reproducibility Notes

## Metric Provenance Separation
TrustRAG separates:
- **Ground-Truth Metrics** (computed strictly against labeled evaluation datasets): Precision@K, Recall@K, MRR, nDCG, and Answer Relevance.
- **Automatic Pipeline Metrics** (computed from verified pipeline runs): Answer Faithfulness, Claim Support Rate, Unsupported Claim Rate, Contradiction Rate, Abstention Rate, Correction Success Rate, and Average Latency (ms).

## Reproducibility Controls
- Every experiment logs exact `dataset_name`, `sample_size`, `top_k`, `chunk_size`, `verification_threshold`, `max_iterations`, `config_json`, and sample-level `details_json` to SQLite.
- Users must never cite unexecuted metrics; all charts and tables read exclusively from persisted experiment rows.
