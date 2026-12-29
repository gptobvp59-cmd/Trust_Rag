# TrustRAG Research Methodology

## Core Hypothesis
Standard RAG systems fail silently when retrieved passages are incomplete or partially off-topic, allowing LLMs to interpolate parametric memory and hallucinate. Post-hoc claim verification paired with bounded adaptive correction measurably improves Answer Faithfulness and Claim Support Rate while reducing Unsupported Claims and Contradictions.

## Adaptive Control Policy
Given retrieved evidence $E$ and initial answer $A_0$:
1. Extract atomic factual claims $C = \{c_1, \dots, c_m\}$.
2. Score each $(E, c_i)$ pair via NLI cross-encoder to assign `{SUPPORTED, CONTRADICTED, UNSUPPORTED, UNCERTAIN}`.
3. Compute `support_rate = supported / total_claims`.
4. **Decision A (ACCEPT)**: If `support_rate >= min_claim_support_ratio` and `contradicted == 0`, return $A_t$.
5. **Decision B (RETRIEVE_AGAIN)**: If gaps exist and retrieval budget remains, rewrite the query targeting unsupported claims and expand $E$.
6. **Decision C (REGENERATE)**: Re-prompt the LLM with verified claims retained and rejected claims disallowed.
7. **Decision D (ABSTAIN)**: If retries (default 2 iterations, 3 retrievals) exhaust below threshold, return calibrated abstention.
