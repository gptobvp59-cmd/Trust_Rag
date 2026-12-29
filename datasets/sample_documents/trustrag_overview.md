# TrustRAG Sample Document

TrustRAG reduces hallucinations in Large Language Models by combining hybrid retrieval (FAISS CPU dense vectors + BM25 lexical search), atomic factual claim decomposition, Natural Language Inference (NLI) claim verification using cross-encoder/nli-deberta-v3-small, and an Adaptive Correction Engine that performs query reformulation, additional retrieval, evidence-grounded regeneration, and calibrated abstention when evidence remains insufficient.
