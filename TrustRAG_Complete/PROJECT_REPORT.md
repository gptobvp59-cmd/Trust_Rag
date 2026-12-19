# TrustRAG M.Tech Project Report

## Abstract
Large Language Models (LLMs) frequently produce fluent yet factually ungrounded assertions ("hallucinations"), limiting their reliability in high-stakes research and academic workflows. **TrustRAG** presents an adaptive, self-correcting Retrieval-Augmented Generation (RAG) framework that integrates hybrid dense-sparse retrieval, atomic factual claim decomposition, Natural Language Inference (NLI) evidence verification, iterative correction, and confidence-based abstention. Designed for CPU-first execution on standard 8 GB RAM hardware as well as cloud APIs, TrustRAG preserves complete provenance and verification histories for every generated answer.

## 1. Introduction
Retrieval-Augmented Generation grounds LLM outputs in external corpora, yet conventional single-pass RAG suffers from retrieval blind spots and unverified generation. TrustRAG addresses these gaps by closing the loop between retrieval, generation, and claim-level verification.

## 2. Problem Statement
Given a natural-language query $q$ and an untrusted document corpus $D$, standard RAG systems compute $A = \text{LLM}(q, R(q, D))$ without checking whether every factual claim $c_i \in A$ is entailed by retrieved evidence $E$. TrustRAG introduces an iterative verification-and-correction controller to minimize unsupported and contradicted claims.

## 3. Literature Review Outline
*(Researcher Note: Populate with verified citations from peer-reviewed literature before final thesis submission.)*
- [ ] Dense Passage Retrieval & Hybrid BM25+Vector Retrieval *[Insert verified references]*
- [ ] Natural Language Inference for Fact Verification (FEVER, DeBERTa-v3) *[Insert verified references]*
- [ ] Self-Correcting & Corrective RAG Frameworks *[Insert verified references]*
- [ ] Hallucination Benchmarks (HotpotQA, RAGTruth) *[Insert verified references]*

## 4. Existing System vs. Proposed System
- **Existing Standard RAG**: Single-pass retrieval, no claim decomposition, no NLI verification, no abstention policy, no correction audit log.
- **Proposed TrustRAG**: Query routing & expansion, hybrid RRF/weighted retrieval, prompt-injection isolated generation, NLI claim-level classification (`SUPPORTED`, `CONTRADICTED`, `UNSUPPORTED`, `UNCERTAIN`), bounded adaptive correction (`RETRIEVE_AGAIN`, `REGENERATE`), and calibrated `ABSTAIN` fallback.

## 5. System Architecture & Methodology
See `SYSTEM_ARCHITECTURE.md` and `RESEARCH_METHODOLOGY.md` for full 7-module and 15-step workflow specifications.

## 6. Implementation & Evaluation Metrics
Implemented across:
- **TypeScript/Express/React/SQLite Full-Stack Platform** (`server.ts`, `server/`, `src/`)
- **Python 3.12 FastAPI/SQLAlchemy/FAISS-CPU Backend** (`backend/app/`)
Metrics tracked: Precision@K, Recall@K, MRR, nDCG, Answer Faithfulness, Claim Support Rate, Unsupported Claim Rate, Contradiction Rate, Answer Relevance, Abstention Rate, Correction Success Rate, and Average Response Time.

## 7. Results Template
*(Experimental benchmark values must be populated strictly from actual runs exported via `/api/evaluation/experiments/:id/export` — see `EXPERIMENTAL_RESULTS_TEMPLATE.md`.)*

## 8. Conclusion & Future Scope
TrustRAG demonstrates a modular, auditable pathway toward verifiable RAG. See `FUTURE_ENHANCEMENTS.md` for planned extensions.

## 9. References
*(Add verified IEEE/APA citations for HotpotQA, FEVER, RAGTruth, FAISS, BM25, and NLI DeBERTa-v3.)*
