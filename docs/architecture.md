# TrustRAG System Architecture

TrustRAG is organized into seven decoupled pipeline modules:

1. **Query Processor** (`QueryValidator`, `QueryNormalizer`, `KeywordExtractor`, `QueryExpander`, `QueryRouter`): sanitizes queries, extracts keywords, classifies single-doc vs. multi-doc intent, and builds query expansions.
2. **Document Processor**: extracts text from `.pdf`, `.docx`, `.txt`, `.md`, `.xlsx`, and `.pptx` while preserving filename and page numbers, deduplicates via SHA-256 hash, and splits text into 500-token chunks with 100-token overlap.
3. **Hybrid Retrieval Engine**: fuses dense semantic similarity (`sentence-transformers/all-MiniLM-L6-v2` / `gemini-embedding-2` + FAISS CPU `IndexFlatIP`) with sparse Okapi BM25 scores via Reciprocal Rank Fusion (RRF) or weighted fusion.
4. **LLM Generation Engine**: provider-agnostic interface (`GeminiProvider`, `GroqProvider`, `OllamaProvider`, `HuggingFaceProvider`) wrapping retrieved chunks inside `<untrusted_document_evidence>` tags for prompt-injection defense.
5. **Evidence Verification Engine**: decomposes answers into atomic claims and scores `(evidence, claim)` pairs using NLI (`cross-encoder/nli-deberta-v3-small` / Gemini NLI + lexical/antonym fallback) to classify `SUPPORTED`, `CONTRADICTED`, `UNSUPPORTED`, and `UNCERTAIN`.
6. **Adaptive Correction Engine**: executes bounded decisions (`ACCEPT`, `RETRIEVE_AGAIN`, `REGENERATE`, `ABSTAIN` within 2 correction iterations and 3 retrieval attempts) and persists every iteration to SQLite.
7. **Evaluation Engine**: benchmarks Baseline RAG vs. TrustRAG across 12 retrieval, faithfulness, relevance, correction, abstention, and latency metrics with CSV/JSON export.
