# TrustRAG System Architecture

## 1. Consolidated Two-Tier Runtime Architecture
TrustRAG eliminates duplicate business logic by consolidating every AI/ML, storage, and evaluation concern inside the Python FastAPI backend:

- **Tier 1 — Frontend & Proxy (`server.ts` + `src/`, port `3000`)**:
  - React 19 + TypeScript + Vite + Tailwind CSS SPA.
  - `server.ts` serves Vite middleware (dev) or `dist/` (production) and forwards `/api/*` HTTP requests and `/ws/*` WebSocket upgrades directly to `FASTAPI_URL` (`http://127.0.0.1:8000`).
  - Returns an explicit `503` diagnostic JSON payload if the FastAPI backend is not running.
- **Tier 2 — Authoritative Backend (`backend/app/main.py`, port `8000`)**:
  - **Configuration & Logging** (`backend/app/config.py`, `backend/app/utils/logging.py`): Environment-driven settings, safe key redaction, strict SQLite URL defaults.
  - **Persistence & Migrations** (`backend/app/database/`, `backend/alembic/`): Single SQLite database (`trustrag.db`) with Alembic revisions `0001_initial_schema` and `0002_research_validation_and_audit` (adding `human_evaluations` and audit/provenance columns).
  - **Document Ingestion** (`backend/app/core/document_processor.py`): Validates size (25 MB limit) and magic bytes/ZIP structure, sanitizes Windows/POSIX path traversal filenames, extracts text from PDF, DOCX (paragraphs + tables), PPTX (slides), XLSX (sheets), TXT, and Markdown, optionally invokes Tesseract OCR for scanned PDFs, and chunks with configurable overlap.
  - **Hybrid Retrieval & FAISS Persistence** (`backend/app/retrieval/`): Lazily loads `all-MiniLM-L6-v2` (with explicit `HASH_FALLBACK` label when unavailable), persists `trustrag.faiss`, `chunk_ids.json`, and `index_meta.json` to `data/faiss_index/`, validates dimensions on startup/load, and fuses dense + Okapi BM25 scores via RRF or weighted normalization.
  - **Generation** (`backend/app/generation/`): Provider abstraction for Gemini, Groq, Ollama, and Hugging Face with `<untrusted_document_evidence>` prompt-injection delimiters and explicit `EXTRACTIVE_FALLBACK` reporting when providers are unavailable.
  - **NLI Evidence Verification** (`backend/app/verification/`): Extracts atomic claims, lazily loads `cross-encoder/nli-deberta-v3-small` on CPU, reads `model.config.id2label` for dynamic logit-to-label alignment, labels fallback explicitly (`MODEL` vs `HEURISTIC_FALLBACK`), aggregates multi-chunk evidence, and detects conflicting evidence (`has_conflict`, preserving strongest supporting and contradicting excerpts).
  - **Adaptive Correction Controller** (`backend/app/correction/adaptive_controller.py`): Executes `ACCEPT`, `RETRIEVE_AGAIN`, `REGENERATE`, or `ABSTAIN`, persisting `initial_report_json`, iteration deltas, and final `verification_reports`.
  - **Research Evaluation & Human Annotation Engine** (`backend/app/evaluation/`, `datasets/adapters.py`): Validates/imports official datasets with provenance, separates synthetic sanity fixtures from official benchmarks, computes true GT IR metrics + 95% confidence intervals over repeated runs, and logs human evaluations separately.
