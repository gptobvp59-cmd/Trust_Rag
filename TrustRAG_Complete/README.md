# TrustRAG: Adaptive Self-Correcting Retrieval-Augmented Generation Framework

## 1. Overview
**TrustRAG** is a CPU-first AI/ML research framework designed to detect, mitigate, and prevent hallucinations in Large Language Models (LLMs). Instead of trusting single-pass Retrieval-Augmented Generation (RAG) outputs, TrustRAG decomposes generated answers into atomic factual claims, scores each claim against multiple retrieved evidence passages via Natural Language Inference (NLI), triggers adaptive query reformulation and evidence-grounded regeneration when support is weak or contradicted, and calibrates abstention when evidence remains insufficient.

## 2. Consolidated Architecture
TrustRAG runs with **one authoritative backend**, **one database**, and **one thin frontend host/proxy**:

1. **Authoritative Backend (`backend/app/main.py` — FastAPI on port `8001`)**:
   - Owns all document extraction (`.pdf`, `.txt`, `.md`, `.docx`, `.pptx`, `.xlsx`), chunking, SHA-256 deduplication, hybrid retrieval (FAISS CPU + BM25 + RRF/Weighted fusion), LLM generation, NLI claim verification, adaptive correction, research evaluation, SQLite persistence, and multimodal/WebSocket routes.
2. **Database & Vector Index (`trustrag.db` + `data/faiss_index/`)**:
   - Single SQLite database (`sqlite:///./trustrag.db`) managed with Alembic schema migrations (`0001_initial_schema` -> `0002_research_validation_and_audit` -> `0003_ablation_and_statistics`), including `human_evaluations`, verification mode tracking, dataset provenance, random seeds, repeated-run raw telemetry, statistical comparison JSON, reproducibility reports, and `POST /api/system/backup`.
   - Disk-persisted FAISS CPU index (`trustrag.faiss`, `chunk_ids.json`, `index_meta.json`) automatically reloaded at startup with dimension/model validation and DB vector fallback.
3. **Frontend & Proxy (`src/` + `server.ts` — Vite + React on port `3000`)**:
   - `server.ts` serves the React SPA (Vite middleware in dev, `dist/` in production) and proxies all `/api/*` HTTP requests and `/ws/*` WebSocket streams to `FASTAPI_URL` (`http://127.0.0.1:8001`).

## 3. Core Capabilities & Research Honesty
- **Explicit Runtime Modes**: Responses and UI badges explicitly distinguish `MODEL` vs `HASH_FALLBACK` (embeddings), `MODEL` (`cross-encoder/nli-deberta-v3-small`) vs `HEURISTIC_FALLBACK` (NLI), and `LLM` vs `EXTRACTIVE_FALLBACK` (generation).
- **Conflict Detection & Traceability**: Multi-chunk verification detects conflicting supporting and contradicting evidence (`has_conflict=True`) and preserves strongest excerpts from both sides alongside `initial_verification_report` vs final `verification_report`.
- **Separated Benchmark Evaluation, 6-Variant Ablation & Statistical Rigor**: Internal synthetic sanity fixtures (`synthetic_trustrag_sanity`) are explicitly labeled non-official. Ground-truth IR metrics (`Precision@K`, `Recall@K`, `MRR`, `nDCG`) are computed only from explicit `relevant_doc_ids`/`relevant_passage_ids` (`is_ground_truth_based=True`). Supports reproducible 6-configuration ablation (`semantic_rag`, `bm25_rag`, `hybrid_rag`, `hybrid_nli_rag`, `hybrid_nli_adaptive_rag`, `full_trustrag`), paired statistical significance testing (paired $t$-test, Wilcoxon signed-rank, McNemar, Cohen's $d_z$, rank-biserial $r$) with underpowered/zero-variance guardrails, and a 19-section research paper preparation package.

## 4. Windows 11 (PowerShell) Install, Configure, Run & Test

### 1) Install Dependencies & Configure Environment
```powershell
# Python research backend (FastAPI + FAISS CPU + Sentence Transformers)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt

# Frontend dependencies
npm install

# Environment variables (set GEMINI_API_KEY / GROQ_API_KEY as needed)
copy .env.example .env
copy backend\.env.example backend\.env
```

### 2) Apply Database Migrations & Optional Local CPU Model Cache
```powershell
.\.venv\Scripts\Activate.ps1
alembic -c backend\alembic.ini upgrade head
# Optional: pre-download all-MiniLM-L6-v2 and nli-deberta-v3-small for offline CPU use
python scripts\download_models.py --embeddings --verifier
```

### 3) Run Both Services (Two PowerShell Terminals)
**Terminal 1 — Authoritative FastAPI Backend (port `8001`)**:
```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --host 127.0.0.1 --port 8001 --reload
```

**Terminal 2 — React + Vite Proxy Server (port `3000`)**:
```powershell
$env:FASTAPI_URL = "http://127.0.0.1:8001"
npm run dev
```
Open `http://localhost:3000` (Swagger API docs at `http://127.0.0.1:8001/docs`).

### 4) Run Reproducible Ablation Study & Research Paper Export
```powershell
.\.venv\Scripts\Activate.ps1
# Run 6-variant ablation from configs\ablation_study.json (outputs CSV, SVG, JSON, Markdown)
python scripts\run_ablation.py --config configs\ablation_study.json --save-db

# Generate grounded 19-section research paper preparation package from stored DB telemetry
python scripts\generate_paper_package.py --output-dir artifacts\paper_package
```

### 5) Run Tests & Build Checks
```powershell
.\.venv\Scripts\Activate.ps1
python -m compileall -q backend scripts datasets
python -m unittest discover -s backend\tests -v
npm run lint
npm run build
```
\n\n## Windows 11 setup\n\nSee [INSTALLATION_GUIDE.md](INSTALLATION_GUIDE.md) for the tested CPU-first setup, local database initialization, frontend/backend startup, and test commands.\n

## Validation status

See [BUILD_VALIDATION.md](BUILD_VALIDATION.md) for the exact checks performed and the items that still require verification on your Windows machine.
