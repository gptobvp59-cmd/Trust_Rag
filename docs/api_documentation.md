# TrustRAG REST API Reference

Both the Node/Express runtime (`:3000`) and Python FastAPI backend (`:8000`) expose parity REST endpoints:

- `GET /api/health` — Backend readiness, active provider, configured environment flags.
- `GET /api/dashboard` — Live SQLite KPIs, recent answers, and latest Baseline vs. TrustRAG comparison.
- `GET /api/documents`, `POST /api/documents/upload`, `GET /api/documents/{id}`, `POST /api/documents/{id}/reprocess`, `DELETE /api/documents/{id}`, `POST /api/documents/ingest-samples` — Knowledge base ingestion, SHA-256 deduplication, and chunk inspection.
- `POST /api/retrieval/search` — Query analysis, semantic vector hits, BM25 hits, and RRF/weighted hybrid fusion hits.
- `POST /api/verification/verify` — Atomic claim decomposition and NLI classification (`SUPPORTED`, `CONTRADICTED`, `UNSUPPORTED`, `UNCERTAIN`).
- `POST /api/query`, `POST /api/correction/run`, `GET /api/answers`, `GET /api/correction/{run_id}` — End-to-end adaptive correction execution and persisted iteration audit logs.
- `GET /api/conversations`, `POST /api/conversations`, `GET /api/conversations/{id}`, `POST /api/chat` — Multi-turn research sessions.
- `GET /api/evaluation/datasets`, `POST /api/evaluation/run`, `GET /api/evaluation/experiments`, `GET /api/evaluation/experiments/{id}/export?format=csv|json` — Benchmark execution and reproducible CSV/JSON export.
- `GET /api/settings/models`, `PUT /api/settings/models`, `POST /api/settings/test-provider` — Persistent model, retrieval, verification, and retry parameters.
