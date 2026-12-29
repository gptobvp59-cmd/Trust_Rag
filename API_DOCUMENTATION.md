# TrustRAG REST & WebSocket API Documentation

All application routes are served authoritatively by Python **FastAPI** (`http://127.0.0.1:8001`, interactive Swagger UI at `/docs`). In full-stack development/production mode, the Vite/Express proxy on port `3000` forwards `/api/*` and `/ws/*` to FastAPI.

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/api/health` | `GET` | Service health, DB check, active providers, embedding & NLI modes, FAISS dim |
| `/api/system/backup` | `POST` | Create a timestamped online SQLite backup |
| `/api/dashboard` | `GET` | Aggregated DB stats, dataset provenance summary, recent runs, baseline vs TrustRAG |
| `/api/documents` | `GET` | List and search indexed documents |
| `/api/documents/upload` | `POST` | Multipart upload, magic-byte/ZIP validation, OCR option, chunking, embedding & FAISS persist |
| `/api/documents/ingest-samples` | `POST` | Ingest local starter corpus into DB and FAISS |
| `/api/documents/{document_id}` | `GET` / `DELETE` | Inspect document chunks or delete document and rebuild FAISS index |
| `/api/documents/{document_id}/reprocess` | `POST` | Re-chunk and re-embed document |
| `/api/retrieval/search` | `POST` | Hybrid Semantic + BM25 search with RRF/Weighted fusion and latency telemetry |
| `/api/verification/verify` | `POST` | Atomic claim extraction, NLI scoring, conflict detection, and traceability report |
| `/api/query` | `POST` | Full adaptive TrustRAG pipeline (`initial_verification_report` + correction iterations + final report) |
| `/api/answers` | `GET` | List recent query execution runs |
| `/api/correction/run` | `POST` | Run adaptive correction directly |
| `/api/correction/{run_id}` | `GET` | Retrieve initial vs final report, claims, retrieval hits, and iteration audit trail |
| `/api/conversations` | `GET` / `POST` | List or create chat conversations |
| `/api/conversations/{conversation_id}` | `GET` | Load messages for a conversation |
| `/api/chat` | `POST` | Conversational TrustRAG or direct LLM chat with persistence |
| `/api/evaluation/datasets` | `GET` | List internal synthetic fixtures and imported official datasets with provenance |
| `/api/evaluation/datasets/validate` | `POST` | Validate official HotpotQA, FEVER, or RAGTruth JSON payload & GT coverage |
| `/api/evaluation/datasets/import` | `POST` | Import validated official dataset with version, license, and split metadata |
| `/api/evaluation/run` | `POST` | Execute paired Baseline RAG vs TrustRAG experiment (supports `numRuns`, `randomSeed`, paired tests & CI95) |
| `/api/evaluation/ablation` | `POST` | Execute reproducible 6-variant ablation study (`semantic_rag` through `full_trustrag`) with paired tests & artifacts |
| `/api/evaluation/experiments` | `GET` | List experiments and separated metric rows |
| `/api/evaluation/experiments/{id}` | `GET` | Inspect single experiment metrics, statistical analysis, reproducibility JSON & sample details |
| `/api/evaluation/experiments/{id}/reproducibility` | `GET` | Download structured reproducibility report (`seed`, modes, config, paired statistical tests) |
| `/api/evaluation/experiments/{id}/ablation-svg` | `GET` | Render standalone SVG chart from stored ablation variant metrics |
| `/api/evaluation/human` | `POST` | Submit researcher human-evaluation annotation (stored separately) |
| `/api/evaluation/experiments/{id}/human` | `GET` | Fetch human evaluation annotations & per-variant summary |
| `/api/evaluation/experiments/{id}/export` | `GET` | Export experiment report (`?format=csv` or `?format=json`) with provenance, SD, & CI95 |
| `/api/evaluation/paper-package` | `GET` | Generate 19-section research paper preparation package grounded in stored DB results |
| `/api/evaluation/compare` | `GET` | Latest Baseline vs TrustRAG comparison snapshot |
| `/api/experiments` | `GET` | List serialized experiment configurations |
| `/api/settings/models` | `GET` / `PUT` | Read or update provider, embedding, NLI verifier, and threshold settings |
| `/api/settings/test-provider` | `POST` | Test connectivity to active LLM provider |
| `/api/multimodal/analyze` | `POST` | Analyze uploaded image/audio/document via Gemini multimodal API |
| `/api/research/start` | `POST` | Start asynchronous deep-research interaction |
| `/api/research/{interaction_id}` | `GET` | Poll deep-research thoughts and output |
| `/ws/transcribe` | `WS` | Live audio transcription WebSocket stream |
