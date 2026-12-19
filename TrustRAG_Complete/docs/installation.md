# TrustRAG Installation & Windows 11 8 GB RAM Setup Guide

## Hardware & Software Profile
- Target machine: Windows 11, 8 GB RAM, CPU-only (`DEVICE=cpu`)
- Node.js 22+ (for React frontend + Express/SQLite AI Studio runtime)
- Python 3.11 / 3.12 (for FastAPI research backend, FAISS CPU, Sentence-Transformers, Cross-Encoder)

## Setup Summary
1. Install Node packages: `npm install`
2. Create Python virtual environment: `python -m venv .venv` and activate `.\.venv\Scripts\Activate.ps1`
3. Install Python packages: `pip install -r backend\requirements.txt`
4. Configure `.env` and `backend\.env` from the `.env.example` templates.
5. Optional local LLM via Ollama (`qwen2.5:0.5b`) or free-tier `GEMINI_API_KEY` / `GROQ_API_KEY`.
6. Start Express + Vite (`npm run dev` on port 3000) or FastAPI (`uvicorn backend.app.main:app --port 8000`) + frontend (`VITE_API_BASE_URL=http://localhost:8000`).
