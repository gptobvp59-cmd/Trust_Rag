# TrustRAG — Windows 11 Installation Guide

## Supported local profile
- Windows 11, Python 3.12 (64-bit), Node.js 20+ (Node 22 LTS recommended)
- CPU-first defaults; 8 GB RAM profile
- SQLite database is created locally on first backend startup.
- No database or FAISS runtime index is shipped in this source archive.

## 1. Install prerequisites
1. Install Python 3.12 (64-bit) and select **Add python.exe to PATH**.
2. Install Node.js 22 LTS.
3. Install Git (optional).
4. Open the extracted `TrustRAG_Complete` folder in VS Code.

## 2. Create and activate Python environment
Open PowerShell in the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

If PowerShell blocks activation, run this once in the current terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Configure environment
Copy the example environment file:
```powershell
Copy-Item .env.example .env
```
Keep `GEMINI_API_KEY` empty to use the local Ollama provider. If you have a Gemini API key, add it only to `.env` (never commit or share it). Keep `DEVICE=cpu` on this hardware profile.

## 4. Optional local language model
Install Ollama from https://ollama.com/download/windows, then:
```powershell
ollama pull qwen2.5:0.5b
```
Ollama must be running before choosing it in TrustRAG Settings. If no LLM provider is available, ingestion/retrieval and evaluation tests can still run, but answer generation may use a fallback or return provider-unavailable.

## 5. Install frontend dependencies
```powershell
npm install
```

## 6. Start TrustRAG
Terminal 1 — backend API:
```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001 --reload
```

Terminal 2 — frontend and Node proxy:
```powershell
npm run dev
```
Open the URL printed by Vite/Express (normally http://localhost:3000). If your `server.ts` reports another port, use that URL.

## 7. First run
1. Open **Settings** and select your provider/model.
2. Save settings, then check the API health status.
3. Open **Knowledge Base** and upload a TXT, PDF, DOCX, PPTX, or XLSX file.
4. Ask a question whose answer is present in the uploaded evidence.
5. Inspect retrieved evidence, claim verification, and correction history.
6. Use official benchmark datasets only when their source, version, split, and license have been checked. Internal sample data is synthetic and is not an official benchmark.

## 8. Run backend tests
```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s backend\tests -v
```

## Important research limitations
- When Sentence Transformers cannot load, TrustRAG explicitly uses a deterministic hash-vector fallback; this is not a semantic embedding model.
- When the NLI cross-encoder cannot load, verification explicitly uses a heuristic fallback; do not report it as neural NLI.
- Deep Research and Gemini multimodal features require a valid API key and models/API access enabled for that key.
- Live streaming transcription is intentionally reported as unavailable in this build; audio-file analysis is separate.
- Do not claim M.Tech research results until experiments are run on real, correctly licensed datasets with reproducible baselines, multiple runs, and statistical analysis.
