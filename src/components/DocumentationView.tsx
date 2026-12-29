import React from "react";

const PIPELINE_STEPS = [
  "01. Document Upload (PDF, DOCX, TXT, MD, XLSX, PPTX)",
  "02. Page-Aware Text Extraction & Cleaning",
  "03. Configurable Token Chunking (500 / 100 overlap)",
  "04. Vector Embedding Generation (gemini-embedding-2 / MiniLM)",
  "05. Dual Indexing (Vector Cosine + BM25 Okapi)",
  "06. User Query Submission & Validation",
  "07. Query Normalization, Keywords & Expansion",
  "08. Hybrid Retrieval & Reciprocal Rank Fusion",
  "09. Grounded LLM Generation (Prompt-Injection Isolated)",
  "10. Atomic Factual Claim Decomposition",
  "11. NLI Claim Verification (Entailment / Contradiction / Neutral)",
  "12. Adaptive Decision Gate (Accept / Retrieve Again / Regenerate / Abstain)",
  "13. Post-Correction Re-Verification",
  "14. Cited Response Delivery & Confidence Score",
  "15. SQLite Audit Trail & Evaluation Logging",
];

export const DocumentationView: React.FC = () => {
  return (
    <div className="space-y-8 max-w-4xl">
      <div className="border-b border-slate-200 dark:border-slate-800 pb-5">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
          TrustRAG Architecture & Documentation
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Reference specification for the 15-step self-correcting RAG pipeline, hardware optimization, and Windows 11 local Python/FastAPI execution.
        </p>
      </div>

      {/* 15-Step Pipeline Visualization */}
      <section className="space-y-3">
        <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
          01. End-to-End 15-Step Execution Pipeline
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {PIPELINE_STEPS.map((step) => (
            <div
              key={step}
              className="p-3.5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 text-xs font-medium text-slate-800 dark:text-slate-200"
            >
              {step}
            </div>
          ))}
        </div>
      </section>

      {/* Windows 11 8GB RAM PowerShell Setup */}
      <section className="space-y-3">
        <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
          02. Windows 11 (8 GB RAM CPU) Setup &amp; Execution
        </h2>
        <p className="text-xs text-slate-600 dark:text-slate-400">
          TrustRAG uses Python 3.12 FastAPI + SQLite + FAISS CPU + NLI DeBERTa (<code className="font-mono">backend/</code>) as the single authoritative backend, served behind the React + Vite proxy on port 3000.
        </p>
        <pre className="p-4 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-900 text-slate-100 text-xs font-mono overflow-x-auto leading-relaxed">
{`# 1. Create and activate Python 3.12 virtual environment (Windows PowerShell)
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1

# 2. Install CPU-compatible Python & Node dependencies
pip install -r backend/requirements.txt
npm install

# 3. Optional: Pre-download lightweight CPU models (MiniLM + DeBERTa NLI)
python scripts/download_models.py --embeddings --verifier

# 4. Terminal 1 — Start authoritative FastAPI backend (Swagger UI at /docs)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8001 --reload

# 5. Terminal 2 — Start Vite + reverse proxy UI on port 3000
npm run dev

# 6. Run automated test suites
python -m unittest discover -s backend/tests -v
npm run lint`}
        </pre>
      </section>

      {/* API Endpoints Reference */}
      <section className="space-y-3">
        <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
          03. Core REST API Endpoints
        </h2>
        <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
              <tr>
                <th className="py-2.5 px-4">Method &amp; Path</th>
                <th className="py-2.5 px-4">Module</th>
                <th className="py-2.5 px-4">Purpose</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {[
                ["GET /api/health", "System", "Backend, embedding mode, NLI mode & auth status"],
                ["POST /api/system/backup", "System", "Create consistent SQLite database backup"],
                ["POST /api/documents/upload", "Document Processor", "Extract PDF/DOCX/XLSX/PPTX/TXT/MD, chunk & embed"],
                ["POST /api/retrieval/search", "Hybrid Retrieval", "FAISS + BM25 + RRF/Weighted search + latency"],
                ["POST /api/verification/verify", "Evidence Verifier", "Decompose claims, NLI inference & conflict check"],
                ["POST /api/query", "Adaptive Pipeline", "Full verified RAG execution & audit persistence"],
                ["GET /api/correction/:runId", "Adaptive Correction", "Inspect initial vs final report & correction steps"],
                ["POST /api/evaluation/datasets/validate", "Dataset Adapter", "Validate official HotpotQA/FEVER/RAGTruth JSON"],
                ["POST /api/evaluation/run", "Evaluation Engine", "Baseline vs TrustRAG with repeated runs & CI95"],
                ["POST /api/evaluation/human", "Human Eval", "Record human annotations separately from auto metrics"],
                ["GET /api/evaluation/experiments/:id/export", "Evaluation Engine", "Export full provenance & metrics as CSV or JSON"],
              ].map(([ep, mod, desc]) => (
                <tr key={ep}>
                  <td className="py-2.5 px-4 text-blue-600 dark:text-blue-400">{ep}</td>
                  <td className="py-2.5 px-4 text-slate-700 dark:text-slate-300">{mod}</td>
                  <td className="py-2.5 px-4 font-sans text-slate-600 dark:text-slate-400">{desc}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
