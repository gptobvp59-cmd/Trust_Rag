"""Stdlib Python HTTP + SQLite runtime bridge for environments without FastAPI/Uvicorn.

Runs on 127.0.0.1:8001 (avoiding Cloud Run CONTROL_PLANE_PORT=8000) and invokes the
exact same authoritative TrustRAG Python modules (`sqlite3` on `trustrag.db`,
DocumentProcessor, HybridRetriever, VerificationPipeline, AdaptiveCorrectionController,
BenchmarkRunner, AblationStudyRunner, statistics.py, paper_generator.py, datasets/adapters.py).
"""
import argparse
import csv
import hmac
import io
import json
import os
import re
import sqlite3
import shutil
import subprocess
import tempfile
import threading
import hashlib
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.app.core.chunking import PageText, chunk_pages
from backend.app.core.document_processor import DocumentProcessor
from backend.app.core.query_processor import QueryProcessor
from backend.app.correction.adaptive_controller import AdaptiveCorrectionController
from backend.app.database.migrations import apply_sqlite_migrations
from backend.app.evaluation.ablation_runner import AblationStudyRunner, render_ablation_svg_chart
from backend.app.evaluation.benchmark_runner import BenchmarkRunner
from backend.app.evaluation.paper_generator import generate_research_paper_package
from backend.app.evaluation.statistics import build_reproducibility_report, compare_paired_variants
from backend.app.generation.llm_interface import LLMProvider, LLMResponse
from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.embeddings import EmbeddingService
from backend.app.retrieval.hybrid_retriever import HybridRetriever
from backend.app.retrieval.semantic_retriever import SemanticRetriever
from backend.app.retrieval.vector_store import FaissVectorStore
from backend.app.utils.exceptions import ProviderUnavailableError
from backend.app.verification.evidence_matcher import EvidenceMatcher
from backend.app.verification.nli_verifier import CrossEncoderNLIVerifier
from backend.app.verification.verification_report import VerificationPipeline
from datasets.adapters import (
    DatasetAdapter,
    import_official_dataset,
    list_imported_datasets,
    validate_official_dataset,
)

DB_PATH = Path(os.getenv("DATABASE_URL", "sqlite:///./trustrag.db").replace("sqlite:///", "") or "trustrag.db")
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if o.strip()
]

JARVIS_STATE_DIR = Path(os.getenv("JARVIS_STATE_DIR", "tmp/jarvis"))
JARVIS_STATE_DIR.mkdir(parents=True, exist_ok=True)
JARVIS_CONFIG_PATH = JARVIS_STATE_DIR / "permissions.json"
JARVIS_AUDIT_PATH = JARVIS_STATE_DIR / "audit.jsonl"
JARVIS_INTEGRATIONS_PATH = JARVIS_STATE_DIR / "integrations.json"
JARVIS_PENDING: Dict[str, Dict[str, Any]] = {}
JARVIS_PENDING_LOCK = threading.Lock()

JARVIS_DEFAULT_PERMISSIONS = {
    "app_launch": True,
    "settings": True,
    "workspace": True,
    "diagnostics": True,
    "updates": True,
    "camera": True,
    "destructive": False,
    "account": True,
    "firmware": False,
    "kernel": False,
}
JARVIS_APPROVED_FOLDER = str(Path(os.getenv("JARVIS_APPROVED_FOLDER", Path.cwd())).resolve())


def _jarvis_permissions() -> Dict[str, bool]:
    try:
        data = json.loads(JARVIS_CONFIG_PATH.read_text(encoding="utf-8"))
        permissions = {**JARVIS_DEFAULT_PERMISSIONS, **{k: bool(v) for k, v in data.items() if k in JARVIS_DEFAULT_PERMISSIONS}}
        permissions["destructive"] = False
        permissions["firmware"] = False
        permissions["kernel"] = False
        permissions["account"] = True
        return permissions
    except Exception:
        permissions = dict(JARVIS_DEFAULT_PERMISSIONS)
        permissions["destructive"] = False
        permissions["firmware"] = False
        permissions["kernel"] = False
        permissions["account"] = True
        return permissions


def _save_jarvis_permissions(updates: Dict[str, Any]) -> Dict[str, bool]:
    current = _jarvis_permissions()
    for key in JARVIS_DEFAULT_PERMISSIONS:
        if key in updates:
            current[key] = bool(updates[key])
    current["destructive"] = False
    current["firmware"] = False
    current["kernel"] = False
    current["account"] = True
    JARVIS_CONFIG_PATH.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current


def _jarvis_audit(action: str, status: str, details: Dict[str, Any]) -> Dict[str, Any]:
    record = {
        "id": str(uuid.uuid4()),
        "timestamp": _now_iso(),
        "action": action,
        "status": status,
        "details": details,
    }
    with JARVIS_AUDIT_PATH.open("a", encoding="utf-8") as audit:
        audit.write(json.dumps(record) + "\n")
    return record


def _jarvis_audit_rows(limit: int = 100) -> List[Dict[str, Any]]:
    if not JARVIS_AUDIT_PATH.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in JARVIS_AUDIT_PATH.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(rows[-max(1, min(limit, 500)):]))


def _jarvis_pending_count() -> int:
    cutoff = datetime.now(timezone.utc).timestamp() - 600
    expired: List[str] = []
    with JARVIS_PENDING_LOCK:
        for token, request in JARVIS_PENDING.items():
            try:
                created = datetime.fromisoformat(str(request["createdAt"]).replace("Z", "+00:00"))
                if created.timestamp() < cutoff:
                    expired.append(token)
            except Exception:
                expired.append(token)
        for token in expired:
            JARVIS_PENDING.pop(token, None)
    return len(JARVIS_PENDING)


def _jarvis_integrations() -> List[Dict[str, Any]]:
    try:
        data = json.loads(JARVIS_INTEGRATIONS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_jarvis_integrations(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    JARVIS_INTEGRATIONS_PATH.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def _read_only_diagnostics() -> Dict[str, Any]:
    if os.name != "nt":
        return {"ok": False, "message": "Windows hardware diagnostics are unavailable on this operating system."}
    try:
        systeminfo = shutil.which("systeminfo.exe")
        if not systeminfo:
            return {"ok": False, "message": "Windows system information utility is unavailable."}
        proc = subprocess.run(
            [systeminfo],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        output = proc.stdout.strip() or proc.stderr.strip()
        output = re.sub(r"(?m)^Registered Owner:\s*.*$", "Registered Owner: [REDACTED]", output)
        output = re.sub(r"(?m)^Registered Organization:\s*.*$", "Registered Organization: [REDACTED]", output)
        output = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[REDACTED_IP]", output)
        output = re.sub(r"\b[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{0,4}){2,7}\b", "[REDACTED_IP]", output)
        return {"ok": proc.returncode == 0, "message": "Diagnostics collected.", "report": output[:12000]}
    except Exception as exc:
        return {"ok": False, "message": f"Diagnostics collection failed: {exc}", "report": ""}


def _safe_workspace_path(raw_path: str) -> Optional[Path]:
    approved = Path(JARVIS_APPROVED_FOLDER).resolve()
    candidate = (approved / raw_path).resolve() if not Path(raw_path).is_absolute() else Path(raw_path).resolve()
    try:
        candidate.relative_to(approved)
        return candidate
    except ValueError:
        return None


JARVIS_APP_COMMANDS = {
    "open notepad": ("app_launch", ["notepad.exe"], "Notepad"),
    "open calculator": ("app_launch", ["calc.exe"], "Calculator"),
    "open settings": ("settings", ["ms-settings:"], "Windows Settings"),
    "open task manager": ("app_launch", ["taskmgr.exe"], "Task Manager"),
    "open file explorer": ("app_launch", ["explorer.exe"], "File Explorer"),
    "open browser": ("app_launch", ["https://www.google.com"], "Default browser"),
    "open control panel": ("settings", ["control.exe"], "Control Panel"),
    "open powershell": ("app_launch", ["powershell.exe"], "PowerShell"),
    "open command prompt": ("app_launch", ["cmd.exe"], "Command Prompt"),
    "open microsoft edge": ("app_launch", ["msedge.exe"], "Microsoft Edge"),
    "open google chrome": ("app_launch", ["chrome.exe"], "Google Chrome"),
    "open visual studio code": ("app_launch", ["code.cmd"], "Visual Studio Code"),
    "open vscode": ("app_launch", ["code.cmd"], "Visual Studio Code"),
    "open paint": ("app_launch", ["mspaint.exe"], "Paint"),
    "open snipping tool": ("app_launch", ["ms-screenclip:"], "Snipping Tool"),
    "open camera": ("camera", ["microsoft.windows.camera:"], "Windows Camera"),
    "open on screen keyboard": ("app_launch", ["osk.exe"], "On-Screen Keyboard"),
    "open device manager": ("diagnostics", ["devmgmt.msc"], "Device Manager"),
    "open sound settings": ("settings", ["ms-settings:sound"], "Sound Settings"),
    "open network settings": ("settings", ["ms-settings:network-wifi"], "Network Settings"),
    "open bluetooth settings": ("settings", ["ms-settings:bluetooth"], "Bluetooth Settings"),
    "open date and time": ("settings", ["ms-settings:dateandtime"], "Date and Time Settings"),
    "open windows update": ("updates", ["ms-settings:windowsupdate"], "Windows Update"),
    "open optional updates": ("updates", ["ms-settings:windowsupdate-options"], "Optional Windows Updates"),
    "open account settings": ("account", ["ms-settings:accounts"], "Account Settings"),
    "open email accounts": ("account", ["ms-settings:emailandaccounts"], "Email and Account Settings"),
    "open sign-in options": ("account", ["ms-settings:signinoptions"], "Sign-In Options"),
    "open windows security": ("diagnostics", ["windowsdefender:"], "Windows Security"),
    "open backup settings": ("settings", ["ms-settings:backup"], "Backup Settings"),
    "open startup apps": ("settings", ["ms-settings:startupapps"], "Startup Apps"),
    "open installed apps": ("settings", ["ms-settings:appsfeatures"], "Installed Apps"),
    "open default apps": ("settings", ["ms-settings:defaultapps"], "Default Apps"),
    "open recovery": ("settings", ["ms-settings:recovery"], "Recovery Settings"),
    "open system information": ("diagnostics", ["msinfo32.exe"], "System Information"),
    "open directx diagnostic": ("diagnostics", ["dxdiag.exe"], "DirectX Diagnostic"),
}

_EMBEDDING_SERVICE: Optional[EmbeddingService] = None
_NLI_VERIFIER: Optional[CrossEncoderNLIVerifier] = None

DEFAULT_SAMPLE_SPECS = [
    (
        "trustrag_framework_overview.md",
        "\n\n".join(
            [
                "# TrustRAG Framework Overview (Page 1)",
                "TrustRAG is an adaptive, self-correcting Retrieval-Augmented Generation framework designed to reduce hallucinations in Large Language Models.",
                "It combines seven modular components: Query Processor, Document Processor, Hybrid Retrieval Engine, LLM Generation Engine, Evidence Verification Engine, Adaptive Correction Engine, and Evaluation Engine.",
                "Default document chunking splits extracted text into 500-token segments with 100-token overlap while preserving original filename and page numbers.",
                "Hybrid retrieval combines dense semantic embeddings (cosine similarity over chunk vectors) with lexical BM25 Okapi scores via Reciprocal Rank Fusion (1 / (k + rank)) or configurable weighted fusion to reduce single-retriever blind spots.",
                "The Evidence Verification Engine classifies every extracted claim into one of four categories: SUPPORTED, CONTRADICTED, UNSUPPORTED, or UNCERTAIN based on entailment, contradiction, and neutrality scores.",
                "TrustRAG reduces LLM hallucinations through an Adaptive Correction Engine that evaluates claim-level NLI scores, triggers query reformulation for additional hybrid retrieval, regenerates answers using only verified evidence, and abstains when support remains below threshold.",
                "When reliable evidence remains insufficient after the configured retry limit (default 2 correction iterations and 3 retrieval attempts), TrustRAG executes Decision D: ABSTAIN to prevent unsupported generation.",
                "TrustRAG never silently alters an answer; every correction iteration logs the initial answer, verification scores, rewritten query, and regenerated answer.",
            ]
        ),
    ),
    (
        "hardware_security_and_evaluation_spec.md",
        "\n\n".join(
            [
                "# Hardware, Security & Evaluation Specification",
                "TrustRAG defaults to CPU execution using FAISS CPU so researchers on 8 GB RAM Windows 11 systems without NVIDIA CUDA or ROCm can run vector similarity search reliably.",
                "Qwen2.5-0.5B-Instruct is supported as an optional lightweight local model through Ollama for low-memory environments.",
                "Basic document processing, chunking, SQLite persistence, and hybrid retrieval work out-of-the-box without requiring paid external LLM API keys.",
                "Uploaded documents are treated as untrusted data. TrustRAG wraps retrieved evidence inside isolated delimiters so instructions embedded inside documents are never executed as system directives.",
                "TrustRAG's Evaluation Engine computes retrieval metrics including Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and Normalized Discounted Cumulative Gain (nDCG), alongside faithfulness, claim support rate, unsupported claim rate, contradiction rate, answer relevance, abstention rate, correction success rate, and average response time.",
            ]
        ),
    ),
]

SYNTHETIC_DATASET_REGISTRY = {
    "synthetic_trustrag_sanity": {
        "name": "TrustRAG Internal Synthetic Sanity Suite",
        "description": "Internal synthetic sanity questions verifying pipeline behavior against the TrustRAG sample corpus (NOT an official external benchmark).",
        "licenseNote": "MIT (Internal Synthetic Sanity Fixture)",
        "datasetSource": "synthetic_sanity",
        "datasetVersion": "1.0",
        "datasetSplit": "sanity",
        "isOfficial": False,
        "path": "datasets/evaluation/synthetic_trustrag_sanity.json",
        "loader": DatasetAdapter.load_synthetic_sanity,
    },
    "hotpotqa_sample": {
        "name": "Synthetic HotpotQA-Schema Sanity Fixture (Local Profile)",
        "description": "Internal synthetic multi-hop sanity fixture modeled on HotpotQA schema (NOT official HotpotQA benchmark data).",
        "licenseNote": "MIT (Internal Synthetic Fixture — HotpotQA Schema)",
        "datasetSource": "synthetic_sanity",
        "datasetVersion": "1.0",
        "datasetSplit": "sanity",
        "isOfficial": False,
        "path": "datasets/evaluation/hotpotqa_sample.json",
        "loader": DatasetAdapter.load_hotpotqa_sample,
    },
    "fever_sample": {
        "name": "Synthetic FEVER-Schema Sanity Fixture (Local Profile)",
        "description": "Internal synthetic claim-verification fixture modeled on FEVER schema (NOT official FEVER benchmark data).",
        "licenseNote": "MIT (Internal Synthetic Fixture — FEVER Schema)",
        "datasetSource": "synthetic_sanity",
        "datasetVersion": "1.0",
        "datasetSplit": "sanity",
        "isOfficial": False,
        "path": "datasets/evaluation/fever_sample.json",
        "loader": DatasetAdapter.load_fever_sample,
    },
    "ragtruth_sample": {
        "name": "Synthetic RAGTruth-Schema Sanity Fixture (Local Profile)",
        "description": "Internal synthetic hallucination-check fixture modeled on RAGTruth schema (NOT official RAGTruth benchmark data).",
        "licenseNote": "MIT (Internal Synthetic Fixture — RAGTruth Schema)",
        "datasetSource": "synthetic_sanity",
        "datasetVersion": "1.0",
        "datasetSplit": "sanity",
        "isOfficial": False,
        "path": "datasets/evaluation/ragtruth_sample.json",
        "loader": DatasetAdapter.load_ragtruth_sample,
    },
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_embedding_service() -> EmbeddingService:
    global _EMBEDDING_SERVICE
    if _EMBEDDING_SERVICE is None:
        _EMBEDDING_SERVICE = EmbeddingService(
            model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            device=os.getenv("DEVICE", "cpu"),
        )
    return _EMBEDDING_SERVICE


def _get_nli_verifier() -> CrossEncoderNLIVerifier:
    global _NLI_VERIFIER
    if _NLI_VERIFIER is None:
        _NLI_VERIFIER = CrossEncoderNLIVerifier(
            model_name=os.getenv("VERIFIER_MODEL", "cross-encoder/nli-deberta-v3-small")
        )
    return _NLI_VERIFIER


def _db_conn(db_path: Optional[Path] = None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path or DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _get_or_create_model_config(conn: sqlite3.Connection) -> Dict[str, Any]:
    row = conn.execute("SELECT * FROM model_configurations WHERE id = ?", ("default",)).fetchone()
    if row is not None:
        return dict(row)
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    explicit_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    active_provider = explicit_provider or ("groq" if groq_key else ("gemini" if gemini_key else "groq"))
    now = _now_iso()
    cfg = {
        "id": "default",
        "active_provider": active_provider,
        "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        "groq_model": os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
        "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "ollama_model": os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b"),
        "huggingface_model": os.getenv("HUGGINGFACE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        "verifier_model": os.getenv("VERIFIER_MODEL", "cross-encoder/nli-deberta-v3-small"),
        "semantic_top_k": int(os.getenv("SEMANTIC_TOP_K", "5")),
        "bm25_top_k": int(os.getenv("BM25_TOP_K", "5")),
        "final_top_k": int(os.getenv("FINAL_TOP_K", "5")),
        "fusion_method": "rrf",
        "semantic_weight": 0.6,
        "bm25_weight": 0.4,
        "chunk_size": int(os.getenv("CHUNK_SIZE", os.getenv("DEFAULT_CHUNK_SIZE", "500"))),
        "chunk_overlap": int(os.getenv("CHUNK_OVERLAP", os.getenv("DEFAULT_CHUNK_OVERLAP", "100"))),
        "support_threshold": float(os.getenv("SUPPORT_THRESHOLD", "0.65")),
        "contradiction_threshold": float(os.getenv("CONTRADICTION_THRESHOLD", "0.55")),
        "min_claim_support_ratio": float(os.getenv("MIN_CLAIM_SUPPORT_THRESHOLD", "0.70")),
        "max_correction_iterations": int(os.getenv("MAX_CORRECTION_ITERATIONS", "2")),
        "max_retrieval_attempts": int(os.getenv("MAX_RETRIEVAL_ATTEMPTS", "3")),
        "updated_at": now,
    }
    cols = ", ".join(cfg.keys())
    placeholders = ", ".join(["?"] * len(cfg))
    conn.execute(f"INSERT INTO model_configurations ({cols}) VALUES ({placeholders})", tuple(cfg.values()))
    conn.commit()
    return cfg


def _clean_generated_text(text: str) -> str:
   if not text:
       return ""

   value = text.replace("\r\n", "\n").replace("\r", "\n")
   value = value.replace("â€”", "—").replace("â€“", "–").replace("â€™", "’")
   value = value.replace("â€œ", "“").replace("â€", "”").replace("â€˜", "‘")
   value = value.replace("â€¢", "•").replace("Â", "").replace("â", "’")
   if "â" in value or "Ã" in value:
       try:
           value = value.encode("latin-1").decode("utf-8")
       except (UnicodeEncodeError, UnicodeDecodeError):
           pass

   value = re.sub(r"(?m)^#{1,6}\s*", "", value)
   value = re.sub(r"\*\*([^*]+)\*\*", r"\1", value)
   value = re.sub(r"__([^_]+)__", r"\1", value)
   value = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", value)
   value = re.sub(r"(?m)^\s*[-*]\s+", "", value)
   value = re.sub(r"(?m)^---+\s*$", "", value)
   value = re.sub(r"(?m)^___+\s*$", "", value)
   value = value.replace("| :---", "").replace("|:---", "")
   value = re.sub(r"(?m)^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$", "", value)
   value = re.sub(r"\|\s*", "  ", value)
   value = re.sub(r"\$\$?([^$\n]+)\$\$?", r"\1", value)
   value = re.sub(r"\n{3,}", "\n\n", value)
   return value.strip()


class _StdlibHttpLLM(LLMProvider):
    """Stdlib urllib LLM provider supporting Gemini, Groq, HuggingFace, and Ollama."""

    def __init__(self, provider_name: str, cfg: Dict[str, Any]):
        self.name = provider_name
        self.cfg = cfg
        if provider_name == "gemini":
            self.default_model = cfg["gemini_model"]
        elif provider_name == "groq":
            self.default_model = cfg["groq_model"]
        elif provider_name == "huggingface":
            self.default_model = cfg["huggingface_model"]
        else:
            self.default_model = cfg["ollama_model"]

    def _post_json(self, url: str, body: Dict[str, Any], headers: Optional[Dict[str, str]] = None) -> Any:
        raw = json.dumps(body).encode("utf-8")
        req_headers = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(url, data=raw, headers=req_headers, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def generate(self, prompt: str, system_instruction: str = "", model: Optional[str] = None) -> LLMResponse:
        target = model or self.default_model
        if self.name == "gemini":
            key = os.getenv("GEMINI_API_KEY", "").strip()
            if not key:
                raise ProviderUnavailableError("GEMINI_API_KEY is not set.")
            payload: Dict[str, Any] = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            }
            if system_instruction:
                payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(target)}:generateContent"
            try:
                header_path = ""
                if os.name == "nt":
                    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False) as header_file:
                        header_file.write(f'header = "x-goog-api-key: {key}"\n')
                        header_file.write('header = "Content-Type: application/json"\n')
                        header_path = header_file.name
                    proc = subprocess.run(
                        ["curl.exe", "-sS", "--max-time", "30", "-K", header_path, "--data-binary", "@-", url],
                        input=json.dumps(payload),
                        capture_output=True,
                        text=True,
                        timeout=35,
                        check=False,
                    )
                    try:
                        os.unlink(header_path)
                    except OSError:
                        pass
                    if proc.returncode != 0:
                        raise ProviderUnavailableError(f"Gemini curl request failed: {proc.stderr.strip()}")
                    data = json.loads(proc.stdout)
                else:
                    data = self._post_json(url, payload, headers={"x-goog-api-key": key})
                parts = data["candidates"][0]["content"]["parts"]
                text = _clean_generated_text("".join(p.get("text", "") for p in parts))
                return LLMResponse(text=text, provider="gemini", model=target)
            except Exception as exc:
                raise ProviderUnavailableError(f"Gemini request failed: {exc}") from exc

        if self.name == "groq":
            key = os.getenv("GROQ_API_KEY", "").strip()
            if not key:
                raise ProviderUnavailableError("GROQ_API_KEY is not set.")
            messages = []
            if system_instruction:
                messages.append({"role": "system", "content": system_instruction})
            messages.append({"role": "user", "content": prompt})
            try:
                data = self._post_json(
                    "https://api.groq.com/openai/v1/chat/completions",
                    {"model": target, "messages": messages, "temperature": 0.2},
                    headers={"Authorization": f"Bearer {key}"},
                )
                text = _clean_generated_text(data["choices"][0]["message"]["content"])
                return LLMResponse(text=text, provider="groq", model=target)
            except Exception as exc:
                raise ProviderUnavailableError(f"Groq request failed: {exc}") from exc

        if self.name == "huggingface":
            token = os.getenv("HUGGINGFACE_API_TOKEN", "").strip()
            if not token:
                raise ProviderUnavailableError("HUGGINGFACE_API_TOKEN is not set.")
            try:
                data = self._post_json(
                    f"https://api-inference.huggingface.co/models/{target}",
                    {"inputs": f"{system_instruction}\n\n{prompt}", "parameters": {"max_new_tokens": 512}},
                    headers={"Authorization": f"Bearer {token}"},
                )
                text = _clean_generated_text(data[0].get("generated_text", "") if isinstance(data, list) and data else "")
                return LLMResponse(text=text, provider="huggingface", model=target)
            except Exception as exc:
                raise ProviderUnavailableError(f"HuggingFace request failed: {exc}") from exc

        base_url = self.cfg.get("ollama_base_url", "http://localhost:11434").rstrip("/")
        try:
            data = self._post_json(
                f"{base_url}/api/generate",
                {"model": target, "system": system_instruction, "prompt": prompt, "stream": False},
            )
            return LLMResponse(text=_clean_generated_text(data.get("response") or ""), provider="ollama", model=target)
        except Exception as exc:
            raise ProviderUnavailableError(f"Ollama request failed ({base_url}): {exc}") from exc

    def test_connection(self) -> Tuple[bool, str]:
        try:
            res = self.generate("Reply with OK.", "Be concise.")
            return True, f"Connected to {self.name} ({res.model})"
        except Exception as exc:
            return False, str(exc)


def _build_direct_chat_fallback(message: str) -> str:
    normalized = re.sub(r"[^a-z0-9\s.]+", " ", message.strip().lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    compact = normalized.replace(" ", "")

    ai_patterns = (
        "what is ai",
        "what is a.i",
        "what is artificial intelligence",
        "define ai",
        "define artificial intelligence",
        "explain ai",
        "explain artificial intelligence",
    )
    if normalized in ai_patterns or compact in ("whatisai", "whatisartificialintelligence") or any(
        normalized.startswith(pattern + " ") for pattern in ai_patterns
    ):
        return (
            "Artificial intelligence (AI) is the field of creating computer systems that can perform "
            "tasks which usually require human intelligence, such as understanding language, recognizing "
            "images, learning from examples, reasoning, and making decisions. "
            "Common examples include chatbots, recommendation systems, speech recognition, translation, "
            "and computer vision."
        )

    if normalized in ("what is machine learning", "define machine learning", "explain machine learning"):
        return (
            "Machine learning is a branch of artificial intelligence where computer systems learn patterns "
            "from data and improve their performance on a task over time, rather than following only "
            "explicitly written rules."
        )

    if normalized in ("what is rag", "what is retrieval augmented generation", "define rag"):
        return (
            "Retrieval-Augmented Generation (RAG) combines information retrieval with text generation. "
            "The system retrieves relevant source passages and uses them as context when generating an answer."
        )

    if re.search(r"\b(hello|hi|hey)\b", normalized):
        return "Hello! How can I help you today?"

    if "who are you" in normalized or "what are you" in normalized:
        return (
            "I am the local TrustRAG assistant. I can help you chat, and in TrustRAG mode I retrieve "
            "uploaded Knowledge Base evidence before producing and verifying an answer."
        )

    if "help" in normalized:
        return (
            "I can help with general conversation, questions, and summarizing information. "
            "For answers grounded in your own documents, upload files to the Knowledge Base and use "
            "the TrustRAG Verified Pipeline."
        )

    return (
        "I do not have a configured external LLM provider for this question in the local runtime. "
        "You can configure an API provider or start Ollama. For source-grounded answers, upload "
        "documents and use the TrustRAG Verified Pipeline."
    )


def _ollama_is_available(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=1.5) as response:
            return response.status == 200
    except Exception:
        return False


def _build_hybrid_retriever(conn: sqlite3.Connection, persist: bool = False) -> HybridRetriever:
    rows = conn.execute(
        """
        SELECT dc.id, dc.document_id, dc.chunk_index, dc.page_number, dc.chunk_text, dc.embedding_json, d.filename
        FROM document_chunks dc
        JOIN documents d ON d.id = dc.document_id
        WHERE d.status = 'processed'
        """
    ).fetchall()

    chunk_ids: List[str] = []
    texts: List[str] = []
    vectors: List[List[float]] = []
    meta: Dict[str, Dict[str, Any]] = {}

    for r in rows:
        chunk_ids.append(r["id"])
        texts.append(r["chunk_text"])
        try:
            vectors.append(json.loads(r["embedding_json"]))
        except Exception:
            vectors.append([])
        meta[r["id"]] = {
            "document_id": r["document_id"],
            "filename": r["filename"],
            "page_number": r["page_number"],
            "chunk_index": r["chunk_index"],
            "chunk_text": r["chunk_text"],
        }

    emb = _get_embedding_service()
    vs = FaissVectorStore()
    expected_dim = len(vectors[0]) if vectors and vectors[0] else None
    loaded = False
    if not persist and chunk_ids:
        loaded = vs.load(expected_model_name=emb.model_name, expected_dim=expected_dim, fallback_vectors=vectors)
        if loaded and len(vs._ids) != len(chunk_ids):
            loaded = False
    if not loaded:
        vs.build(chunk_ids, vectors, persist=persist, model_name=emb.model_name, embedding_mode=emb.last_mode)

    bm25 = BM25Retriever()
    if chunk_ids:
        bm25.fit(chunk_ids, texts)
    hybrid = HybridRetriever(SemanticRetriever(emb, vs), bm25)
    hybrid.set_metadata(meta)
    return hybrid


def _build_controller(conn: sqlite3.Connection, provider_name: Optional[str] = None) -> Tuple[AdaptiveCorrectionController, Dict[str, Any]]:
    cfg = _get_or_create_model_config(conn)
    chosen = (provider_name or cfg["active_provider"]).lower()
    retriever = _build_hybrid_retriever(conn)
    matcher = EvidenceMatcher(
        _get_nli_verifier(),
        support_threshold=float(cfg["support_threshold"]),
        contradiction_threshold=float(cfg["contradiction_threshold"]),
    )
    verifier = VerificationPipeline(matcher, min_support_ratio=float(cfg["min_claim_support_ratio"]))
    ctrl = AdaptiveCorrectionController(
        query_processor=QueryProcessor(),
        retriever=retriever,
        llm_provider=_StdlibHttpLLM(chosen, cfg),
        verifier=verifier,
        max_iterations=int(cfg["max_correction_iterations"]),
        max_retrievals=int(cfg["max_retrieval_attempts"]),
        min_support_ratio=float(cfg["min_claim_support_ratio"]),
    )
    return ctrl, cfg


def _serialize_hit(h) -> Dict[str, Any]:
    return {
        "chunkId": h.chunk_id,
        "documentId": h.document_id,
        "filename": h.filename,
        "pageNumber": h.page_number,
        "chunkIndex": h.chunk_index,
        "chunkText": h.chunk_text,
        "semanticScore": h.semantic_score,
        "bm25Score": h.bm25_score,
        "hybridScore": h.hybrid_score,
        "rank": h.rank,
        "fusionMethod": h.fusion_method,
    }


def _serialize_query_analysis(q) -> Dict[str, Any]:
    return {
        "originalQuery": q.original_query,
        "normalizedQuery": q.normalized_query,
        "keywords": q.keywords,
        "mainTopic": q.main_topic,
        "requiresMultiDoc": q.requires_multi_doc,
        "expandedQueries": q.expanded_queries,
        "route": q.route,
    }


def _serialize_report(r) -> Dict[str, Any]:
    return {
        "verifierModel": r.verifier_model,
        "verificationMode": getattr(r, "verification_mode", "HEURISTIC_FALLBACK"),
        "totalClaims": r.total_claims,
        "supportedCount": r.supported_count,
        "contradictedCount": r.contradicted_count,
        "unsupportedCount": r.unsupported_count,
        "uncertainCount": r.uncertain_count,
        "conflictCount": getattr(r, "conflict_count", 0),
        "supportRate": r.support_rate,
        "overallFaithfulness": r.overall_faithfulness,
        "overallStatus": r.overall_status,
        "claims": [
            {
                "claimIndex": c.claim_index,
                "claimText": c.claim_text,
                "label": c.label,
                "confidence": c.confidence,
                "entailmentScore": c.entailment_score,
                "contradictionScore": c.contradiction_score,
                "neutralScore": c.neutral_score,
                "sourceDocument": c.source_document,
                "sourcePage": c.source_page,
                "supportingEvidence": c.supporting_evidence,
                "contradictingEvidence": c.contradicting_evidence,
                "hasConflict": getattr(c, "has_conflict", False),
                "classificationReason": getattr(c, "classification_reason", ""),
            }
            for c in r.claims
        ],
    }


def _serialize_experiment_row(r: sqlite3.Row) -> Dict[str, Any]:
    d = dict(r)
    d["ablation_study"] = bool(d.get("ablation_study", 0))
    return d


def _serialize_metric_row(r: sqlite3.Row) -> Dict[str, Any]:
    d = dict(r)
    d["is_ground_truth_based"] = 1 if d.get("is_ground_truth_based") else 0
    return d


def _list_datasets() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for key, meta in SYNTHETIC_DATASET_REGISTRY.items():
        sample_count = 0
        if Path(meta["path"]).exists():
            sample_count = len(meta["loader"](meta["path"], limit=200))
        items.append(
            {
                "id": key,
                "name": meta["name"],
                "description": meta["description"],
                "licenseNote": meta["licenseNote"],
                "datasetSource": meta["datasetSource"],
                "datasetVersion": meta["datasetVersion"],
                "datasetSplit": meta["datasetSplit"],
                "isOfficial": meta["isOfficial"],
                "sampleCount": sample_count,
            }
        )
    items.extend(list_imported_datasets())
    return items


def _resolve_dataset(ds_key: str) -> Dict[str, Any]:
    if ds_key in SYNTHETIC_DATASET_REGISTRY:
        return SYNTHETIC_DATASET_REGISTRY[ds_key]
    for imported in list_imported_datasets():
        if imported["id"] == ds_key:
            return {**imported, "loader": DatasetAdapter.load_synthetic_sanity}
    return SYNTHETIC_DATASET_REGISTRY["synthetic_trustrag_sanity"]


def _ingest_sample_corpus(conn: sqlite3.Connection) -> Dict[str, int]:
    cfg = _get_or_create_model_config(conn)
    proc = DocumentProcessor()
    emb = _get_embedding_service()
    specs = list(DEFAULT_SAMPLE_SPECS)
    overview_file = Path("datasets/sample_documents/trustrag_overview.md")
    if overview_file.exists():
        specs.append((overview_file.name, overview_file.read_text(encoding="utf-8")))

    inserted_docs = 0
    total_chunks = 0
    now = _now_iso()
    for filename, content in specs:
        raw = content.encode("utf-8")
        pages, chunks, full_text, doc_hash = proc.process(
            raw, filename, chunk_size=int(cfg["chunk_size"]), chunk_overlap=int(cfg["chunk_overlap"])
        )
        exists = conn.execute("SELECT id FROM documents WHERE doc_hash = ?", (doc_hash,)).fetchone()
        if exists:
            continue
        vectors = emb.encode([c.chunk_text for c in chunks])
        doc_id = str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO documents
            (id, filename, file_type, file_size, page_count, chunk_count, doc_hash, embedding_model, embedding_mode, chunk_size, chunk_overlap, status, ocr_used, raw_text, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                filename,
                ".md",
                len(raw),
                len(pages),
                len(chunks),
                doc_hash,
                cfg["embedding_model"],
                emb.last_mode,
                int(cfg["chunk_size"]),
                int(cfg["chunk_overlap"]),
                "processed",
                1 if proc.last_ocr_used else 0,
                full_text,
                now,
            ),
        )
        for ch, vec in zip(chunks, vectors):
            conn.execute(
                """
                INSERT INTO document_chunks
                (id, document_id, chunk_index, page_number, chunk_text, token_count, embedding_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), doc_id, ch.chunk_index, ch.page_number, ch.chunk_text, ch.token_count, json.dumps(vec), now),
            )
            total_chunks += 1
        inserted_docs += 1
    conn.commit()
    if inserted_docs > 0:
        _build_hybrid_retriever(conn, persist=True)
    return {"insertedDocs": inserted_docs, "totalChunks": total_chunks}


def _persist_pipeline_result(conn: sqlite3.Connection, result, model_arg: Optional[str] = None) -> Dict[str, Any]:
    answer_id = str(uuid.uuid4())
    now = _now_iso()
    citations = [
        {"filename": e.filename, "pageNumber": e.page_number, "chunkId": e.chunk_id, "score": e.hybrid_score}
        for e in result.evidence[:6]
    ]
    report_dict = _serialize_report(result.verification_report)
    initial_report_dict = (
        _serialize_report(result.initial_verification_report)
        if result.initial_verification_report is not None
        else report_dict
    )
    q_analysis_dict = _serialize_query_analysis(result.query_analysis) if result.query_analysis else {}
    gen_mode = getattr(result, "generation_mode", "LLM")

    conn.execute(
        """
        INSERT INTO generated_answers
        (id, query_text, normalized_query, initial_answer, final_answer, status, confidence, provider, model, generation_mode, latency_ms, iterations_count, retrieval_attempts, citations_json, query_analysis_json, initial_report_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            answer_id,
            result.query,
            result.normalized_query,
            result.initial_answer,
            result.final_answer,
            result.status,
            result.confidence,
            result.provider or "configured",
            result.model or model_arg or "configured",
            gen_mode,
            result.latency_ms,
            len(result.correction_history),
            result.retrieval_attempts,
            json.dumps(citations),
            json.dumps(q_analysis_dict),
            json.dumps(initial_report_dict),
            now,
        ),
    )

    for e in result.evidence:
        conn.execute(
            """
            INSERT INTO retrieval_results
            (id, answer_id, query_text, chunk_id, document_id, filename, page_number, semantic_score, bm25_score, hybrid_score, rank_position, fusion_method, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                answer_id,
                result.normalized_query,
                e.chunk_id,
                e.document_id,
                e.filename,
                e.page_number,
                e.semantic_score,
                e.bm25_score,
                e.hybrid_score,
                e.rank,
                e.fusion_method,
                now,
            ),
        )

    for c in result.verification_report.claims:
        conn.execute(
            """
            INSERT INTO claims
            (id, answer_id, claim_index, claim_text, verification_label, confidence, entailment_score, contradiction_score, neutral_score, source_document, source_page, supporting_evidence, contradicting_evidence, has_conflict, classification_reason, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                answer_id,
                c.claim_index,
                c.claim_text,
                c.label,
                c.confidence,
                c.entailment_score,
                c.contradiction_score,
                c.neutral_score,
                c.source_document,
                c.source_page,
                c.supporting_evidence,
                c.contradicting_evidence,
                1 if getattr(c, "has_conflict", False) else 0,
                getattr(c, "classification_reason", ""),
                now,
            ),
        )

    conn.execute(
        """
        INSERT INTO verification_reports
        (id, answer_id, verifier_model, verification_mode, total_claims, supported_count, contradicted_count, unsupported_count, uncertain_count, overall_faithfulness, overall_status, report_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(uuid.uuid4()),
            answer_id,
            result.verification_report.verifier_model,
            getattr(result.verification_report, "verification_mode", "HEURISTIC_FALLBACK"),
            result.verification_report.total_claims,
            result.verification_report.supported_count,
            result.verification_report.contradicted_count,
            result.verification_report.unsupported_count,
            result.verification_report.uncertain_count,
            result.verification_report.overall_faithfulness,
            result.verification_report.overall_status,
            json.dumps(report_dict),
            now,
        ),
    )

    for step in result.correction_history:
        conn.execute(
            """
            INSERT INTO correction_iterations
            (id, answer_id, iteration_number, decision, reason, rewritten_query, additional_chunks_count, candidate_answer, support_rate_before, support_rate_after, verification_summary_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                answer_id,
                step.iteration_number,
                step.decision,
                step.reason,
                step.rewritten_query,
                step.additional_chunks_count,
                step.candidate_answer,
                step.support_rate_before,
                step.support_rate_after,
                json.dumps(
                    {
                        "totalClaims": step.report.total_claims,
                        "supportedCount": step.report.supported_count,
                        "unsupportedCount": step.report.unsupported_count,
                        "contradictedCount": step.report.contradicted_count,
                        "conflictCount": getattr(step.report, "conflict_count", 0),
                        "supportRate": step.report.support_rate,
                    }
                ),
                now,
            ),
        )

    conn.commit()
    return {
        "answerId": answer_id,
        "answer_id": answer_id,
        "query": result.query,
        "queryAnalysis": q_analysis_dict,
        "initialAnswer": result.initial_answer,
        "initial_answer": result.initial_answer,
        "finalAnswer": result.final_answer,
        "final_answer": result.final_answer,
        "status": result.status,
        "confidence": result.confidence,
        "provider": result.provider,
        "model": result.model or model_arg or "configured",
        "generationMode": gen_mode,
        "verificationMode": getattr(result.verification_report, "verification_mode", "HEURISTIC_FALLBACK"),
        "latencyMs": result.latency_ms,
        "latency_ms": result.latency_ms,
        "iterationsCount": len(result.correction_history),
        "retrievalAttempts": result.retrieval_attempts,
        "retrieval_attempts": result.retrieval_attempts,
        "evidence": [_serialize_hit(e) for e in result.evidence],
        "semanticResults": [_serialize_hit(e) for e in result.semantic_results],
        "bm25Results": [_serialize_hit(e) for e in result.bm25_results],
        "initialVerificationReport": initial_report_dict,
        "verificationReport": report_dict,
        "correctionHistory": [
            {
                "iterationNumber": s.iteration_number,
                "decision": s.decision,
                "reason": s.reason,
                "rewrittenQuery": s.rewritten_query,
                "additionalChunksCount": s.additional_chunks_count,
                "candidateAnswer": s.candidate_answer,
                "supportRateBefore": s.support_rate_before,
                "supportRateAfter": s.support_rate_after,
                "verificationReport": _serialize_report(s.report),
            }
            for s in result.correction_history
        ],
        "groundingLinks": [],
        "citations": citations,
    }


def _summarize_human_evals(conn: sqlite3.Connection, experiment_id: str) -> Dict[str, Any]:
    rows = conn.execute(
        "SELECT * FROM human_evaluations WHERE experiment_id = ? ORDER BY created_at DESC",
        (experiment_id,),
    ).fetchall()
    by_variant: Dict[str, List[sqlite3.Row]] = {}
    for r in rows:
        by_variant.setdefault(r["system_variant"], []).append(r)

    summary = {}
    for variant, items in by_variant.items():
        n = len(items)
        summary[variant] = {
            "count": n,
            "avg_human_faithfulness": round(sum(float(i["faithfulness_score"]) for i in items) / n, 4),
            "avg_human_relevance": round(sum(float(i["relevance_score"]) for i in items) / n, 4),
            "human_hallucination_rate": round(sum(1 for i in items if i["hallucination_present"]) / n, 4),
        }

    return {
        "totalAnnotations": len(rows),
        "byVariant": summary,
        "annotations": [
            {
                "id": r["id"],
                "experiment_id": r["experiment_id"],
                "sample_id": r["sample_id"],
                "system_variant": r["system_variant"],
                "annotator": r["annotator"],
                "faithfulness_score": r["faithfulness_score"],
                "relevance_score": r["relevance_score"],
                "hallucination_present": bool(r["hallucination_present"]),
                "notes": r["notes"],
                "created_at": r["created_at"],
            }
            for r in rows
        ],
    }


def _parse_multipart(content_type: str, body: bytes) -> Tuple[Dict[str, str], Optional[Tuple[str, bytes]]]:
    match = re.search(r'boundary=(?:"([^"]+)"|([^\s;]+))', content_type)
    if not match:
        raise ValueError("Missing multipart boundary.")
    boundary = (match.group(1) or match.group(2)).encode("latin-1")
    parts = body.split(b"--" + boundary)
    fields: Dict[str, str] = {}
    uploaded: Optional[Tuple[str, bytes]] = None
    for part in parts:
        if not part or part in (b"--", b"--\r\n", b"\r\n"):
            continue
        if b"\r\n\r\n" not in part:
            continue
        header_bytes, content = part.split(b"\r\n\r\n", 1)
        if content.endswith(b"\r\n"):
            content = content[:-2]
        header_text = header_bytes.decode("utf-8", errors="ignore")
        name_m = re.search(r'name="([^"]+)"', header_text)
        file_m = re.search(r'filename="([^"]*)"', header_text)
        if not name_m:
            continue
        field_name = name_m.group(1)
        if file_m:
            uploaded = (file_m.group(1) or "upload.txt", content)
        else:
            fields[field_name] = content.decode("utf-8", errors="replace")
    return fields, uploaded


class TrustRAGRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _cors_origin(self) -> Optional[str]:
        origin = self.headers.get("Origin", "")
        if origin and origin in ALLOWED_ORIGINS:
            return origin
        return None

    def _send_bytes(
        self,
        status: int,
        payload: bytes,
        content_type: str,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        cors = self._cors_origin()
        if cors:
            self.send_header("Access-Control-Allow-Origin", cors)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, status: int, data: Any) -> None:
        self._send_bytes(status, json.dumps(data).encode("utf-8"), "application/json; charset=utf-8")

    def _check_auth(self, path: str) -> bool:
        if os.getenv("REQUIRE_API_AUTH", "false").lower() != "true":
            return True
        if not path.startswith("/api") or path == "/api/health":
            return True
        expected = os.getenv("API_AUTH_TOKEN", "").strip()
        auth_header = self.headers.get("Authorization", "")
        token = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        if not expected or not hmac.compare_digest(token, expected):
            self._send_json(401, {"detail": "Valid Bearer API token required."})
            return False
        return True

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or "0")
        return self.rfile.read(length) if length > 0 else b""

    def _read_json(self) -> Dict[str, Any]:
        raw = self._read_body()
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self) -> None:
        self._send_bytes(204, b"", "text/plain")

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        if not self._check_auth(path):
            return

        try:
            with _db_conn() as conn:
                if path == "/api/health":
                    cfg = _get_or_create_model_config(conn)
                    emb = _get_embedding_service()
                    ver = _get_nli_verifier()
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "backend": "fastapi",
                            "runtime": "python-stdlib",
                            "database": "sqlite",
                            "app": "TrustRAG",
                            "device": os.getenv("DEVICE", "cpu"),
                            "geminiConfigured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
                            "groqConfigured": bool(os.getenv("GROQ_API_KEY", "").strip()),
                            "huggingfaceConfigured": bool(os.getenv("HUGGINGFACE_API_TOKEN", "").strip()),
                            "activeProvider": cfg["active_provider"],
                            "llm_provider": cfg["active_provider"],
                            "embeddingModel": cfg["embedding_model"],
                            "embedding_model": cfg["embedding_model"],
                            "embeddingMode": emb.last_mode,
                            "verifierModel": cfg["verifier_model"],
                            "verifier_model": cfg["verifier_model"],
                            "verificationMode": ver.last_mode,
                            "authRequired": os.getenv("REQUIRE_API_AUTH", "false").lower() == "true",
                            "timestamp": _now_iso(),
                        },
                    )
                    return

                if path == "/api/dashboard":
                    cfg = _get_or_create_model_config(conn)
                    docs_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
                    chunks_count = conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
                    answers_count = conn.execute("SELECT COUNT(*) FROM generated_answers").fetchone()[0]
                    verified_claims = conn.execute("SELECT COUNT(*) FROM claims WHERE verification_label = 'SUPPORTED'").fetchone()[0]
                    contradicted_claims = conn.execute("SELECT COUNT(*) FROM claims WHERE verification_label = 'CONTRADICTED'").fetchone()[0]
                    pure_unsupported = conn.execute("SELECT COUNT(*) FROM claims WHERE verification_label = 'UNSUPPORTED'").fetchone()[0]
                    uncertain_claims = conn.execute("SELECT COUNT(*) FROM claims WHERE verification_label = 'UNCERTAIN'").fetchone()[0]
                    conflict_claims = conn.execute("SELECT COUNT(*) FROM claims WHERE has_conflict = 1").fetchone()[0]
                    correction_attempts = conn.execute("SELECT COUNT(*) FROM correction_iterations WHERE decision IN ('RETRIEVE_AGAIN', 'REGENERATE')").fetchone()[0]
                    correction_successes = conn.execute("SELECT COUNT(*) FROM generated_answers WHERE status = 'CORRECTED'").fetchone()[0]
                    abstentions = conn.execute("SELECT COUNT(*) FROM generated_answers WHERE status = 'ABSTAINED'").fetchone()[0]
                    avg_ms = conn.execute("SELECT COALESCE(AVG(latency_ms), 0) FROM generated_answers").fetchone()[0]

                    recent_answers = [
                        dict(r)
                        for r in conn.execute(
                            "SELECT id, query_text, status, confidence, latency_ms, iterations_count, created_at FROM generated_answers ORDER BY created_at DESC LIMIT 12"
                        ).fetchall()
                    ]
                    latest_exp = conn.execute(
                        "SELECT * FROM evaluation_experiments WHERE ablation_study = 0 ORDER BY created_at DESC LIMIT 1"
                    ).fetchone() or conn.execute(
                        "SELECT * FROM evaluation_experiments ORDER BY created_at DESC LIMIT 1"
                    ).fetchone()
                    baseline_metrics = (
                        [
                            _serialize_metric_row(m)
                            for m in conn.execute(
                                "SELECT * FROM evaluation_metrics WHERE experiment_id = ?", (latest_exp["id"],)
                            ).fetchall()
                        ]
                        if latest_exp
                        else []
                    )

                    latest_abl = conn.execute(
                        "SELECT * FROM evaluation_experiments WHERE ablation_study = 1 ORDER BY created_at DESC LIMIT 1"
                    ).fetchone()
                    ablation_metrics = (
                        [
                            _serialize_metric_row(m)
                            for m in conn.execute(
                                "SELECT * FROM evaluation_metrics WHERE experiment_id = ?", (latest_abl["id"],)
                            ).fetchall()
                        ]
                        if latest_abl
                        else []
                    )

                    err_rows = conn.execute(
                        """
                        SELECT id, answer_id, claim_text, verification_label, has_conflict, contradiction_score, entailment_score, source_document, classification_reason
                        FROM claims
                        WHERE verification_label IN ('CONTRADICTED', 'UNSUPPORTED', 'UNCERTAIN') OR has_conflict = 1
                        ORDER BY created_at DESC LIMIT 8
                        """
                    ).fetchall()
                    iter_rows = conn.execute("SELECT decision, support_rate_before, support_rate_after, additional_chunks_count FROM correction_iterations").fetchall()
                    decision_counts = {"ACCEPT": 0, "RETRIEVE_AGAIN": 0, "REGENERATE": 0, "ABSTAIN": 0}
                    deltas: List[float] = []
                    chunks_added_total = 0
                    for ir in iter_rows:
                        decision_counts[ir["decision"]] = decision_counts.get(ir["decision"], 0) + 1
                        deltas.append(float(ir["support_rate_after"] or 0.0) - float(ir["support_rate_before"] or 0.0))
                        chunks_added_total += int(ir["additional_chunks_count"] or 0)

                    exp_count = conn.execute("SELECT COUNT(*) FROM evaluation_experiments").fetchone()[0]
                    recent_exps = [
                        _serialize_experiment_row(r)
                        for r in conn.execute("SELECT * FROM evaluation_experiments ORDER BY created_at DESC LIMIT 8").fetchall()
                    ]
                    active_model = (
                        cfg["gemini_model"]
                        if cfg["active_provider"] == "gemini"
                        else cfg["groq_model"]
                        if cfg["active_provider"] == "groq"
                        else cfg["ollama_model"]
                        if cfg["active_provider"] == "ollama"
                        else cfg["huggingface_model"]
                    )

                    self._send_json(
                        200,
                        {
                            "stats": {
                                "totalDocuments": int(docs_count),
                                "totalChunks": int(chunks_count),
                                "totalQuestionsAnswered": int(answers_count),
                                "verifiedClaims": int(verified_claims),
                                "contradictedClaims": int(contradicted_claims),
                                "pureUnsupportedClaims": int(pure_unsupported),
                                "unsupportedClaims": int(contradicted_claims) + int(pure_unsupported),
                                "uncertainClaims": int(uncertain_claims),
                                "conflictClaims": int(conflict_claims),
                                "correctionAttempts": int(correction_attempts),
                                "correctionSuccesses": int(correction_successes),
                                "abstentions": int(abstentions),
                                "avgResponseTimeMs": int(round(float(avg_ms))),
                                "experimentsCount": int(exp_count),
                                "activeProvider": cfg["active_provider"],
                                "activeModel": active_model,
                                "embeddingModel": cfg["embedding_model"],
                                "verifierModel": cfg["verifier_model"],
                                "supportThreshold": cfg["support_threshold"],
                                "contradictionThreshold": cfg["contradiction_threshold"],
                                "minClaimSupportRatio": cfg["min_claim_support_ratio"],
                                "fusionMethod": cfg["fusion_method"],
                                "topK": cfg["final_top_k"],
                            },
                            "recentAnswers": recent_answers,
                            "latestExperiment": _serialize_experiment_row(latest_exp) if latest_exp else None,
                            "baselineVsTrustrag": baseline_metrics,
                            "latestAblation": _serialize_experiment_row(latest_abl) if latest_abl else None,
                            "ablationMetrics": ablation_metrics,
                            "errorAnalysis": [
                                {
                                    "id": r["id"],
                                    "answer_id": r["answer_id"],
                                    "claim_text": r["claim_text"],
                                    "label": r["verification_label"],
                                    "has_conflict": bool(r["has_conflict"]),
                                    "contradiction_score": r["contradiction_score"],
                                    "entailment_score": r["entailment_score"],
                                    "source_document": r["source_document"],
                                    "classification_reason": r["classification_reason"] or "",
                                }
                                for r in err_rows
                            ],
                            "correctionAnalysis": {
                                "totalIterations": len(iter_rows),
                                "decisionCounts": decision_counts,
                                "avgSupportDelta": round(sum(deltas) / len(deltas), 4) if deltas else 0.0,
                                "totalAdditionalChunks": chunks_added_total,
                            },
                            "datasets": _list_datasets(),
                            "recentExperiments": recent_exps,
                        },
                    )
                    return

                if path == "/api/answers":
                    rows = conn.execute(
                        "SELECT id, query_text, status, confidence, provider, model, latency_ms, iterations_count, retrieval_attempts, created_at FROM generated_answers ORDER BY created_at DESC LIMIT 30"
                    ).fetchall()
                    self._send_json(200, {"answers": [dict(r) for r in rows]})
                    return

                if path == "/api/documents":
                    q = (qs.get("q", [""])[0] or "").strip().lower()
                    rows = conn.execute(
                        "SELECT id, filename, file_type, file_size, page_count, chunk_count, doc_hash, embedding_model, embedding_mode, chunk_size, chunk_overlap, status, ocr_used, created_at FROM documents ORDER BY created_at DESC"
                    ).fetchall()
                    docs = [dict(r) for r in rows if (not q or q in r["filename"].lower())]
                    for d in docs:
                        d["ocr_used"] = bool(d.get("ocr_used", 0))
                    self._send_json(200, {"documents": docs})
                    return

                if path.startswith("/api/documents/"):
                    doc_id = path.split("/")[-1]
                    doc = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
                    if not doc:
                        self._send_json(404, {"detail": "Document not found."})
                        return
                    chunks = conn.execute(
                        "SELECT id, chunk_index, page_number, chunk_text, token_count, created_at FROM document_chunks WHERE document_id = ? ORDER BY chunk_index ASC",
                        (doc_id,),
                    ).fetchall()
                    d = dict(doc)
                    d["ocr_used"] = bool(d.get("ocr_used", 0))
                    self._send_json(200, {"document": d, "chunk_count": len(chunks), "chunks": [dict(c) for c in chunks]})
                    return

                if path.startswith("/api/correction/"):
                    run_id = path.split("/")[-1]
                    ans = conn.execute("SELECT * FROM generated_answers WHERE id = ?", (run_id,)).fetchone()
                    if not ans:
                        self._send_json(404, {"detail": "Correction run not found."})
                        return
                    claims = [dict(c) for c in conn.execute("SELECT * FROM claims WHERE answer_id = ? ORDER BY claim_index ASC", (run_id,)).fetchall()]
                    for c in claims:
                        c["has_conflict"] = bool(c.get("has_conflict", 0))
                    iterations = [dict(it) for it in conn.execute("SELECT * FROM correction_iterations WHERE answer_id = ? ORDER BY iteration_number ASC, created_at ASC", (run_id,)).fetchall()]
                    hits = [dict(r) for r in conn.execute("SELECT * FROM retrieval_results WHERE answer_id = ? ORDER BY rank_position ASC", (run_id,)).fetchall()]
                    rep = conn.execute("SELECT * FROM verification_reports WHERE answer_id = ?", (run_id,)).fetchone()
                    self._send_json(
                        200,
                        {
                            "answer": dict(ans),
                            "claims": claims,
                            "iterations": iterations,
                            "retrievalResults": hits,
                            "report": dict(rep) if rep else None,
                        },
                    )
                    return

                if path == "/api/conversations":
                    rows = conn.execute("SELECT * FROM conversations ORDER BY updated_at DESC LIMIT 25").fetchall()
                    self._send_json(200, {"conversations": [dict(r) for r in rows]})
                    return

                if path.startswith("/api/conversations/"):
                    cid = path.split("/")[-1]
                    conv = conn.execute("SELECT id, title FROM conversations WHERE id = ?", (cid,)).fetchone()
                    if not conv:
                        self._send_json(404, {"detail": "Conversation not found."})
                        return
                    msgs = [dict(m) for m in conn.execute("SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC", (cid,)).fetchall()]
                    self._send_json(200, {"conversation": dict(conv), "messages": msgs})
                    return

                if path == "/api/jarvis/status":
                    self._send_json(200, {
                        "approvedFolder": JARVIS_APPROVED_FOLDER,
                        "permissions": _jarvis_permissions(),
                        "commands": sorted(JARVIS_APP_COMMANDS),
                        "audit": _jarvis_audit_rows(50),
                        "pendingConfirmations": _jarvis_pending_count(),
                        "integrations": _jarvis_integrations(),
                        "protectedCapabilities": {
                            "firmware": {"enabled": False, "requires": "Signed manufacturer firmware integration"},
                            "kernel": {"enabled": False, "requires": "Signed kernel or driver integration"},
                            "account": {"enabled": True, "requires": "Settings viewing enabled; password and identity changes require confirmation"},
                            "destructive": {"enabled": False, "requires": "Explicit confirmation and a manufacturer-specific provider"},
                        },
                    })
                    return

                if path == "/api/jarvis/diagnostics":
                    if not _jarvis_permissions().get("diagnostics", False):
                        self._send_json(403, {"detail": "Hardware diagnostics permission is disabled."})
                        return
                    result = _read_only_diagnostics()
                    _jarvis_audit("diagnostics.read-only", "SUCCESS" if result["ok"] else "FAILED", {"target": "Windows systeminfo"})
                    self._send_json(200, result)
                    return

                if path == "/api/jarvis/audit":
                    self._send_json(200, {"audit": _jarvis_audit_rows(100)})
                    return

                if path == "/api/settings/models":
                    cfg = _get_or_create_model_config(conn)
                    self._send_json(
                        200,
                        {
                            "config": cfg,
                            "envStatus": {
                                "geminiConfigured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
                                "groqConfigured": bool(os.getenv("GROQ_API_KEY", "").strip()),
                                "huggingfaceConfigured": bool(os.getenv("HUGGINGFACE_API_TOKEN", "").strip()),
                                "ollamaBaseUrl": cfg["ollama_base_url"],
                            },
                        },
                    )
                    return

                if path == "/api/evaluation/datasets":
                    self._send_json(200, {"datasets": _list_datasets()})
                    return

                if path == "/api/evaluation/experiments":
                    exps = [_serialize_experiment_row(r) for r in conn.execute("SELECT * FROM evaluation_experiments ORDER BY created_at DESC").fetchall()]
                    metrics = [_serialize_metric_row(r) for r in conn.execute("SELECT * FROM evaluation_metrics").fetchall()]
                    self._send_json(200, {"experiments": exps, "metrics": metrics})
                    return

                if path == "/api/experiments":
                    exps = [_serialize_experiment_row(r) for r in conn.execute("SELECT * FROM evaluation_experiments ORDER BY created_at DESC").fetchall()]
                    self._send_json(200, {"experiments": exps})
                    return

                if path == "/api/evaluation/compare":
                    exp = conn.execute("SELECT * FROM evaluation_experiments WHERE mode = 'compare' ORDER BY created_at DESC LIMIT 1").fetchone()
                    if not exp:
                        self._send_json(200, {"experiment": None, "metrics": []})
                        return
                    metrics = [_serialize_metric_row(m) for m in conn.execute("SELECT * FROM evaluation_metrics WHERE experiment_id = ?", (exp["id"],)).fetchall()]
                    self._send_json(200, {"experiment": _serialize_experiment_row(exp), "metrics": metrics})
                    return

                if path == "/api/evaluation/paper-package":
                    fmt = (qs.get("format", ["json"])[0] or "json").lower()
                    exp_id = (qs.get("experimentId", [None])[0]) or None
                    cfg = _get_or_create_model_config(conn)
                    datasets = _list_datasets()
                    base_exp = None
                    abl_exp = None
                    if exp_id:
                        target = conn.execute("SELECT * FROM evaluation_experiments WHERE id = ?", (exp_id,)).fetchone()
                        if not target:
                            self._send_json(404, {"detail": "Experiment not found."})
                            return
                        if target["ablation_study"]:
                            abl_exp = target
                        else:
                            base_exp = target
                    if not base_exp:
                        base_exp = conn.execute("SELECT * FROM evaluation_experiments WHERE ablation_study = 0 ORDER BY created_at DESC LIMIT 1").fetchone()
                    if not abl_exp:
                        abl_exp = conn.execute("SELECT * FROM evaluation_experiments WHERE ablation_study = 1 ORDER BY created_at DESC LIMIT 1").fetchone()
                    base_metrics = (
                        [_serialize_metric_row(m) for m in conn.execute("SELECT * FROM evaluation_metrics WHERE experiment_id = ?", (base_exp["id"],)).fetchall()]
                        if base_exp
                        else []
                    )
                    abl_metrics = (
                        [_serialize_metric_row(m) for m in conn.execute("SELECT * FROM evaluation_metrics WHERE experiment_id = ?", (abl_exp["id"],)).fetchall()]
                        if abl_exp
                        else []
                    )
                    ref_exp = abl_exp or base_exp
                    human_summary = _summarize_human_evals(conn, ref_exp["id"]) if ref_exp else None
                    emb = _get_embedding_service()
                    nli = _get_nli_verifier()
                    pkg = generate_research_paper_package(
                        model_config=cfg,
                        datasets=datasets,
                        baseline_experiment=_serialize_experiment_row(base_exp) if base_exp else None,
                        baseline_metrics=base_metrics,
                        ablation_experiment=_serialize_experiment_row(abl_exp) if abl_exp else None,
                        ablation_metrics=abl_metrics,
                        runtime_modes={"embedding_mode": emb.last_mode, "verification_mode": nli.last_mode, "device": emb.device},
                        human_eval_summary=human_summary,
                    )
                    if fmt in ("markdown", "md"):
                        self._send_bytes(
                            200,
                            pkg["markdown"].encode("utf-8"),
                            "text/markdown; charset=utf-8",
                            {"Content-Disposition": 'attachment; filename="trustrag_research_paper_package.md"'},
                        )
                        return
                    self._send_json(200, pkg)
                    return

                if path.startswith("/api/evaluation/experiments/"):
                    parts = path.strip("/").split("/")
                    # /api/evaluation/experiments/{id}[/sub]
                    exp_id = parts[3] if len(parts) >= 4 else ""
                    sub = parts[4] if len(parts) >= 5 else ""
                    exp = conn.execute("SELECT * FROM evaluation_experiments WHERE id = ?", (exp_id,)).fetchone()
                    if not exp:
                        self._send_json(404, {"detail": "Experiment not found."})
                        return
                    metrics = [_serialize_metric_row(m) for m in conn.execute("SELECT * FROM evaluation_metrics WHERE experiment_id = ?", (exp_id,)).fetchall()]
                    if sub == "human":
                        self._send_json(200, _summarize_human_evals(conn, exp_id))
                        return
                    if sub == "reproducibility":
                        repro = exp["reproducibility_json"] or "{}"
                        self._send_bytes(
                            200,
                            repro.encode("utf-8"),
                            "application/json; charset=utf-8",
                            {"Content-Disposition": f'attachment; filename="trustrag_reproducibility_{exp_id}.json"'},
                        )
                        return
                    if sub == "ablation-svg":
                        svg = render_ablation_svg_chart(
                            [{**m, "variant": m["system_variant"]} for m in metrics],
                            title=f"TrustRAG Ablation — {exp['name']}",
                        )
                        self._send_bytes(
                            200,
                            svg.encode("utf-8"),
                            "image/svg+xml; charset=utf-8",
                            {"Content-Disposition": f'attachment; filename="trustrag_ablation_{exp_id}.svg"'},
                        )
                        return
                    if sub == "export":
                        fmt = (qs.get("format", ["json"])[0] or "json").lower()
                        if fmt == "csv":
                            buf = io.StringIO()
                            w = csv.writer(buf)
                            w.writerow([
                                "experiment_id", "experiment_name", "dataset_name", "dataset_source",
                                "dataset_version", "dataset_license", "dataset_split", "system_variant",
                                "num_runs", "precision_at_k", "recall_at_k", "mrr", "ndcg",
                                "answer_faithfulness", "ci_95_faithfulness", "claim_support_rate", "ci_95_support_rate",
                                "unsupported_claim_rate", "contradiction_rate", "answer_relevance",
                                "abstention_rate", "correction_success_rate", "avg_response_time_ms", "is_ground_truth_based",
                            ])
                            for m in metrics:
                                w.writerow([
                                    exp["id"], exp["name"], exp["dataset_name"], exp["dataset_source"],
                                    exp["dataset_version"], exp["dataset_license"], exp["dataset_split"],
                                    m["system_variant"], m["num_runs"], m["precision_at_k"], m["recall_at_k"],
                                    m["mrr"], m["ndcg"], m["answer_faithfulness"], m["ci_95_faithfulness"],
                                    m["claim_support_rate"], m["ci_95_support_rate"], m["unsupported_claim_rate"],
                                    m["contradiction_rate"], m["answer_relevance"], m["abstention_rate"],
                                    m["correction_success_rate"], m["avg_response_time_ms"], m["is_ground_truth_based"],
                                ])
                            self._send_bytes(
                                200,
                                buf.getvalue().encode("utf-8"),
                                "text/csv; charset=utf-8",
                                {"Content-Disposition": f'attachment; filename="trustrag_experiment_{exp_id}.csv"'},
                            )
                            return
                        self._send_bytes(
                            200,
                            json.dumps(
                                {
                                    "experiment": _serialize_experiment_row(exp),
                                    "metrics": metrics,
                                    "humanEvaluation": _summarize_human_evals(conn, exp_id),
                                },
                                indent=2,
                            ).encode("utf-8"),
                            "application/json; charset=utf-8",
                            {"Content-Disposition": f'attachment; filename="trustrag_experiment_{exp_id}.json"'},
                        )
                        return

                    self._send_json(
                        200,
                        {
                            "experiment": _serialize_experiment_row(exp),
                            "metrics": metrics,
                            "humanEvaluation": _summarize_human_evals(conn, exp_id),
                        },
                    )
                    return

            self._send_json(404, {"detail": f"Unknown endpoint: {path}"})
        except Exception as exc:
            self._send_json(500, {"detail": str(exc)})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if not self._check_auth(path):
            return

        try:
            with _db_conn() as conn:
                if path == "/api/system/backup":
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                    Path("backups").mkdir(parents=True, exist_ok=True)
                    dst = Path(f"backups/trustrag_{stamp}.db")
                    with sqlite3.connect(str(dst)) as dst_conn:
                        conn.backup(dst_conn)
                    self._send_json(200, {"ok": True, "backupPath": str(dst.name), "timestamp": stamp})
                    return

                if path == "/api/documents/ingest-samples":
                    self._send_json(200, _ingest_sample_corpus(conn))
                    return

                if path == "/api/documents/upload":
                    ctype = self.headers.get("Content-Type", "")
                    raw_body = self._read_body()
                    fields, uploaded = _parse_multipart(ctype, raw_body)
                    if not uploaded:
                        self._send_json(400, {"detail": "File upload field is required."})
                        return
                    filename, raw_bytes = uploaded
                    max_bytes = int(os.getenv("MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
                    if len(raw_bytes) > max_bytes:
                        self._send_json(413, {"detail": "File exceeds 25 MB upload limit."})
                        return
                    cfg = _get_or_create_model_config(conn)
                    c_size = int(fields.get("chunkSize") or fields.get("chunk_size") or cfg["chunk_size"])
                    c_overlap = int(fields.get("chunkOverlap") or fields.get("chunk_overlap") or cfg["chunk_overlap"])
                    proc = DocumentProcessor(max_upload_bytes=max_bytes, enable_ocr=os.getenv("ENABLE_OCR", "false").lower() == "true")
                    outcome = proc.extract_with_metadata(raw_bytes, filename)
                    existing = conn.execute("SELECT filename FROM documents WHERE doc_hash = ?", (outcome.doc_hash,)).fetchone()
                    if existing:
                        self._send_json(409, {"detail": f"Duplicate document: {existing['filename']}"})
                        return
                    chunks = chunk_pages(outcome.pages, chunk_size=c_size, chunk_overlap=c_overlap)
                    emb = _get_embedding_service()
                    vectors = emb.encode([c.chunk_text for c in chunks])
                    doc_id = str(uuid.uuid4())
                    now = _now_iso()
                    conn.execute(
                        """
                        INSERT INTO documents
                        (id, filename, file_type, file_size, page_count, chunk_count, doc_hash, embedding_model, embedding_mode, chunk_size, chunk_overlap, status, ocr_used, raw_text, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            doc_id,
                            outcome.safe_filename,
                            outcome.file_type,
                            len(raw_bytes),
                            len(outcome.pages),
                            len(chunks),
                            outcome.doc_hash,
                            cfg["embedding_model"],
                            emb.last_mode,
                            c_size,
                            c_overlap,
                            "processed",
                            1 if outcome.ocr_used else 0,
                            outcome.full_text,
                            now,
                        ),
                    )
                    for ch, vec in zip(chunks, vectors):
                        conn.execute(
                            """
                            INSERT INTO document_chunks
                            (id, document_id, chunk_index, page_number, chunk_text, token_count, embedding_json, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (str(uuid.uuid4()), doc_id, ch.chunk_index, ch.page_number, ch.chunk_text, ch.token_count, json.dumps(vec), now),
                        )
                    conn.commit()
                    _build_hybrid_retriever(conn, persist=True)
                    doc_row = dict(conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone())
                    doc_row["ocr_used"] = bool(doc_row.get("ocr_used", 0))
                    self._send_json(201, {"document": doc_row})
                    return

                if path.startswith("/api/documents/") and path.endswith("/reprocess"):
                    doc_id = path.split("/")[-2]
                    doc = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
                    if not doc:
                        self._send_json(404, {"detail": "Document not found."})
                        return
                    payload = self._read_json()
                    c_size = int(payload.get("chunkSize") or payload.get("chunk_size") or 500)
                    c_overlap = int(payload.get("chunkOverlap") if payload.get("chunkOverlap") is not None else (payload.get("chunk_overlap") if payload.get("chunk_overlap") is not None else 100))
                    chunks = chunk_pages([PageText(page_number=1, text=doc["raw_text"])], c_size, c_overlap)
                    emb = _get_embedding_service()
                    vectors = emb.encode([c.chunk_text for c in chunks])
                    conn.execute("DELETE FROM document_chunks WHERE document_id = ?", (doc_id,))
                    now = _now_iso()
                    for ch, vec in zip(chunks, vectors):
                        conn.execute(
                            """
                            INSERT INTO document_chunks
                            (id, document_id, chunk_index, page_number, chunk_text, token_count, embedding_json, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (str(uuid.uuid4()), doc_id, ch.chunk_index, ch.page_number, ch.chunk_text, ch.token_count, json.dumps(vec), now),
                        )
                    conn.execute(
                        "UPDATE documents SET chunk_count = ?, chunk_size = ?, chunk_overlap = ?, embedding_mode = ? WHERE id = ?",
                        (len(chunks), c_size, c_overlap, emb.last_mode, doc_id),
                    )
                    conn.commit()
                    _build_hybrid_retriever(conn, persist=True)
                    self._send_json(200, {"ok": True, "chunkCount": len(chunks), "chunk_count": len(chunks), "embeddingMode": emb.last_mode})
                    return

                payload = self._read_json()

                if path == "/api/retrieval/search":
                    cfg = _get_or_create_model_config(conn)
                    q_info = QueryProcessor().process(payload.get("query", ""))
                    sem_k = int(payload.get("semanticTopK") or payload.get("semantic_top_k") or cfg["semantic_top_k"])
                    bm_k = int(payload.get("bm25TopK") or payload.get("bm25_top_k") or cfg["bm25_top_k"])
                    fin_k = int(payload.get("finalTopK") or payload.get("final_top_k") or cfg["final_top_k"])
                    fusion = payload.get("fusionMethod") or payload.get("fusion_method") or cfg["fusion_method"]
                    retriever = _build_hybrid_retriever(conn)
                    sem_hits, bm_hits, hyb_hits = retriever.search_detailed(
                        q_info.normalized_query,
                        semantic_top_k=sem_k,
                        bm25_top_k=bm_k,
                        final_top_k=fin_k,
                        fusion_method=fusion,
                        semantic_weight=float(cfg["semantic_weight"]),
                        bm25_weight=float(cfg["bm25_weight"]),
                    )
                    self._send_json(
                        200,
                        {
                            "analysis": _serialize_query_analysis(q_info),
                            "query": q_info.normalized_query,
                            "semanticResults": [_serialize_hit(h) for h in sem_hits],
                            "bm25Results": [_serialize_hit(h) for h in bm_hits],
                            "hybridResults": [_serialize_hit(h) for h in hyb_hits],
                            "embeddingProvider": cfg["embedding_model"],
                            "embeddingModel": cfg["embedding_model"],
                            "embeddingMode": retriever.embedding_mode,
                            "vectorDim": retriever.vector_dim,
                            "retrievalLatencyMs": retriever.last_latency_ms,
                        },
                    )
                    return

                if path == "/api/verification/verify":
                    text = (payload.get("answerText") or payload.get("answer_text") or "").strip()
                    if not text:
                        self._send_json(400, {"detail": "answerText is required."})
                        return
                    cfg = _get_or_create_model_config(conn)
                    retriever = _build_hybrid_retriever(conn)
                    evidence = retriever.search(payload.get("query") or text[:200], final_top_k=int(cfg["final_top_k"]))
                    matcher = EvidenceMatcher(
                        _get_nli_verifier(),
                        support_threshold=float(payload.get("supportThreshold") or cfg["support_threshold"]),
                        contradiction_threshold=float(payload.get("contradictionThreshold") or cfg["contradiction_threshold"]),
                    )
                    report = VerificationPipeline(matcher, min_support_ratio=float(cfg["min_claim_support_ratio"])).verify(text, evidence)
                    self._send_json(200, {"report": _serialize_report(report), "evidence": [_serialize_hit(e) for e in evidence]})
                    return

                if path in ("/api/query", "/api/correction/run"):
                    query = (payload.get("query") or "").strip()
                    if len(query) < 3:
                        self._send_json(400, {"detail": "Query must be at least 3 characters."})
                        return
                    adaptive = True if path == "/api/correction/run" else bool(
                        payload.get("adaptiveEnabled") if payload.get("adaptiveEnabled") is not None else True
                    )
                    ctrl, _ = _build_controller(conn, provider_name=payload.get("provider"))
                    res = ctrl.run(query, model=payload.get("model"), adaptive=adaptive, context=payload.get("conversationContext"))
                    self._send_json(200, _persist_pipeline_result(conn, res, model_arg=payload.get("model")))
                    return

                if path == "/api/conversations":
                    cid = str(uuid.uuid4())
                    title = (payload.get("title") or "New Research Session")[:80]
                    now = _now_iso()
                    conn.execute("INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)", (cid, title, now, now))
                    conn.commit()
                    self._send_json(201, {"conversation": {"id": cid, "title": title, "created_at": now, "updated_at": now}})
                    return

                if path == "/api/jarvis/permissions":
                    permissions = _save_jarvis_permissions(payload)
                    _jarvis_audit("permissions.updated", "SUCCESS", {"permissions": permissions})
                    self._send_json(200, {"permissions": permissions})
                    return

                if path == "/api/jarvis/integrations/register":
                    vendor = str(payload.get("vendor") or "").strip()
                    capability = str(payload.get("capability") or "").strip()
                    package = str(payload.get("package") or "").strip()
                    allowed = {"firmware", "kernel", "account", "destructive", "diagnostics", "updates"}
                    if not vendor or capability not in allowed or not package:
                        self._send_json(400, {"detail": "Vendor, package, and a supported integration capability are required."})
                        return
                    if capability not in {"firmware", "kernel"}:
                        self._send_json(400, {"detail": "Only firmware and kernel integrations use signed provider registration. Account and destructive integrations require a dedicated vendor approval workflow."})
                        return
                    signed_package = bool(payload.get("signedPackage", False))
                    if not signed_package:
                        self._send_json(403, {"detail": "Unsigned manufacturer integration rejected."})
                        return
                    rows = _jarvis_integrations()
                    row = {
                        "id": str(uuid.uuid4()),
                        "vendor": vendor,
                        "package": package,
                        "capability": capability,
                        "signed": True,
                        "registeredAt": _now_iso(),
                    }
                    rows = [r for r in rows if not (r.get("vendor") == vendor and r.get("capability") == capability)]
                    rows.append(row)
                    _save_jarvis_integrations(rows)
                    _jarvis_audit("integrations.registered", "BLOCKED", {"vendor": vendor, "capability": capability, "reason": "registered for review; execution remains disabled"})
                    self._send_json(200, {"ok": True, "integration": row, "enabled": False, "message": "Signed integration registered for review. Execution remains disabled until signature verification is implemented."})
                    return

                if path == "/api/jarvis/plan":
                    command = str(payload.get("command") or "").strip().lower()
                    if not command:
                        self._send_json(400, {"detail": "Command is required."})
                        return
                    permissions = _jarvis_permissions()
                    matched = next((key for key in JARVIS_APP_COMMANDS if command == key or command.startswith(key + " ")), None)
                    if matched:
                        capability, _, label = JARVIS_APP_COMMANDS[matched]
                        if not permissions.get(capability, False):
                            _jarvis_audit("jarvis.plan", "DENIED", {"command": command, "reason": "permission disabled"})
                            self._send_json(200, {"ok": False, "handled": True, "requiresConfirmation": False, "message": f"{capability} permission is disabled."})
                            return
                        _jarvis_audit("jarvis.plan", "PLANNED", {"command": command, "capability": capability})
                        self._send_json(200, {"ok": True, "handled": True, "requiresConfirmation": False, "capability": capability, "message": f"Ready to open {label}.", "command": matched})
                        return

                    workspace_prefixes = ("open folder ", "open workspace ", "create task ", "create note ")
                    if command.startswith(workspace_prefixes):
                        if not permissions.get("workspace", False):
                            self._send_json(200, {"ok": False, "handled": True, "message": "Workspace permission is disabled."})
                            return
                        target = command
                        if command.startswith("open folder ") or command.startswith("open workspace "):
                            target = command.split(" ", 2)[-1]
                            safe = _safe_workspace_path(target)
                            if safe is None:
                                _jarvis_audit("workspace.open", "DENIED", {"target": target, "reason": "outside approved folder"})
                                self._send_json(200, {"ok": False, "handled": True, "message": "That folder is outside the approved workspace."})
                                return
                            self._send_json(200, {"ok": True, "handled": True, "requiresConfirmation": False, "capability": "workspace", "message": f"Workspace target resolved: {safe}", "command": command})
                            return

                    high_risk = ("erase ", "format ", "delete ", "flash firmware", "kill process", "disable security", "change account password")
                    if command.startswith(high_risk):
                        _jarvis_audit("jarvis.plan", "CONFIRMATION_REQUIRED", {"command": command})
                        token = hashlib.sha256((command + str(time.time()) + str(uuid.uuid4())).encode()).hexdigest()[:24]
                        JARVIS_PENDING[token] = {"command": command, "risk": "destructive_or_firmware", "createdAt": _now_iso()}
                        self._send_json(200, {"ok": True, "handled": True, "requiresConfirmation": True, "confirmationToken": token, "capability": "destructive", "message": "This action is restricted and requires explicit confirmation."})
                        return

                    self._send_json(200, {"ok": False, "handled": False, "requiresConfirmation": False, "message": "That command is not in the JARVIS allowlist."})
                    return

                if path == "/api/jarvis/workspace":
                    if not _jarvis_permissions().get("workspace", False):
                        self._send_json(403, {"detail": "Workspace automation permission is disabled."})
                        return
                    action = str(payload.get("action") or "").strip().lower()
                    raw_path = str(payload.get("path") or "").strip()
                    if action == "open-folder":
                        safe = _safe_workspace_path(raw_path or ".")
                        if safe is None or not safe.exists() or not safe.is_dir():
                            _jarvis_audit("workspace.open-folder", "DENIED", {"path": raw_path})
                            self._send_json(400, {"detail": "Path is outside the approved workspace or does not exist."})
                            return
                        os.startfile(str(safe))
                        _jarvis_audit("workspace.open-folder", "SUCCESS", {"path": str(safe)})
                        self._send_json(200, {"ok": True, "message": f"Opened workspace folder: {safe}"})
                        return
                    if action == "create-file":
                        rel = str(payload.get("name") or "").strip()
                        content = str(payload.get("content") or "").strip()
                        if not rel or Path(rel).name != rel:
                            self._send_json(400, {"detail": "File name must be a single name without a path."})
                            return
                        safe = _safe_workspace_path(rel)
                        if safe is None:
                            self._send_json(400, {"detail": "File is outside the approved workspace."})
                            return
                        safe.write_text(content + ("\n" if content else ""), encoding="utf-8")
                        _jarvis_audit("workspace.create-file", "SUCCESS", {"path": str(safe)})
                        self._send_json(200, {"ok": True, "message": f"Created workspace file: {safe}"})
                        return
                    self._send_json(400, {"detail": "Unsupported workspace action."})
                    return

                if path == "/api/jarvis/confirm":
                    token = str(payload.get("token") or "").strip()
                    confirmed = bool(payload.get("confirmed", False))
                    with JARVIS_PENDING_LOCK:
                        pending = JARVIS_PENDING.pop(token, None)
                    if not pending:
                        self._send_json(404, {"detail": "Confirmation request expired or not found."})
                        return
                    if not confirmed:
                        _jarvis_audit("jarvis.confirmation", "DECLINED", {"command": pending["command"]})
                        self._send_json(200, {"ok": False, "message": "Action cancelled."})
                        return
                    permissions = _jarvis_permissions()
                    if not permissions.get("destructive", False) and not permissions.get("firmware", False):
                        _jarvis_audit("jarvis.confirmation", "DENIED", {"command": pending["command"], "reason": "restricted capability disabled"})
                        self._send_json(200, {"ok": False, "message": "Restricted capability is disabled in JARVIS permissions."})
                        return
                    _jarvis_audit("jarvis.confirmation", "BLOCKED", {"command": pending["command"], "reason": "vendor-specific or destructive execution disabled"})
                    self._send_json(200, {"ok": False, "handled": True, "message": "Execution blocked: destructive and firmware actions require a manufacturer-specific signed integration."})
                    return

                if path == "/api/system/voice-command":
                    command = str(payload.get("command") or "").strip().lower()
                    if not command:
                        self._send_json(400, {"detail": "Command is required."})
                        return

                    matched = next((key for key in JARVIS_APP_COMMANDS if command == key or command.startswith(key + " ")), None)
                    if matched:
                        capability, launch, label = JARVIS_APP_COMMANDS[matched]
                        permissions = _jarvis_permissions()
                        if not permissions.get(capability, False):
                            _jarvis_audit("system.voice-command", "DENIED", {"command": command, "capability": capability})
                            self._send_json(200, {"ok": False, "handled": True, "message": f"{capability} permission is disabled."})
                            return
                        if os.name != "nt":
                            self._send_json(200, {"ok": False, "handled": True, "message": "System launch commands are available only on Windows."})
                            return
                        try:
                            target = launch[0]
                            if (
                                target.startswith("ms-")
                                or target.startswith("http")
                                or target.startswith("windowsdefender:")
                                or target.startswith("microsoft.windows.")
                                or target.endswith(".msc")
                            ):
                                os.startfile(target)
                            else:
                                executable = shutil.which(target)
                                if not executable:
                                    raise FileNotFoundError(f"{target} is not available on this Windows system")
                                subprocess.Popen([executable])
                            _jarvis_audit("system.voice-command", "SUCCESS", {"command": command, "capability": capability, "target": label})
                            self._send_json(200, {"ok": True, "handled": True, "message": f"Opened {label}."})
                        except Exception as exc:
                            _jarvis_audit("system.voice-command", "FAILED", {"command": command, "error": str(exc)})
                            self._send_json(200, {"ok": False, "handled": True, "message": f"Could not open {label}: {exc}"})
                        return

                    safe_commands: Dict[str, Dict[str, Any]] = {
                        "open notepad": {"args": ["notepad.exe"], "label": "Notepad"},
                        "open calculator": {"args": ["calc.exe"], "label": "Calculator"},
                        "open settings": {"args": ["ms-settings:"], "shell": True, "label": "Windows Settings"},
                        "open task manager": {"args": ["taskmgr.exe"], "label": "Task Manager"},
                        "open file explorer": {"args": ["explorer.exe"], "label": "File Explorer"},
                        "open browser": {"args": ["start", "", "https://www.google.com"], "shell": True, "label": "Default browser"},
                        "open control panel": {"args": ["control.exe"], "label": "Control Panel"},
                        "open powershell": {"args": ["powershell.exe"], "label": "PowerShell"},
                        "open command prompt": {"args": ["cmd.exe"], "label": "Command Prompt"},
                        "open microsoft edge": {"args": ["msedge.exe"], "label": "Microsoft Edge"},
                        "open google chrome": {"args": ["chrome.exe"], "label": "Google Chrome"},
                        "open visual studio code": {"args": ["code.cmd"], "label": "Visual Studio Code"},
                        "open vscode": {"args": ["code.cmd"], "label": "Visual Studio Code"},
                        "open paint": {"args": ["mspaint.exe"], "label": "Paint"},
                        "open snipping tool": {"args": ["ms-screenclip:"], "shell": True, "label": "Snipping Tool"},
                        "open camera": {"args": ["microsoft.windows.camera:"], "shell": True, "label": "Windows Camera"},
                        "open on screen keyboard": {"args": ["osk.exe"], "label": "On-Screen Keyboard"},
                        "open device manager": {"args": ["devmgmt.msc"], "shell": True, "label": "Device Manager"},
                        "open sound settings": {"args": ["ms-settings:sound"], "shell": True, "label": "Sound Settings"},
                        "open network settings": {"args": ["ms-settings:network-wifi"], "shell": True, "label": "Network Settings"},
                        "open bluetooth settings": {"args": ["ms-settings:bluetooth"], "shell": True, "label": "Bluetooth Settings"},
                        "open date and time": {"args": ["ms-settings:dateandtime"], "shell": True, "label": "Date and Time Settings"},
                    }
                    action = next(
                        (value for key, value in safe_commands.items() if command == key or command.startswith(key + " ")),
                        None,
                    )
                    if action is None:
                        self._send_json(200, {"ok": False, "handled": False, "message": "That system command is not allowed."})
                        return
                    if os.name != "nt":
                        self._send_json(200, {"ok": False, "handled": True, "message": "System launch commands are available only on Windows."})
                        return
                    try:
                        args = list(action["args"])
                        uri = args[0]
                        if action.get("shell") and (
                            uri.startswith("ms-")
                            or uri.startswith("http:")
                            or uri.startswith("https:")
                        ):
                            os.startfile(uri)
                        elif action.get("shell") and uri == "start":
                            os.startfile(args[-1])
                        elif action.get("shell"):
                            subprocess.Popen(["cmd.exe", "/d", "/c", *args], shell=False)
                        else:
                            executable = shutil.which(args[0])
                            if executable:
                                subprocess.Popen([executable])
                            else:
                                raise FileNotFoundError(f"{args[0]} is not available on this Windows system")
                        self._send_json(200, {"ok": True, "handled": True, "message": f"Opened {action['label']}."})
                    except Exception as exc:
                        self._send_json(200, {"ok": False, "handled": True, "message": f"Could not open {action['label']}: {exc}"})
                    return

                if path == "/api/chat":
                    msg_text = (payload.get("message") or "").strip()
                    if not msg_text:
                        self._send_json(400, {"detail": "Message is required."})
                        return
                    now = _now_iso()
                    conv_id = payload.get("conversationId") or ""
                    if not conv_id:
                        conv_id = str(uuid.uuid4())
                        conn.execute("INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)", (conv_id, msg_text[:60], now, now))
                    else:
                        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id))
                    hist = conn.execute(
                        "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY created_at DESC LIMIT 6",
                        (conv_id,),
                    ).fetchall()
                    context_text = "\n".join(f"{r['role']}: {r['content']}" for r in reversed(hist))
                    conn.execute(
                        "INSERT INTO messages (id, conversation_id, role, content, created_at) VALUES (?, ?, 'user', ?, ?)",
                        (str(uuid.uuid4()), conv_id, msg_text, now),
                    )
                    conn.commit()

                    mode = payload.get("mode") or "trustrag"
                    if mode == "direct_chat":
                        cfg = _get_or_create_model_config(conn)
                        provider_name = (payload.get("provider") or cfg["active_provider"]).lower()
                        llm = _StdlibHttpLLM(provider_name, cfg)
                        prompt = f"Conversation history:\n{context_text}\n\nUser: {msg_text}" if context_text else msg_text
                        try:
                            if provider_name == "ollama" and not _ollama_is_available(cfg["ollama_base_url"]):
                                raise ProviderUnavailableError("Ollama is not running.")
                            gen = llm.generate(
                                prompt,
                                "You are a helpful AI research assistant. Respond in clear plain text. Do not use Markdown symbols, headings, tables, asterisks, hashes, horizontal rules, or emojis. Use short paragraphs and simple numbered or bulleted lists only when useful.",
                                model=payload.get("model"),
                            )
                        except ProviderUnavailableError:
                            fallback_text = _build_direct_chat_fallback(msg_text)
                            gen = LLMResponse(
                                text=fallback_text,
                                provider="extractive-fallback",
                                model="no-llm-provider",
                            )
                            gen.mode = "EXTRACTIVE_FALLBACK"
                        conn.execute(
                            "INSERT INTO messages (id, conversation_id, role, content, model, provider, metadata_json, created_at) VALUES (?, ?, 'assistant', ?, ?, ?, '{}', ?)",
                            (str(uuid.uuid4()), conv_id, gen.text, gen.model, gen.provider, _now_iso()),
                        )
                        conn.commit()
                        self._send_json(200, {"conversationId": conv_id, "mode": "direct_chat", "finalAnswer": gen.text, "provider": gen.provider, "model": gen.model, "generationMode": getattr(gen, "mode", "LLM"), "groundingLinks": []})
                        return

                    ctrl, _ = _build_controller(conn, provider_name=payload.get("provider"))
                    run = ctrl.run(msg_text, model=payload.get("model"), adaptive=bool(payload.get("adaptiveEnabled", True)), context=context_text)
                    persisted = _persist_pipeline_result(conn, run, model_arg=payload.get("model"))
                    conn.execute(
                        "INSERT INTO messages (id, conversation_id, role, content, model, provider, answer_id, metadata_json, created_at) VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?, ?)",
                        (
                            str(uuid.uuid4()),
                            conv_id,
                            persisted["finalAnswer"],
                            persisted["model"],
                            persisted["provider"],
                            persisted["answerId"],
                            json.dumps({"status": persisted["status"], "confidence": persisted["confidence"], "citations": persisted["citations"], "groundingLinks": []}),
                            _now_iso(),
                        ),
                    )
                    conn.commit()
                    self._send_json(200, {"conversationId": conv_id, "mode": "trustrag", **persisted})
                    return

                if path == "/api/evaluation/datasets/validate":
                    res = validate_official_dataset(
                        payload.get("payload"),
                        dataset_type=payload.get("datasetType", "hotpotqa"),
                        dataset_name=payload.get("datasetName"),
                        dataset_version=payload.get("datasetVersion"),
                        dataset_license=payload.get("datasetLicense"),
                        dataset_split=payload.get("datasetSplit"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/evaluation/datasets/import":
                    res = import_official_dataset(
                        payload.get("payload"),
                        dataset_type=payload.get("datasetType", "hotpotqa"),
                        dataset_name=payload.get("datasetName", "official_benchmark"),
                        dataset_version=payload.get("datasetVersion", "1.0"),
                        dataset_license=payload.get("datasetLicense", "CC BY-SA 4.0"),
                        dataset_split=payload.get("datasetSplit", "dev"),
                    )
                    self._send_json(201, res)
                    return

                if path in ("/api/evaluation/run", "/api/evaluation/ablation"):
                    is_ablation = path.endswith("/ablation")
                    cfg = _get_or_create_model_config(conn)
                    if conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0:
                        _ingest_sample_corpus(conn)
                    ds_key = payload.get("datasetName") or payload.get("dataset_name") or "synthetic_trustrag_sanity"
                    ds_meta = _resolve_dataset(ds_key)
                    sample_size = int(payload.get("sampleSize") or payload.get("sample_size") or (6 if is_ablation else 4))
                    top_k = int(payload.get("topK") or payload.get("top_k") or cfg["final_top_k"])
                    max_iter = int(payload.get("maxIterations") or payload.get("max_iterations") or cfg["max_correction_iterations"])
                    num_runs = max(1, min(10, int(payload.get("numRuns") or payload.get("num_runs") or (2 if is_ablation else 1))))
                    seed = int(payload.get("randomSeed") if payload.get("randomSeed") is not None else (payload.get("random_seed") if payload.get("random_seed") is not None else 42))

                    samples = ds_meta["loader"](ds_meta["path"], limit=max(1, sample_size))
                    if not samples:
                        self._send_json(400, {"detail": f"Dataset '{ds_key}' contains no usable records."})
                        return

                    ctrl, _ = _build_controller(conn)
                    ctrl.max_iterations = max_iter
                    exp_id = str(uuid.uuid4())
                    now = _now_iso()

                    if is_ablation:
                        study_out = AblationStudyRunner(ctrl).run_study(samples, top_k=top_k, num_runs=num_runs, seed=seed)
                        variants_out = study_out["variants"]
                        comparisons = study_out["statistical_comparisons"]
                        mode_name = "ablation"
                    else:
                        mode_name = payload.get("mode", "compare")
                        runner = BenchmarkRunner(ctrl)
                        flags = [False, True] if mode_name == "compare" else [mode_name == "trustrag"]
                        variants_out = [
                            runner.evaluate_repeated(samples, adaptive=f, top_k=top_k, num_runs=num_runs, seed=seed)
                            for f in flags
                        ]
                        comparisons = []
                        if len(variants_out) == 2:
                            b, t = variants_out[0], variants_out[1]
                            comparisons.append(
                                compare_paired_variants(
                                    "baseline_rag",
                                    "trustrag",
                                    [float(d.get("faithfulness", 0.0)) for d in b.get("details", [])],
                                    [float(d.get("faithfulness", 0.0)) for d in t.get("details", [])],
                                    binary_a=[float(d.get("faithfulness", 0.0)) >= 0.7 for d in b.get("details", [])],
                                    binary_b=[float(d.get("faithfulness", 0.0)) >= 0.7 for d in t.get("details", [])],
                                    metric_name="answer_faithfulness",
                                )
                            )

                    emb = _get_embedding_service()
                    nli = _get_nli_verifier()
                    runtime_modes = {"embedding_mode": emb.last_mode, "verification_mode": nli.last_mode, "device": emb.device}
                    model_snapshot = {
                        "provider": cfg["active_provider"],
                        "embeddingModel": cfg["embedding_model"],
                        "verifierModel": cfg["verifier_model"],
                        "fusionMethod": cfg["fusion_method"],
                        "supportThreshold": cfg["support_threshold"],
                        "contradictionThreshold": cfg["contradiction_threshold"],
                        "minClaimSupportRatio": cfg["min_claim_support_ratio"],
                        "isOfficialDataset": bool(ds_meta.get("isOfficial", False)),
                        "repeatedRuns": num_runs,
                        "randomSeed": seed,
                    }
                    repro = build_reproducibility_report(
                        experiment_id=exp_id,
                        experiment_name=payload.get("name", "TrustRAG Experiment"),
                        dataset_meta={
                            "dataset_id": ds_key,
                            "dataset_source": ds_meta.get("datasetSource", "synthetic_sanity"),
                            "dataset_version": ds_meta.get("datasetVersion", "1.0"),
                            "dataset_license": ds_meta.get("licenseNote", "Internal MIT"),
                            "dataset_split": ds_meta.get("datasetSplit", "sanity"),
                            "isOfficial": bool(ds_meta.get("isOfficial", False)),
                            "sample_count": len(samples),
                        },
                        model_config=model_snapshot,
                        seed=seed,
                        num_runs=num_runs,
                        runtime_modes=runtime_modes,
                        statistical_comparisons=comparisons,
                    )
                    conn.execute(
                        """
                        INSERT INTO evaluation_experiments
                        (id, name, dataset_name, dataset_source, dataset_version, dataset_license, dataset_split, mode, sample_size, repeated_runs, random_seed, ablation_study, top_k, chunk_size, verification_threshold, max_iterations, config_json, statistical_analysis_json, reproducibility_json, status, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?)
                        """,
                        (
                            exp_id,
                            payload.get("name", "TrustRAG Experiment"),
                            ds_key,
                            ds_meta.get("datasetSource", "synthetic_sanity"),
                            ds_meta.get("datasetVersion", "1.0"),
                            ds_meta.get("licenseNote", "Internal MIT"),
                            ds_meta.get("datasetSplit", "sanity"),
                            mode_name,
                            len(samples),
                            num_runs,
                            seed,
                            1 if is_ablation else 0,
                            top_k,
                            int(cfg["chunk_size"]),
                            float(cfg["support_threshold"]),
                            max_iter,
                            json.dumps(model_snapshot),
                            json.dumps({"comparisons": comparisons}),
                            json.dumps(repro),
                            now,
                        ),
                    )
                    for m in variants_out:
                        conn.execute(
                            """
                            INSERT INTO evaluation_metrics
                            (id, experiment_id, system_variant, precision_at_k, recall_at_k, mrr, ndcg, answer_faithfulness, claim_support_rate, unsupported_claim_rate, contradiction_rate, answer_relevance, abstention_rate, correction_success_rate, avg_response_time_ms, is_ground_truth_based, num_runs, std_faithfulness, std_support_rate, ci_95_faithfulness, ci_95_support_rate, ablation_config_json, raw_runs_json, heuristic_metrics_json, details_json, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                str(uuid.uuid4()),
                                exp_id,
                                m["variant"],
                                m["precision_at_k"],
                                m["recall_at_k"],
                                m["mrr"],
                                m["ndcg"],
                                m["answer_faithfulness"],
                                m["claim_support_rate"],
                                m["unsupported_claim_rate"],
                                m["contradiction_rate"],
                                m["answer_relevance"],
                                m["abstention_rate"],
                                m["correction_success_rate"],
                                m["avg_response_time_ms"],
                                1 if m["is_ground_truth_based"] else 0,
                                m.get("num_runs", num_runs),
                                m.get("std_faithfulness", 0.0),
                                m.get("std_support_rate", 0.0),
                                m.get("ci_95_faithfulness", 0.0),
                                m.get("ci_95_support_rate", 0.0),
                                json.dumps(m.get("ablation_config", {})),
                                json.dumps(m.get("raw_runs", [])),
                                json.dumps(m.get("heuristic_metrics", {})),
                                json.dumps(m.get("details", [])),
                                now,
                            ),
                        )
                    conn.commit()
                    if is_ablation:
                        self._send_json(201, {"experimentId": exp_id, "experiment_id": exp_id, "variantsCount": len(variants_out), "statisticalComparisons": comparisons})
                    else:
                        self._send_json(201, {"experimentId": exp_id, "experiment_id": exp_id})
                    return

                if path == "/api/evaluation/human":
                    exp_id = payload.get("experimentId", "")
                    if not conn.execute("SELECT id FROM evaluation_experiments WHERE id = ?", (exp_id,)).fetchone():
                        self._send_json(404, {"detail": "Experiment not found."})
                        return
                    rid = str(uuid.uuid4())
                    now = _now_iso()
                    conn.execute(
                        """
                        INSERT INTO human_evaluations
                        (id, experiment_id, sample_id, system_variant, annotator, faithfulness_score, relevance_score, hallucination_present, notes, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rid,
                            exp_id,
                            payload.get("sampleId", ""),
                            payload.get("systemVariant", "trustrag"),
                            (payload.get("annotator") or "researcher").strip() or "researcher",
                            float(payload.get("faithfulnessScore", 0.0)),
                            float(payload.get("relevanceScore", 0.0)),
                            1 if payload.get("hallucinationPresent") else 0,
                            (payload.get("notes") or "").strip(),
                            now,
                        ),
                    )
                    conn.commit()
                    self._send_json(201, {"annotation": {"id": rid, "experiment_id": exp_id, "created_at": now}})
                    return

                if path == "/api/settings/test-provider":
                    cfg = _get_or_create_model_config(conn)
                    pname = payload.get("provider", cfg["active_provider"])
                    t0 = datetime.now(timezone.utc)
                    llm = _StdlibHttpLLM(pname.lower(), cfg)
                    ok, msg = llm.test_connection()
                    ms = int((datetime.now(timezone.utc) - t0).total_seconds() * 1000)
                    self._send_json(200, {"ok": ok, "provider": pname, "model": payload.get("model") or llm.default_model, "latencyMs": ms, "message": msg})
                    return

            self._send_json(404, {"detail": f"Unknown POST endpoint: {path}"})
        except Exception as exc:
            self._send_json(400, {"detail": str(exc)})

    def do_PUT(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if not self._check_auth(path):
            return
        if path != "/api/settings/models":
            self._send_json(404, {"detail": f"Unknown PUT endpoint: {path}"})
            return
        try:
            payload = self._read_json()
            int_fields = {"semantic_top_k", "bm25_top_k", "final_top_k", "chunk_size", "chunk_overlap", "max_correction_iterations", "max_retrieval_attempts"}
            float_fields = {"semantic_weight", "bm25_weight", "support_threshold", "contradiction_threshold", "min_claim_support_ratio"}
            str_fields = {"active_provider", "gemini_model", "groq_model", "ollama_base_url", "ollama_model", "huggingface_model", "embedding_model", "verifier_model", "fusion_method"}
            with _db_conn() as conn:
                cfg = _get_or_create_model_config(conn)
                updates: List[str] = []
                params: List[Any] = []
                for k, v in payload.items():
                    if v is None:
                        continue
                    if k in int_fields:
                        updates.append(f"{k} = ?")
                        params.append(int(v))
                    elif k in float_fields:
                        updates.append(f"{k} = ?")
                        params.append(float(v))
                    elif k in str_fields:
                        updates.append(f"{k} = ?")
                        params.append(str(v))
                if updates:
                    updates.append("updated_at = ?")
                    params.append(_now_iso())
                    params.append("default")
                    conn.execute(f"UPDATE model_configurations SET {', '.join(updates)} WHERE id = ?", tuple(params))
                    conn.commit()
                cfg = _get_or_create_model_config(conn)
            self._send_json(200, {"config": cfg})
        except Exception as exc:
            self._send_json(400, {"detail": str(exc)})

    def do_DELETE(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if not self._check_auth(path):
            return
        if path == "/api/jarvis/audit":
            JARVIS_AUDIT_PATH.write_text("", encoding="utf-8")
            with JARVIS_PENDING_LOCK:
                JARVIS_PENDING.clear()
            self._send_json(200, {"cleared": True})
            return
        if not path.startswith("/api/documents/"):
            self._send_json(404, {"detail": f"Unknown DELETE endpoint: {path}"})
            return
        doc_id = path.split("/")[-1]
        with _db_conn() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            conn.commit()
            if cur.rowcount == 0:
                self._send_json(404, {"detail": "Document not found."})
                return
            _build_hybrid_retriever(conn, persist=True)
        self._send_json(200, {"deleted": True, "id": doc_id})


def create_server(host: str = "127.0.0.1", port: int = 8001, db_path: Optional[Path] = None) -> ThreadingHTTPServer:
    global DB_PATH
    if db_path is not None:
        DB_PATH = Path(db_path)
    apply_sqlite_migrations(DB_PATH)
    return ThreadingHTTPServer((host, port), TrustRAGRequestHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="TrustRAG Python stdlib runtime bridge")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.getenv("FASTAPI_PORT", "8001")))
    args = parser.parse_args()
    srv = create_server(host=args.host, port=args.port)
    print(f"TrustRAG Python runtime listening on http://{args.host}:{args.port} (db={DB_PATH})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
