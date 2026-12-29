import React, { useEffect, useState } from "react";
import { Save, Activity, CheckCircle2, XCircle, HardDriveDownload, RefreshCw } from "lucide-react";
import { api } from "../lib/api";
import type { HealthStatus, ModelConfig } from "../lib/types";

export const SettingsView: React.FC = () => {
  const [config, setConfig] = useState<ModelConfig | null>(null);
  const [envStatus, setEnvStatus] = useState<{
    geminiConfigured: boolean;
    groqConfigured: boolean;
    huggingfaceConfigured: boolean;
    ollamaBaseUrl: string;
  } | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [backingUp, setBackingUp] = useState(false);
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<{
    ok: boolean;
    message: string;
    latencyMs: number;
  } | null>(null);
  const [jarvisStatus, setJarvisStatus] = useState<{
    approvedFolder: string;
    permissions: Record<string, boolean>;
    commands: string[];
    audit: Array<{ id: string; timestamp: string; action: string; status: string; details: Record<string, unknown> }>;
    pendingConfirmations: number;
    integrations: Array<{ id: string; vendor: string; package: string; capability: string; signed: boolean; registeredAt: string }>;
    protectedCapabilities: Record<string, { enabled: boolean; requires: string }>;
  } | null>(null);

  const [diagnosticsReport, setDiagnosticsReport] = useState("");
  const [runningDiagnostics, setRunningDiagnostics] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const load = async (attempt = 1) => {
      try {
        const [res, hRes, jarvisRes] = await Promise.all([
          api.getModelSettings(),
          api.getHealth().catch(() => null),
          api.getJarvisStatus().catch(() => null),
        ]);
        if (cancelled) return;
        setConfig(res.config);
        setEnvStatus(res.envStatus);
        setHealth(hRes);
        setJarvisStatus(jarvisRes);
        setLoadError(null);
      } catch (err) {
        if (cancelled) return;
        if (attempt < 3) {
          window.setTimeout(() => void load(attempt + 1), 800 * attempt);
          return;
        }
        setLoadError(err instanceof Error ? err.message : "Failed to load configuration.");
      }
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const refreshJarvisStatus = async () => {
    try {
      setJarvisStatus(await api.getJarvisStatus());
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Failed to refresh JARVIS status");
    }
  };

  useEffect(() => {
    if (!jarvisStatus) return;
    const interval = window.setInterval(() => {
      void refreshJarvisStatus();
    }, 3000);
    return () => window.clearInterval(interval);
  }, [Boolean(jarvisStatus)]);

  if (loadError) {
    return (
      <div className="p-5 rounded-lg border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/30 text-sm text-red-700 dark:text-red-300">
        {loadError}
      </div>
    );
  }

  if (!config) {
    return <div className="text-sm text-slate-500">Loading configuration...</div>;
  }

  const handleJarvisPermission = async (key: string, enabled: boolean) => {
    if (!jarvisStatus) return;
    const next = { ...jarvisStatus.permissions, [key]: enabled };
    setJarvisStatus({ ...jarvisStatus, permissions: next });
    try {
      const res = await api.saveJarvisPermissions(next);
      setJarvisStatus({ ...jarvisStatus, permissions: res.permissions });
      setStatusMsg("JARVIS permissions updated and audited.");
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Failed to update JARVIS permissions");
    }
  };

  const handleJarvisDiagnostics = async () => {
    setRunningDiagnostics(true);
    try {
      const result = await api.getJarvisDiagnostics();
      setDiagnosticsReport(result.ok ? result.report : result.message);
    } catch (err) {
      setDiagnosticsReport(err instanceof Error ? err.message : "Diagnostics failed.");
    } finally {
      setRunningDiagnostics(false);
    }
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setStatusMsg(null);
    try {
      const res = await api.saveModelSettings(config);
      setConfig(res.config);
      setStatusMsg("Configuration saved to SQLite.");
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Failed to save settings");
    } finally {
      setSaving(false);
    }
  };

  const handleBackup = async () => {
    setBackingUp(true);
    setStatusMsg(null);
    try {
      const res = await api.createBackup();
      setStatusMsg(`SQLite backup written to ${res.backupPath}`);
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Backup failed");
    } finally {
      setBackingUp(false);
    }
  };

  const handleTest = async (provider: string) => {
    setTesting(true);
    setTestResult(null);
    try {
      const model =
        provider === "gemini"
          ? config.gemini_model
          : provider === "groq"
          ? config.groq_model
          : provider === "ollama"
          ? config.ollama_model
          : config.huggingface_model;
      const res = await api.testProvider(provider, model);
      setTestResult(res);
    } catch (err) {
      setTestResult({
        ok: false,
        message: err instanceof Error ? err.message : "Connection test failed",
        latencyMs: 0,
      });
    } finally {
      setTesting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 dark:border-slate-800 pb-5">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
          Model & Pipeline Settings
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Configure LLM providers, retrieval fusion weights, chunking parameters, NLI verification thresholds, and adaptive correction limits. API credentials are managed strictly in backend environment variables.
        </p>
      </div>

      {/* Backend Provider Environment Readiness */}
      {envStatus && (
        <div className="p-4 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 grid grid-cols-1 md:grid-cols-4 gap-4 text-xs">
          <div>
            <div className="text-slate-500">Google Gemini Backend</div>
            <div className="mt-1 font-medium text-slate-900 dark:text-slate-100">
              {envStatus.geminiConfigured ? "Configured via environment" : "Not configured in environment"}
            </div>
          </div>
          <div>
            <div className="text-slate-500">Groq Backend</div>
            <div className="mt-1 font-medium text-slate-900 dark:text-slate-100">
              {envStatus.groqConfigured ? "GROQ_API_KEY detected" : "GROQ_API_KEY not set"}
            </div>
          </div>
          <div>
            <div className="text-slate-500">Hugging Face Inference</div>
            <div className="mt-1 font-medium text-slate-900 dark:text-slate-100">
              {envStatus.huggingfaceConfigured ? "HUGGINGFACE_API_TOKEN detected" : "Token not set"}
            </div>
          </div>
          <div>
            <div className="text-slate-500">Local Ollama Endpoint</div>
            <div className="mt-1 font-mono text-slate-800 dark:text-slate-200">
              {envStatus.ollamaBaseUrl}
            </div>
          </div>
        </div>
      )}

      {jarvisStatus && (
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
          <div className="xl:col-span-1 p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-4">
            <div>
              <h2 className="text-sm font-semibold">JARVIS Capability Permissions</h2>
              <p className="mt-1 text-xs text-slate-500">
                Approved workspace: <span className="font-mono break-all">{jarvisStatus.approvedFolder}</span>
              </p>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {Object.entries(jarvisStatus.permissions).map(([key, enabled]) => (
                <label key={key} className="flex items-center justify-between gap-3 rounded-md border border-slate-200 dark:border-slate-800 px-3 py-2 text-xs">
                  <span className="capitalize">{key.replace(/_/g, " ")}</span>
                  <input
                    type="checkbox"
                    checked={enabled}
                    disabled={key === "firmware" || key === "kernel" || key === "destructive"}
                    onChange={(event) => void handleJarvisPermission(key, event.target.checked)}
                  />
                </label>
              ))}
            </div>
            <div className="rounded-md border border-emerald-200 dark:border-emerald-900 bg-emerald-50 dark:bg-emerald-950/20 p-3 text-[11px] text-emerald-800 dark:text-emerald-300">
              Safe automation is active for apps, settings, approved workspace files, official updates, camera, and read-only diagnostics.
            </div>
            <div className="space-y-2 rounded-md border border-slate-200 dark:border-slate-800 p-3">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <div className="text-xs font-semibold">Read-only hardware diagnostics</div>
                  <div className="text-[11px] text-slate-500">Collect Windows system information without changing hardware.</div>
                </div>
                <button
                  type="button"
                  onClick={() => void handleJarvisDiagnostics()}
                  disabled={runningDiagnostics}
                  className="shrink-0 rounded-md border border-slate-300 dark:border-slate-700 px-2 py-1 text-xs"
                >
                  {runningDiagnostics ? "Collecting..." : "Collect"}
                </button>
              </div>
              {diagnosticsReport && (
                <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded bg-slate-50 dark:bg-slate-950 p-2 font-mono text-[10px]">{diagnosticsReport}</pre>
              )}
            </div>
            <div className="space-y-2 rounded-md border border-slate-200 dark:border-slate-800 p-3">
              <div className="text-xs font-semibold">Protected manufacturer integrations</div>
              {Object.entries(jarvisStatus.protectedCapabilities).map(([key, capability]) => (
                <div key={key} className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="capitalize">{key}</span>
                  <span className="text-right text-slate-500">{capability.requires}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="xl:col-span-2 p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold">JARVIS Automation Audit</h2>
              <div className="flex items-center gap-2">
                <span className="text-xs text-slate-500">{jarvisStatus.pendingConfirmations} pending confirmations</span>
                {jarvisStatus.audit.length > 0 && (
                  <button
                    type="button"
                    onClick={async () => {
                      try {
                        await api.clearJarvisAudit();
                        setJarvisStatus(await api.getJarvisStatus());
                        setStatusMsg("JARVIS audit cleared.");
                      } catch (err) {
                        setStatusMsg(err instanceof Error ? err.message : "Failed to clear JARVIS audit");
                      }
                    }}
                    className="rounded-md border border-slate-300 dark:border-slate-700 px-2 py-1 text-xs"
                  >
                    Clear Display
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => void refreshJarvisStatus()}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-300 dark:border-slate-700 px-2 py-1 text-xs"
                >
                  <RefreshCw className="h-3 w-3" />
                  Refresh
                </button>
              </div>
            </div>
            <div className="mt-3 max-h-56 overflow-y-auto space-y-2">
              {jarvisStatus.audit.length === 0 ? (
                <div className="text-xs text-slate-500">No automation actions recorded.</div>
              ) : jarvisStatus.audit.map((row) => (
                <div key={row.id} className="flex items-start justify-between gap-3 rounded-md bg-slate-50 dark:bg-slate-950 px-3 py-2 text-xs">
                  <div className="min-w-0">
                    <div className="font-mono text-slate-700 dark:text-slate-300">{row.action}</div>
                    <div className="truncate text-slate-500">
                      {typeof row.details.command === "string"
                        ? `Command: ${row.details.command}`
                        : typeof row.details.target === "string"
                        ? `Target: ${row.details.target}`
                        : typeof row.details.reason === "string"
                        ? `Reason: ${row.details.reason}`
                        : "JARVIS engine event"}
                    </div>
                    {row.timestamp && (
                      <div className="mt-0.5 font-mono text-[10px] text-slate-400">
                        {new Date(row.timestamp).toLocaleString()}
                      </div>
                    )}
                  </div>
                  <div className={`shrink-0 rounded px-1.5 py-0.5 font-mono ${
                    row.status === "SUCCESS" || row.status === "PLANNED"
                      ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300"
                      : row.status === "DECLINED" || row.status === "DENIED" || row.status === "BLOCKED"
                      ? "bg-red-100 text-red-700 dark:bg-red-950 dark:text-red-300"
                      : "bg-amber-100 text-amber-700 dark:bg-amber-950 dark:text-amber-300"
                  }`}>
                    {row.status === "DECLINED"
                      ? "CONFIRMATION DECLINED"
                      : row.status === "CONFIRMATION_REQUIRED"
                      ? "CONFIRMATION REQUIRED"
                      : row.status}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      <form onSubmit={handleSave} className="space-y-6">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Provider & Model Config */}
          <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-4">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              LLM Provider & Models
            </h2>
            <div>
              <label className="block text-xs text-slate-500 mb-1">Active LLM Provider</label>
              <select
                value={config.active_provider}
                onChange={(e) => setConfig({ ...config, active_provider: e.target.value })}
                className="w-full px-3 py-2 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              >
                <option value="gemini">Google Gemini</option>
                <option value="groq">Groq API</option>
                <option value="ollama">Ollama (Local CPU/GPU)</option>
                <option value="huggingface">Hugging Face Inference</option>
              </select>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-slate-500 mb-1">Gemini Model</label>
                <select
                  value={config.gemini_model}
                  onChange={(e) => setConfig({ ...config, gemini_model: e.target.value })}
                  className="w-full px-3 py-2 text-xs font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                >
                  <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-500 mb-1">Groq Model</label>
                <input
                  type="text"
                  value={config.groq_model}
                  onChange={(e) => setConfig({ ...config, groq_model: e.target.value })}
                  className="w-full px-3 py-2 text-xs font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-500 mb-1">Ollama Base URL</label>
                <input
                  type="text"
                  value={config.ollama_base_url}
                  onChange={(e) => setConfig({ ...config, ollama_base_url: e.target.value })}
                  className="w-full px-3 py-2 text-xs font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-500 mb-1">Ollama Model</label>
                <input
                  type="text"
                  value={config.ollama_model}
                  onChange={(e) => setConfig({ ...config, ollama_model: e.target.value })}
                  className="w-full px-3 py-2 text-xs font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-500 mb-1">Embedding Model</label>
                <input
                  type="text"
                  value={config.embedding_model}
                  onChange={(e) => setConfig({ ...config, embedding_model: e.target.value })}
                  className="w-full px-3 py-2 text-xs font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-500 mb-1">NLI Verifier Model</label>
                <input
                  type="text"
                  value={config.verifier_model}
                  onChange={(e) => setConfig({ ...config, verifier_model: e.target.value })}
                  className="w-full px-3 py-2 text-xs font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
            </div>

            <div className="pt-2 flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={testing}
                onClick={() => handleTest(config.active_provider)}
                className="inline-flex items-center gap-2 px-3 py-2 text-xs font-medium rounded-md border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 cursor-pointer"
              >
                <Activity className="w-3.5 h-3.5" />
                {testing ? "Testing..." : `Test ${config.active_provider} Connection`}
              </button>
              {testResult && (
                <span
                  className={`inline-flex items-center gap-1.5 text-xs ${
                    testResult.ok ? "text-emerald-600" : "text-red-600"
                  }`}
                >
                  {testResult.ok ? <CheckCircle2 className="w-3.5 h-3.5" /> : <XCircle className="w-3.5 h-3.5" />}
                  {testResult.message} ({testResult.latencyMs}ms)
                </span>
              )}
            </div>
          </div>

          {/* Retrieval & Correction Thresholds */}
          <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-4">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Retrieval, Verification & Correction Thresholds
            </h2>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
              <div>
                <label className="block text-slate-500 mb-1">Semantic Top-K</label>
                <input
                  type="number"
                  value={config.semantic_top_k}
                  onChange={(e) => setConfig({ ...config, semantic_top_k: Number(e.target.value) })}
                  className="w-full px-3 py-2 font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">BM25 Top-K</label>
                <input
                  type="number"
                  value={config.bm25_top_k}
                  onChange={(e) => setConfig({ ...config, bm25_top_k: Number(e.target.value) })}
                  className="w-full px-3 py-2 font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Final Top-K</label>
                <input
                  type="number"
                  value={config.final_top_k}
                  onChange={(e) => setConfig({ ...config, final_top_k: Number(e.target.value) })}
                  className="w-full px-3 py-2 font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Fusion Method</label>
                <select
                  value={config.fusion_method}
                  onChange={(e) => setConfig({ ...config, fusion_method: e.target.value })}
                  className="w-full px-3 py-2 font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                >
                  <option value="rrf">RRF</option>
                  <option value="weighted">Weighted</option>
                </select>
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Support Threshold</label>
                <input
                  type="number"
                  step="0.05"
                  min={0.1}
                  max={0.99}
                  value={config.support_threshold}
                  onChange={(e) => setConfig({ ...config, support_threshold: Number(e.target.value) })}
                  className="w-full px-3 py-2 font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Min Claim Ratio</label>
                <input
                  type="number"
                  step="0.05"
                  min={0.1}
                  max={1}
                  value={config.min_claim_support_ratio}
                  onChange={(e) =>
                    setConfig({ ...config, min_claim_support_ratio: Number(e.target.value) })
                  }
                  className="w-full px-3 py-2 font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Max Iterations</label>
                <input
                  type="number"
                  min={1}
                  max={5}
                  value={config.max_correction_iterations}
                  onChange={(e) =>
                    setConfig({ ...config, max_correction_iterations: Number(e.target.value) })
                  }
                  className="w-full px-3 py-2 font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Max Retrievals</label>
                <input
                  type="number"
                  min={1}
                  max={6}
                  value={config.max_retrieval_attempts}
                  onChange={(e) =>
                    setConfig({ ...config, max_retrieval_attempts: Number(e.target.value) })
                  }
                  className="w-full px-3 py-2 font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-4">
          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center gap-2 px-5 py-2.5 text-xs font-medium rounded-lg bg-blue-600 text-white hover:bg-blue-700 cursor-pointer"
          >
            <Save className="w-3.5 h-3.5" />
            {saving ? "Saving..." : "Save Configuration"}
          </button>
          <button
            type="button"
            disabled={backingUp}
            onClick={handleBackup}
            className="inline-flex items-center gap-2 px-4 py-2.5 text-xs font-medium rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 cursor-pointer"
          >
            <HardDriveDownload className="w-3.5 h-3.5" />
            {backingUp ? "Backing up..." : "Create SQLite Backup"}
          </button>
          {health && (
            <span className="text-xs font-mono text-slate-500">
              Runtime: {health.device || "cpu"} · Embedding: {health.embeddingMode || "—"} · NLI: {health.verificationMode || "—"}
            </span>
          )}
          {statusMsg && <span className="text-xs text-emerald-600 dark:text-emerald-400">{statusMsg}</span>}
        </div>
      </form>
    </div>
  );
};
