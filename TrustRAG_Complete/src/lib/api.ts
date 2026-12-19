import type {
  DashboardData,
  DatasetInfo,
  DatasetValidationResult,
  DocumentChunkItem,
  DocumentItem,
  EvaluationMetricRow,
  ExperimentRow,
  HealthStatus,
  HumanEvaluationAnnotation,
  HumanEvaluationSummary,
  ModelConfig,
  PaperPackageResponse,
  QueryAnalysis,
  RetrievalHit,
  StatisticalComparison,
  TrustRAGRunResult,
  VerificationReport,
} from "./types";

const API_BASE = ((import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE_URL || "").replace(/\/$/, "");

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const fullUrl = url.startsWith("http") ? url : `${API_BASE}${url}`;
  try {
    const res = await fetch(fullUrl, init);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = typeof data?.detail === "string" ? data.detail : undefined;
      throw new Error(data?.error || detail || `Request failed (${res.status})`);
    }
    return data as T;
  } catch (err) {
    if (err instanceof TypeError) {
      throw new Error(`Cannot reach the TrustRAG backend at ${location.origin}. Restart the app or check that port 8001 is running.`);
    }
    throw err;
  }
}

export function exportExperimentUrl(experimentId: string, format: "csv" | "json"): string {
  return `${API_BASE}/api/evaluation/experiments/${experimentId}/export?format=${format}`;
}

export function exportReproducibilityUrl(experimentId: string): string {
  return `${API_BASE}/api/evaluation/experiments/${experimentId}/reproducibility`;
}

export function exportAblationSvgUrl(experimentId: string): string {
  return `${API_BASE}/api/evaluation/experiments/${experimentId}/ablation-svg`;
}

export function exportPaperPackageUrl(format: "markdown" | "json", experimentId?: string): string {
  const q = experimentId ? `&experimentId=${encodeURIComponent(experimentId)}` : "";
  return `${API_BASE}/api/evaluation/paper-package?format=${format}${q}`;
}

export const api = {
  getDashboard: () => requestJson<DashboardData>("/api/dashboard"),
  getHealth: () => requestJson<HealthStatus>("/api/health"),
  createBackup: () =>
    requestJson<{ ok: boolean; backupPath: string }>("/api/system/backup", { method: "POST" }),

  listDocuments: (q = "") =>
    requestJson<{ documents: DocumentItem[] }>(
      `/api/documents${q ? `?q=${encodeURIComponent(q)}` : ""}`
    ),
  getDocument: (id: string) =>
    requestJson<{ document: DocumentItem & { raw_text: string }; chunks: DocumentChunkItem[] }>(
      `/api/documents/${id}`
    ),
  uploadDocument: async (file: File, chunkSize: number, chunkOverlap: number) => {
    const form = new FormData();
    form.append("file", file);
    form.append("chunkSize", String(chunkSize));
    form.append("chunkOverlap", String(chunkOverlap));
    return requestJson<{ document: DocumentItem }>("/api/documents/upload", {
      method: "POST",
      body: form,
    });
  },
  reprocessDocument: (id: string, chunkSize: number, chunkOverlap: number) =>
    requestJson<{ ok: boolean; chunkCount: number }>(`/api/documents/${id}/reprocess`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ chunkSize, chunkOverlap }),
    }),
  deleteDocument: (id: string) =>
    requestJson<{ deleted: boolean }>(`/api/documents/${id}`, { method: "DELETE" }),
  ingestSamples: () =>
    requestJson<{ insertedDocs: number; totalChunks: number }>("/api/documents/ingest-samples", {
      method: "POST",
    }),

  hybridSearch: (payload: {
    query: string;
    semanticTopK?: number;
    bm25TopK?: number;
    finalTopK?: number;
    fusionMethod?: "rrf" | "weighted";
    inlineMedia?: { data: string; mimeType: string };
  }) =>
    requestJson<{
      analysis: QueryAnalysis;
      query: string;
      semanticResults: RetrievalHit[];
      bm25Results: RetrievalHit[];
      hybridResults: RetrievalHit[];
      embeddingProvider: string;
      embeddingModel?: string;
      embeddingMode?: string;
      vectorDim?: number;
      retrievalLatencyMs?: number;
    }>("/api/retrieval/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  verifyAnswer: (payload: {
    answerText: string;
    query?: string;
    supportThreshold?: number;
    contradictionThreshold?: number;
  }) =>
    requestJson<{ report: VerificationReport; evidence: RetrievalHit[] }>(
      "/api/verification/verify",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    ),

  runQuery: (payload: {
    query: string;
    provider?: string;
    model?: string;
    useHighThinking?: boolean;
    useSearchGrounding?: boolean;
    adaptiveEnabled?: boolean;
  }) =>
    requestJson<TrustRAGRunResult>("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  listAnswers: () =>
    requestJson<{
      answers: Array<{
        id: string;
        query_text: string;
        status: string;
        confidence: number;
        provider: string;
        model: string;
        latency_ms: number;
        iterations_count: number;
        retrieval_attempts: number;
        created_at: string;
      }>;
    }>("/api/answers"),

  getCorrectionRun: (runId: string) =>
    requestJson<{
      answer: Record<string, unknown>;
      claims: Array<Record<string, unknown>>;
      iterations: Array<Record<string, unknown>>;
      retrievalResults: Array<Record<string, unknown>>;
      report: Record<string, unknown> | null;
    }>(`/api/correction/${runId}`),

  listConversations: () =>
    requestJson<{
      conversations: Array<{ id: string; title: string; created_at: string; updated_at: string }>;
    }>("/api/conversations"),
  getConversation: (id: string) =>
    requestJson<{
      conversation: { id: string; title: string };
      messages: Array<{
        id: string;
        role: string;
        content: string;
        model?: string;
        provider?: string;
        answer_id?: string;
        metadata_json?: string;
        created_at: string;
      }>;
    }>(`/api/conversations/${id}`),
  executeVoiceCommand: (command: string) =>
    requestJson<{ ok: boolean; handled: boolean; message: string }>("/api/system/voice-command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command }),
    }),
  getJarvisStatus: () =>
    requestJson<{
      approvedFolder: string;
      permissions: Record<string, boolean>;
      commands: string[];
      audit: Array<{ id: string; timestamp: string; action: string; status: string; details: Record<string, unknown> }>;
      pendingConfirmations: number;
      integrations: Array<{ id: string; vendor: string; package: string; capability: string; signed: boolean; registeredAt: string }>;
      protectedCapabilities: Record<string, { enabled: boolean; requires: string }>;
    }>("/api/jarvis/status"),
  saveJarvisPermissions: (permissions: Record<string, boolean>) =>
    requestJson<{ permissions: Record<string, boolean> }>("/api/jarvis/permissions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(permissions),
    }),
  planJarvisCommand: (command: string) =>
    requestJson<{
      ok: boolean;
      handled: boolean;
      requiresConfirmation: boolean;
      confirmationToken?: string;
      capability?: string;
      message: string;
    }>("/api/jarvis/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command }),
    }),
  confirmJarvisCommand: (token: string, confirmed: boolean) =>
    requestJson<{ ok: boolean; message: string }>("/api/jarvis/confirm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token, confirmed }),
    }),
  jarvisWorkspace: (action: "open-folder" | "create-file", path?: string, name?: string, content?: string) =>
    requestJson<{ ok: boolean; message: string }>("/api/jarvis/workspace", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, path, name, content }),
    }),
  clearJarvisAudit: () =>
    requestJson<{ cleared: boolean }>("/api/jarvis/audit", {
      method: "DELETE",
    }),
  getJarvisDiagnostics: () =>
    requestJson<{ ok: boolean; message: string; report: string }>("/api/jarvis/diagnostics"),

  sendChat: (payload: {
    message: string;
    conversationId?: string;
    mode?: "trustrag" | "direct_chat";
    provider?: string;
    model?: string;
    useHighThinking?: boolean;
    useSearchGrounding?: boolean;
    adaptiveEnabled?: boolean;
  }) =>
    requestJson<TrustRAGRunResult & { conversationId: string; mode: string }>("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  analyzeMultimodal: async (file: File, prompt: string, preferVisionPro = false) => {
    const form = new FormData();
    form.append("file", file);
    form.append("prompt", prompt);
    form.append("preferVisionPro", String(preferVisionPro));
    return requestJson<{
      model: string;
      mimeType: string;
      filename: string;
      analysis: string;
    }>("/api/multimodal/analyze", {
      method: "POST",
      body: form,
    });
  },

  startDeepResearch: (topic: string) =>
    requestJson<{ interactionId: string; status: string }>("/api/research/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic }),
    }),
  pollDeepResearch: (interactionId: string) =>
    requestJson<{
      interactionId: string;
      status: string;
      thoughts: string[];
      output: string;
    }>(`/api/research/${interactionId}`),

  listDatasets: () => requestJson<{ datasets: DatasetInfo[] }>("/api/evaluation/datasets"),
  validateDataset: (payload: {
    datasetType: string;
    datasetName?: string;
    datasetVersion?: string;
    datasetLicense?: string;
    datasetSplit?: string;
    payload: unknown;
  }) =>
    requestJson<DatasetValidationResult>("/api/evaluation/datasets/validate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  importDataset: (payload: {
    datasetType: string;
    datasetName: string;
    datasetVersion: string;
    datasetLicense: string;
    datasetSplit: string;
    payload: unknown;
  }) =>
    requestJson<{
      datasetId: string;
      recordCount: number;
      groundTruthCoverage: number;
      warnings: string[];
    }>("/api/evaluation/datasets/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  runEvaluation: (payload: {
    name: string;
    datasetName: string;
    mode: "compare" | "baseline" | "trustrag";
    sampleSize: number;
    topK: number;
    maxIterations: number;
    numRuns?: number;
    randomSeed?: number;
  }) =>
    requestJson<{ experimentId: string }>("/api/evaluation/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  runAblation: (payload: {
    name: string;
    datasetName: string;
    sampleSize: number;
    topK: number;
    maxIterations: number;
    numRuns?: number;
    randomSeed?: number;
  }) =>
    requestJson<{
      experimentId: string;
      variantsCount: number;
      statisticalComparisons: StatisticalComparison[];
    }>("/api/evaluation/ablation", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getPaperPackage: (experimentId?: string) =>
    requestJson<PaperPackageResponse>(
      `/api/evaluation/paper-package?format=json${experimentId ? `&experimentId=${encodeURIComponent(experimentId)}` : ""}`
    ),
  listExperiments: () =>
    requestJson<{ experiments: ExperimentRow[]; metrics: EvaluationMetricRow[] }>(
      "/api/evaluation/experiments"
    ),
  submitHumanEvaluation: (payload: {
    experimentId: string;
    sampleId: string;
    systemVariant: string;
    annotator: string;
    faithfulnessScore: number;
    relevanceScore: number;
    hallucinationPresent: boolean;
    notes: string;
  }) =>
    requestJson<{ annotation: HumanEvaluationAnnotation }>("/api/evaluation/human", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getHumanEvaluations: (experimentId: string) =>
    requestJson<HumanEvaluationSummary>(`/api/evaluation/experiments/${experimentId}/human`),

  getModelSettings: () =>
    requestJson<{
      config: ModelConfig;
      envStatus: {
        geminiConfigured: boolean;
        groqConfigured: boolean;
        huggingfaceConfigured: boolean;
        ollamaBaseUrl: string;
      };
    }>("/api/settings/models"),
  saveModelSettings: (config: Partial<ModelConfig>) =>
    requestJson<{ config: ModelConfig }>("/api/settings/models", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config),
    }),
  testProvider: (provider: string, model?: string) =>
    requestJson<{
      ok: boolean;
      provider: string;
      model: string;
      latencyMs: number;
      message: string;
    }>("/api/settings/test-provider", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider, model }),
    }),
};
