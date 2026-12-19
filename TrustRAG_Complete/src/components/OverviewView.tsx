import React, { useEffect, useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  LineChart,
  Line,
  Legend,
} from "recharts";
import { ArrowRight, Database, FlaskConical, RefreshCw } from "lucide-react";
import { api } from "../lib/api";
import type { DashboardData, HealthStatus, NavSection, StatisticalComparison } from "../lib/types";

interface OverviewViewProps {
  onNavigate: (section: NavSection) => void;
}

const VARIANT_SHORT_LABELS: Record<string, string> = {
  semantic_rag: "Semantic",
  bm25_rag: "BM25",
  hybrid_rag: "Hybrid",
  hybrid_nli_rag: "Hybrid+NLI",
  hybrid_nli_adaptive_rag: "Hybrid+NLI+Ret",
  full_trustrag: "Full TrustRAG",
};

function parseComparisons(rawJson?: string): StatisticalComparison[] {
  if (!rawJson) return [];
  try {
    const parsed = JSON.parse(rawJson);
    return Array.isArray(parsed?.comparisons) ? parsed.comparisons : [];
  } catch {
    return [];
  }
}

export const OverviewView: React.FC<OverviewViewProps> = ({ onNavigate }) => {
  const [data, setData] = useState<DashboardData | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [seeding, setSeeding] = useState(false);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const [res, healthRes] = await Promise.all([
        api.getDashboard(),
        api.getHealth().catch(() => null),
      ]);
      setData(res);
      setHealth(healthRes);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load dashboard");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleLoadSamples = async () => {
    setSeeding(true);
    try {
      await api.ingestSamples();
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to ingest samples");
    } finally {
      setSeeding(false);
    }
  };

  if (loading && !data) {
    return (
      <div className="space-y-6">
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <div
              key={i}
              className="h-24 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse"
            />
          ))}
        </div>
        <div className="h-72 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse" />
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="p-6 rounded-lg border border-red-200 dark:border-red-900/50 bg-red-50 dark:bg-red-950/30 text-sm text-red-700 dark:text-red-300">
        {error || "Unable to load dashboard metrics."}
      </div>
    );
  }

  const {
    stats,
    recentAnswers,
    latestExperiment,
    baselineVsTrustrag,
    latestAblation,
    ablationMetrics = [],
    errorAnalysis = [],
    correctionAnalysis,
    datasets = [],
    recentExperiments = [],
  } = data;

  const claimDistribution = [
    { name: "Supported", value: stats.verifiedClaims, color: "#16A34A" },
    {
      name: "Contradicted",
      value: stats.contradictedClaims ?? 0,
      color: "#DC2626",
    },
    {
      name: "Unsupported",
      value: stats.pureUnsupportedClaims ?? stats.unsupportedClaims,
      color: "#EA580C",
    },
    { name: "Uncertain", value: stats.uncertainClaims, color: "#D97706" },
  ].filter((d) => d.value > 0);

  const baselineRow = baselineVsTrustrag.find((m) => m.system_variant === "baseline_rag");
  const trustragRow = baselineVsTrustrag.find((m) => m.system_variant === "trustrag");

  const comparisonData =
    baselineRow || trustragRow
      ? [
          {
            metric: "Faithfulness",
            Baseline: Number(((baselineRow?.answer_faithfulness || 0) * 100).toFixed(1)),
            TrustRAG: Number(((trustragRow?.answer_faithfulness || 0) * 100).toFixed(1)),
          },
          {
            metric: "Claim Support",
            Baseline: Number(((baselineRow?.claim_support_rate || 0) * 100).toFixed(1)),
            TrustRAG: Number(((trustragRow?.claim_support_rate || 0) * 100).toFixed(1)),
          },
          {
            metric: "Unsupported",
            Baseline: Number(((baselineRow?.unsupported_claim_rate || 0) * 100).toFixed(1)),
            TrustRAG: Number(((trustragRow?.unsupported_claim_rate || 0) * 100).toFixed(1)),
          },
          {
            metric: "Contradiction",
            Baseline: Number(((baselineRow?.contradiction_rate || 0) * 100).toFixed(1)),
            TrustRAG: Number(((trustragRow?.contradiction_rate || 0) * 100).toFixed(1)),
          },
        ]
      : [];

  const ablationChartData = ablationMetrics.map((m) => ({
    variant: VARIANT_SHORT_LABELS[m.system_variant] || m.system_variant,
    Faithfulness: Number((m.answer_faithfulness * 100).toFixed(1)),
    Support: Number((m.claim_support_rate * 100).toFixed(1)),
    Unsupported: Number((m.unsupported_claim_rate * 100).toFixed(1)),
    LatencyMs: Math.round(m.avg_response_time_ms),
  }));

  const retrievalRowsSource = ablationMetrics.length > 0 ? ablationMetrics : baselineVsTrustrag;
  const retrievalHasGt = retrievalRowsSource.some((r) => r.is_ground_truth_based === 1);
  const retrievalChartData = retrievalHasGt
    ? retrievalRowsSource.map((r) => ({
        variant: VARIANT_SHORT_LABELS[r.system_variant] || r.system_variant,
        PrecisionK: Number((r.precision_at_k * 100).toFixed(1)),
        RecallK: Number((r.recall_at_k * 100).toFixed(1)),
        MRR: Number((r.mrr * 100).toFixed(1)),
        nDCG: Number((r.ndcg * 100).toFixed(1)),
      }))
    : [];

  const correctionChartData = correctionAnalysis
    ? Object.entries(correctionAnalysis.decisionCounts).map(([decision, count]) => ({
        decision,
        count,
      }))
    : [];

  const latencySeries = [...recentAnswers]
    .reverse()
    .map((a, idx) => ({
      run: `Q${idx + 1}`,
      latencyMs: a.latency_ms,
      confidence: Math.round(a.confidence * 100),
    }));

  const statisticalComparisons = [
    ...parseComparisons(latestAblation?.statistical_analysis_json),
    ...parseComparisons(latestExperiment?.statistical_analysis_json),
  ];

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-5">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Research Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Stored experimental telemetry across Baseline vs. TrustRAG, 6-variant ablation, claim verification, correction iterations, and statistical significance.
          </p>
        </div>
        <div className="flex items-center gap-3">
          {stats.totalDocuments === 0 && (
            <button
              onClick={handleLoadSamples}
              disabled={seeding}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-800 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Database className="w-3.5 h-3.5" />
              {seeding ? "Indexing Samples..." : "Index Sample Research Docs"}
            </button>
          )}
          <button
            onClick={load}
            className="inline-flex items-center gap-2 px-3 py-2 text-xs font-medium rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Refresh
          </button>
          <button
            onClick={() => onNavigate("evaluation")}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium rounded-lg bg-blue-600 text-white hover:bg-blue-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Evaluation Center
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Model & Configuration Strip */}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-slate-600 dark:text-slate-400 border-b border-slate-200 dark:border-slate-800 pb-4">
        <span>
          Backend: <code className="font-mono text-slate-900 dark:text-slate-200">{health?.backend || "fastapi"}</code>
        </span>
        <span aria-hidden="true">·</span>
        <span>
          LLM: <strong className="font-medium text-slate-900 dark:text-slate-200">{stats.activeProvider}</strong>{" "}
          <code className="font-mono text-slate-800 dark:text-slate-300">{stats.activeModel}</code>
        </span>
        <span aria-hidden="true">·</span>
        <span>
          Embeddings: <code className="font-mono text-slate-900 dark:text-slate-200">{stats.embeddingModel}</code>{" "}
          {health?.embeddingMode && <span className="font-mono text-blue-600 dark:text-blue-400">[{health.embeddingMode}]</span>}
        </span>
        <span aria-hidden="true">·</span>
        <span>
          NLI Verifier: <code className="font-mono text-slate-900 dark:text-slate-200">{stats.verifierModel}</code>{" "}
          {health?.verificationMode && <span className="font-mono text-blue-600 dark:text-blue-400">[{health.verificationMode}]</span>}
        </span>
        <span aria-hidden="true">·</span>
        <span className="font-mono tabular-nums">
          Fusion: {stats.fusionMethod || "rrf"} · Top-K: {stats.topK ?? 5} · Support ≥ {stats.supportThreshold ?? 0.65}
        </span>
      </div>

      {/* Primary KPI Grid */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        {[
          { label: "Indexed Corpus", value: stats.totalDocuments, sub: `${stats.totalChunks} chunks` },
          { label: "Verified Claims", value: stats.verifiedClaims, sub: `${stats.unsupportedClaims} unsupported/contradicted · ${stats.conflictClaims ?? 0} conflicts` },
          { label: "Adaptive Corrections", value: stats.correctionAttempts, sub: `${stats.correctionSuccesses} succeeded · ${stats.abstentions} abstained` },
          { label: "Stored Experiments", value: stats.experimentsCount, sub: `${stats.avgResponseTimeMs} ms avg query latency` },
        ].map((item) => (
          <div
            key={item.label}
            className="p-4 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900"
          >
            <div className="text-xs text-slate-500 dark:text-slate-400">{item.label}</div>
            <div className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900 dark:text-slate-100">
              {item.value}
            </div>
            <div className="mt-1 text-xs text-slate-500 dark:text-slate-400 tabular-nums">{item.sub}</div>
          </div>
        ))}
      </div>

      {/* Row 1: Baseline vs TrustRAG + 6-Variant Ablation Study */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Baseline RAG vs. TrustRAG (%)
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                {latestExperiment
                  ? `${latestExperiment.name} · ${latestExperiment.dataset_name} · ${
                      latestExperiment.dataset_source === "synthetic_sanity"
                        ? "INTERNAL SYNTHETIC SANITY"
                        : "OFFICIAL BENCHMARK"
                    }`
                  : "No comparison experiment persisted yet"}
              </p>
            </div>
            <button
              onClick={() => onNavigate("evaluation")}
              className="text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline whitespace-nowrap shrink-0 cursor-pointer"
            >
              Run Comparison
            </button>
          </div>
          {comparisonData.length === 0 ? (
            <div className="h-64 flex flex-col items-center justify-center text-center border border-dashed border-slate-200 dark:border-slate-800 rounded-md p-6">
              <FlaskConical className="w-6 h-6 text-slate-400 mb-2" />
              <p className="text-sm font-medium text-slate-700 dark:text-slate-300">No baseline comparison stored</p>
              <p className="text-xs text-slate-500 mt-1">Run a paired evaluation in the Evaluation Center to inspect stored metrics.</p>
            </div>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={comparisonData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#94a3b825" />
                  <XAxis dataKey="metric" tick={{ fontSize: 12 }} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="Baseline" fill="#94A3B8" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="TrustRAG" fill="#2563EB" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Ablation Study Comparison (6 Configurations)
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                {latestAblation
                  ? `${latestAblation.name} · Seed ${latestAblation.random_seed ?? 42} · ${latestAblation.repeated_runs ?? 1} run(s) · ${
                      latestAblation.dataset_source === "synthetic_sanity" ? "SYNTHETIC SANITY" : "OFFICIAL"
                    }`
                  : "No 6-variant ablation study stored yet"}
              </p>
            </div>
            <button
              onClick={() => onNavigate("evaluation")}
              className="text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline whitespace-nowrap shrink-0 cursor-pointer"
            >
              Run Ablation
            </button>
          </div>
          {ablationChartData.length === 0 ? (
            <div className="h-64 flex flex-col items-center justify-center text-center border border-dashed border-slate-200 dark:border-slate-800 rounded-md p-6">
              <FlaskConical className="w-6 h-6 text-slate-400 mb-2" />
              <p className="text-sm font-medium text-slate-700 dark:text-slate-300">No ablation study recorded yet</p>
              <p className="text-xs text-slate-500 mt-1 max-w-sm">
                Launch the 6-configuration ablation study in Evaluation Center to compare Semantic, BM25, Hybrid, NLI, Adaptive Retrieval, and Full TrustRAG.
              </p>
            </div>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={ablationChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#94a3b825" />
                  <XAxis dataKey="variant" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="Faithfulness" fill="#2563EB" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Support" fill="#16A34A" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Unsupported" fill="#DC2626" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Row 2: Retrieval Performance + Claim Verification Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Retrieval Performance (Ground-Truth IR Metrics %)
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
            Precision@K, Recall@K, MRR, and nDCG computed strictly from ground-truth relevance IDs
          </p>
          {!retrievalHasGt || retrievalChartData.length === 0 ? (
            <div className="h-60 flex items-center justify-center text-center border border-dashed border-slate-200 dark:border-slate-800 rounded-md p-6 text-xs text-slate-500">
              No ground-truth relevance IDs present in stored retrieval experiments (N/A — heuristic overlap is not plotted here).
            </div>
          ) : (
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={retrievalChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#94a3b825" />
                  <XAxis dataKey="variant" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="PrecisionK" name="Precision@K" fill="#0F766E" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="RecallK" name="Recall@K" fill="#2563EB" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="MRR" fill="#7C3AED" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="nDCG" fill="#D97706" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Claim Verification Distribution
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Atomic NLI classifications across generated responses ({stats.conflictClaims ?? 0} conflict-flagged claim(s))
              </p>
            </div>
            <button
              onClick={() => onNavigate("verification")}
              className="text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline whitespace-nowrap shrink-0 cursor-pointer"
            >
              Inspect Claims
            </button>
          </div>
          {claimDistribution.length === 0 ? (
            <div className="h-60 flex items-center justify-center border border-dashed border-slate-200 dark:border-slate-800 rounded-md text-xs text-slate-500">
              No verified claims stored yet.
            </div>
          ) : (
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={claimDistribution}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={52}
                    outerRadius={84}
                    paddingAngle={2}
                  >
                    {claimDistribution.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} />
                    ))}
                  </Pie>
                  <Tooltip />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Row 3: Correction Iteration Analysis + Latency Analysis */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Correction Iteration Analysis
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 font-mono tabular-nums">
                {correctionAnalysis?.totalIterations ?? 0} logged steps · Avg Support Δ:{" "}
                {((correctionAnalysis?.avgSupportDelta ?? 0) * 100).toFixed(1)}% · +
                {correctionAnalysis?.totalAdditionalChunks ?? 0} chunks retrieved
              </p>
            </div>
            <button
              onClick={() => onNavigate("correction")}
              className="text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline whitespace-nowrap shrink-0 cursor-pointer"
            >
              Audit Trace
            </button>
          </div>
          {correctionChartData.every((d) => d.count === 0) ? (
            <div className="h-56 flex items-center justify-center border border-dashed border-slate-200 dark:border-slate-800 rounded-md text-xs text-slate-500">
              No correction iterations persisted yet.
            </div>
          ) : (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={correctionChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#94a3b825" />
                  <XAxis dataKey="decision" tick={{ fontSize: 11 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Bar dataKey="count" name="Iterations" fill="#2563EB" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-1">
            Latency Analysis (Pipeline Queries &amp; Ablation Variants)
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
            Measured end-to-end execution latency in milliseconds
          </p>
          {latencySeries.length === 0 && ablationChartData.length === 0 ? (
            <div className="h-56 flex items-center justify-center border border-dashed border-slate-200 dark:border-slate-800 rounded-md text-xs text-slate-500">
              No query or ablation latency records persisted yet.
            </div>
          ) : (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                {ablationChartData.length > 0 ? (
                  <BarChart data={ablationChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#94a3b825" />
                    <XAxis dataKey="variant" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 12 }} />
                    <Tooltip />
                    <Bar dataKey="LatencyMs" name="Avg Latency (ms)" fill="#0F766E" radius={[4, 4, 0, 0]} />
                  </BarChart>
                ) : (
                  <LineChart data={latencySeries}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#94a3b825" />
                    <XAxis dataKey="run" tick={{ fontSize: 12 }} />
                    <YAxis tick={{ fontSize: 12 }} />
                    <Tooltip />
                    <Line type="monotone" dataKey="latencyMs" name="Latency (ms)" stroke="#2563EB" strokeWidth={2} />
                  </LineChart>
                )}
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Row 4: Statistical Significance Summary + Hallucination Error Analysis */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-3">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Statistical Significance Summaries
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Paired Student-t, Wilcoxon signed-rank, and Cohen&apos;s d_z computed on stored paired outputs
          </p>
          {statisticalComparisons.length === 0 ? (
            <div className="p-6 border border-dashed border-slate-200 dark:border-slate-800 rounded-md text-xs text-slate-500 text-center">
              Run a paired Comparison or Ablation study to compute hypothesis tests and effect sizes.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <tr>
                    <th className="py-2 pr-2 font-medium">Pair (Metric)</th>
                    <th className="py-2 px-2 font-medium text-right">n</th>
                    <th className="py-2 px-2 font-medium text-right">Δ Mean</th>
                    <th className="py-2 px-2 font-medium text-right">Wilcoxon p</th>
                    <th className="py-2 px-2 font-medium text-right">d_z</th>
                    <th className="py-2 pl-2 font-medium">Verdict</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {statisticalComparisons.slice(0, 6).map((c, idx) => (
                    <tr key={idx}>
                      <td className="py-2 pr-2 font-mono">
                        {c.baseline_variant} → {c.comparison_variant} ({c.metric})
                      </td>
                      <td className="py-2 px-2 text-right font-mono tabular-nums">{c.n_pairs}</td>
                      <td className="py-2 px-2 text-right font-mono tabular-nums">
                        {c.mean_delta >= 0 ? "+" : ""}
                        {c.mean_delta.toFixed(3)}
                      </td>
                      <td className="py-2 px-2 text-right font-mono tabular-nums">
                        {c.wilcoxon_signed_rank.p_value.toFixed(4)}
                      </td>
                      <td className="py-2 px-2 text-right font-mono tabular-nums">{c.cohens_dz.toFixed(2)}</td>
                      <td className="py-2 pl-2 font-mono text-[11px]">{c.verdict}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-3">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Hallucination-Related Error Analysis
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Recent contradicted, unsupported, uncertain, or evidence-conflicting claims from SQLite
          </p>
          {errorAnalysis.length === 0 ? (
            <div className="p-6 border border-dashed border-slate-200 dark:border-slate-800 rounded-md text-xs text-slate-500 text-center">
              No hallucination-flagged claims recorded in database.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <tr>
                    <th className="py-2 pr-2 font-medium">Claim Excerpt</th>
                    <th className="py-2 px-2 font-medium">Label</th>
                    <th className="py-2 px-2 font-medium text-right">Con.</th>
                    <th className="py-2 pl-2 font-medium">Conflict</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {errorAnalysis.map((err) => (
                    <tr key={err.id}>
                      <td className="py-2 pr-2 max-w-[260px] truncate text-slate-800 dark:text-slate-200">
                        {err.claim_text}
                      </td>
                      <td className="py-2 px-2 font-mono text-[11px] text-red-600 dark:text-red-400">
                        {err.label}
                      </td>
                      <td className="py-2 px-2 text-right font-mono tabular-nums">
                        {err.contradiction_score.toFixed(2)}
                      </td>
                      <td className="py-2 pl-2 font-mono text-[11px]">
                        {err.has_conflict ? "CONFLICT" : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {/* Row 5: Dataset Provenance & Experiment History */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-3">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Dataset Registry &amp; Provenance
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                <tr>
                  <th className="py-2 pr-2 font-medium">Dataset</th>
                  <th className="py-2 px-2 font-medium">Classification</th>
                  <th className="py-2 px-2 font-medium">Split</th>
                  <th className="py-2 pl-2 font-medium text-right">Records</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {datasets.map((d) => (
                  <tr key={d.id}>
                    <td className="py-2 pr-2 font-mono">{d.id}</td>
                    <td
                      className={`py-2 px-2 font-mono text-[11px] ${
                        d.isOfficial ? "text-emerald-600 dark:text-emerald-400" : "text-amber-600 dark:text-amber-400"
                      }`}
                    >
                      {d.isOfficial ? "OFFICIAL BENCHMARK" : "SYNTHETIC SANITY"}
                    </td>
                    <td className="py-2 px-2 font-mono text-slate-500">{d.datasetSplit || "sanity"}</td>
                    <td className="py-2 pl-2 text-right font-mono tabular-nums">{d.sampleCount}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Experiment History
            </h2>
            <button
              onClick={() => onNavigate("experiments")}
              className="text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline cursor-pointer"
            >
              View Registry
            </button>
          </div>
          {recentExperiments.length === 0 ? (
            <div className="p-6 border border-dashed border-slate-200 dark:border-slate-800 rounded-md text-xs text-slate-500 text-center">
              No experiments stored yet.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <tr>
                    <th className="py-2 pr-2 font-medium">Name</th>
                    <th className="py-2 px-2 font-medium">Mode</th>
                    <th className="py-2 px-2 font-medium">Source</th>
                    <th className="py-2 px-2 font-medium text-right">n / Runs</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {recentExperiments.map((ex) => (
                    <tr key={ex.id}>
                      <td className="py-2 pr-2 truncate max-w-[180px] text-slate-800 dark:text-slate-200">
                        {ex.name}
                      </td>
                      <td className="py-2 px-2 font-mono">{ex.mode}</td>
                      <td className="py-2 px-2 font-mono text-[11px] text-slate-500">
                        {ex.dataset_source || "synthetic_sanity"}
                      </td>
                      <td className="py-2 px-2 text-right font-mono tabular-nums">
                        {ex.sample_size} / {ex.repeated_runs || 1}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
