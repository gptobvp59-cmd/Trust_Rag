import React, { useEffect, useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import { Play, Download, Upload, CheckCircle2, AlertTriangle, ClipboardList, Layers } from "lucide-react";
import {
  api,
  exportAblationSvgUrl,
  exportExperimentUrl,
  exportPaperPackageUrl,
  exportReproducibilityUrl,
} from "../lib/api";
import type {
  DatasetInfo,
  DatasetValidationResult,
  EvaluationMetricRow,
  ExperimentRow,
  HumanEvaluationSummary,
  StatisticalComparison,
} from "../lib/types";

const VARIANT_LABELS: Record<string, string> = {
  baseline_rag: "Baseline RAG",
  trustrag: "Full TrustRAG",
  semantic_rag: "1. Semantic RAG",
  bm25_rag: "2. BM25 RAG",
  hybrid_rag: "3. Hybrid RAG",
  hybrid_nli_rag: "4. Hybrid + NLI",
  hybrid_nli_adaptive_rag: "5. Hybrid + NLI + Ret",
  full_trustrag: "6. Full TrustRAG",
};

export const EvaluationView: React.FC = () => {
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [datasetName, setDatasetName] = useState("synthetic_trustrag_sanity");
  const [experimentName, setExperimentName] = useState("TrustRAG Research Experiment");
  const [mode, setMode] = useState<"compare" | "ablation" | "baseline" | "trustrag">("compare");
  const [sampleSize, setSampleSize] = useState(6);
  const [topK, setTopK] = useState(5);
  const [maxIterations, setMaxIterations] = useState(2);
  const [numRuns, setNumRuns] = useState(2);
  const [randomSeed, setRandomSeed] = useState(42);
  const [running, setRunning] = useState(false);
  const [loadingInitial, setLoadingInitial] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [experiments, setExperiments] = useState<ExperimentRow[]>([]);
  const [metrics, setMetrics] = useState<EvaluationMetricRow[]>([]);
  const [activeExpId, setActiveExpId] = useState<string>("");

  // Official dataset import & validation state
  const [importOpen, setImportOpen] = useState(false);
  const [importType, setImportType] = useState("hotpotqa");
  const [importName, setImportName] = useState("official_hotpotqa_dev");
  const [importVersion, setImportVersion] = useState("1.0");
  const [importLicense, setImportLicense] = useState("CC BY-SA 4.0");
  const [importSplit, setImportSplit] = useState("dev");
  const [importRawJson, setImportRawJson] = useState("");
  const [validationResult, setValidationResult] = useState<DatasetValidationResult | null>(null);
  const [importMsg, setImportMsg] = useState<string | null>(null);

  // Human evaluation state
  const [humanSummary, setHumanSummary] = useState<HumanEvaluationSummary | null>(null);
  const [humanSampleId, setHumanSampleId] = useState("syn-trustrag-1");
  const [humanVariant, setHumanVariant] = useState("trustrag");
  const [humanAnnotator, setHumanAnnotator] = useState("researcher");
  const [humanFaithfulness, setHumanFaithfulness] = useState(1.0);
  const [humanRelevance, setHumanRelevance] = useState(1.0);
  const [humanHallucination, setHumanHallucination] = useState(false);
  const [humanNotes, setHumanNotes] = useState("");
  const [savingHuman, setSavingHuman] = useState(false);

  const loadAll = async () => {
    try {
      const [dsRes, expRes] = await Promise.all([api.listDatasets(), api.listExperiments()]);
      setDatasets(dsRes.datasets);
      setExperiments(expRes.experiments);
      setMetrics(expRes.metrics);
      if (!activeExpId && expRes.experiments.length > 0) {
        setActiveExpId(expRes.experiments[0].id);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load evaluation data");
    } finally {
      setLoadingInitial(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  useEffect(() => {
    if (!activeExpId) {
      setHumanSummary(null);
      return;
    }
    api
      .getHumanEvaluations(activeExpId)
      .then(setHumanSummary)
      .catch(() => setHumanSummary(null));
  }, [activeExpId]);

  const handleRun = async (e: React.FormEvent) => {
    e.preventDefault();
    setRunning(true);
    setError(null);
    try {
      const res =
        mode === "ablation"
          ? await api.runAblation({
              name: experimentName,
              datasetName,
              sampleSize,
              topK,
              maxIterations,
              numRuns,
              randomSeed,
            })
          : await api.runEvaluation({
              name: experimentName,
              datasetName,
              mode,
              sampleSize,
              topK,
              maxIterations,
              numRuns,
              randomSeed,
            });
      await loadAll();
      setActiveExpId(res.experimentId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Evaluation failed");
    } finally {
      setRunning(false);
    }
  };

  const handleValidateDataset = async () => {
    setError(null);
    setImportMsg(null);
    try {
      const res = await api.validateDataset({
        datasetType: importType,
        datasetName: importName,
        datasetVersion: importVersion,
        datasetLicense: importLicense,
        datasetSplit: importSplit,
        payload: importRawJson,
      });
      setValidationResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Dataset validation failed");
    }
  };

  const handleImportDataset = async () => {
    setError(null);
    setImportMsg(null);
    try {
      const res = await api.importDataset({
        datasetType: importType,
        datasetName: importName,
        datasetVersion: importVersion,
        datasetLicense: importLicense,
        datasetSplit: importSplit,
        payload: importRawJson,
      });
      setImportMsg(
        `Imported "${res.datasetId}" (${res.recordCount} records, ${(res.groundTruthCoverage * 100).toFixed(0)}% GT coverage).`
      );
      await loadAll();
      setDatasetName(res.datasetId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Dataset import failed");
    }
  };

  const handleSubmitHuman = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeExpId) return;
    setSavingHuman(true);
    setError(null);
    try {
      await api.submitHumanEvaluation({
        experimentId: activeExpId,
        sampleId: humanSampleId,
        systemVariant: humanVariant,
        annotator: humanAnnotator,
        faithfulnessScore: humanFaithfulness,
        relevanceScore: humanRelevance,
        hallucinationPresent: humanHallucination,
        notes: humanNotes,
      });
      const updated = await api.getHumanEvaluations(activeExpId);
      setHumanSummary(updated);
      setHumanNotes("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save human annotation");
    } finally {
      setSavingHuman(false);
    }
  };

  const selectedDatasetInfo = datasets.find((d) => d.id === datasetName);
  const activeExp = experiments.find((ex) => ex.id === activeExpId);
  const activeMetrics = metrics.filter((m) => m.experiment_id === activeExpId);

  let statisticalComparisons: StatisticalComparison[] = [];
  if (activeExp?.statistical_analysis_json) {
    try {
      const parsed = JSON.parse(activeExp.statistical_analysis_json);
      if (Array.isArray(parsed?.comparisons)) statisticalComparisons = parsed.comparisons;
    } catch {
      statisticalComparisons = [];
    }
  }

  const chartData = activeMetrics.map((m) => ({
    variant: VARIANT_LABELS[m.system_variant] || m.system_variant,
    Faithfulness: Number((m.answer_faithfulness * 100).toFixed(1)),
    Support: Number((m.claim_support_rate * 100).toFixed(1)),
    Unsupported: Number((m.unsupported_claim_rate * 100).toFixed(1)),
    Contradiction: Number((m.contradiction_rate * 100).toFixed(1)),
  }));

  const formatMetric = (
    row: EvaluationMetricRow,
    key: keyof EvaluationMetricRow,
    ciKey: keyof EvaluationMetricRow | undefined,
    isGtCol: boolean,
    fmt: "pct" | "num" | "ms"
  ) => {
    if (isGtCol && row.is_ground_truth_based === 0) {
      return "N/A";
    }
    const n = Number(row[key] ?? 0);
    const ci = ciKey ? Number(row[ciKey] ?? 0) : 0;
    const base =
      fmt === "pct" ? `${(n * 100).toFixed(1)}%` : fmt === "ms" ? `${n.toFixed(0)}ms` : n.toFixed(3);
    if (ci > 0 && (row.num_runs || 1) > 1 && fmt === "pct") {
      return `${base} ±${(ci * 100).toFixed(1)}%`;
    }
    return base;
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-5">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Evaluation &amp; Ablation Center
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Execute Baseline vs. TrustRAG comparisons, 6-configuration ablation studies with repeated seeded runs, paired statistical tests, and official dataset imports.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setImportOpen((v) => !v)}
          className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Upload className="w-3.5 h-3.5" />
          {importOpen ? "Hide Official Dataset Importer" : "Import Official Dataset"}
        </button>
      </div>

      {/* Official Dataset Validation & Import Drawer */}
      {importOpen && (
        <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Validate &amp; Import Official Benchmark (HotpotQA, FEVER, RAGTruth, or Custom GT)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Preserves provenance, split, version, license, record IDs, and ground-truth relevant_doc_ids / supporting_facts without fabricating missing relevance.
            </p>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-5 gap-3 text-xs">
            <div>
              <label className="block text-slate-500 mb-1">Schema Type</label>
              <select
                value={importType}
                onChange={(e) => setImportType(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              >
                <option value="hotpotqa">HotpotQA</option>
                <option value="fever">FEVER</option>
                <option value="ragtruth">RAGTruth</option>
                <option value="custom_gt">Custom Ground Truth</option>
              </select>
            </div>
            <div>
              <label className="block text-slate-500 mb-1">Dataset Name</label>
              <input
                type="text"
                value={importName}
                onChange={(e) => setImportName(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
            <div>
              <label className="block text-slate-500 mb-1">Version</label>
              <input
                type="text"
                value={importVersion}
                onChange={(e) => setImportVersion(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
            <div>
              <label className="block text-slate-500 mb-1">License</label>
              <input
                type="text"
                value={importLicense}
                onChange={(e) => setImportLicense(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
            <div>
              <label className="block text-slate-500 mb-1">Split</label>
              <input
                type="text"
                value={importSplit}
                onChange={(e) => setImportSplit(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
          </div>
          <textarea
            rows={4}
            value={importRawJson}
            onChange={(e) => setImportRawJson(e.target.value)}
            placeholder='Paste official JSON array or JSONL records (e.g. [{"_id":"...","question":"...","answer":"...","supporting_facts":[["DocTitle",0]]}])'
            className="w-full px-3 py-2 text-xs font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
          />
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={handleValidateDataset}
              className="px-3 py-1.5 text-xs font-medium rounded-md border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 cursor-pointer"
            >
              Validate Schema
            </button>
            <button
              type="button"
              onClick={handleImportDataset}
              disabled={!importRawJson.trim()}
              className="px-3 py-1.5 text-xs font-medium rounded-md bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-40 cursor-pointer"
            >
              Validate &amp; Import
            </button>
            {importMsg && <span className="text-xs text-emerald-600">{importMsg}</span>}
          </div>
          {validationResult && (
            <div className="p-3 rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 text-xs space-y-1">
              <div className="font-semibold">
                {validationResult.valid ? (
                  <span className="text-emerald-600 inline-flex items-center gap-1">
                    <CheckCircle2 className="w-3.5 h-3.5" /> Validated {validationResult.recordCount} records · GT
                    Coverage {(validationResult.groundTruthCoverage * 100).toFixed(0)}%
                  </span>
                ) : (
                  <span className="text-red-600 inline-flex items-center gap-1">
                    <AlertTriangle className="w-3.5 h-3.5" /> Validation Failed ({validationResult.errors.length} error(s))
                  </span>
                )}
              </div>
              {validationResult.errors.map((err, i) => (
                <div key={i} className="text-red-600 font-mono">
                  • {err}
                </div>
              ))}
              {validationResult.warnings.map((w, i) => (
                <div key={i} className="text-amber-600">
                  • {w}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Configurator */}
      <form
        onSubmit={handleRun}
        className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-4"
      >
        <div className="grid grid-cols-1 md:grid-cols-3 lg:grid-cols-8 gap-3 items-end">
          <div className="lg:col-span-2">
            <label className="block text-xs text-slate-500 mb-1">Experiment Name</label>
            <input
              type="text"
              value={experimentName}
              onChange={(e) => setExperimentName(e.target.value)}
              className="w-full px-3 py-2 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            />
          </div>
          <div className="lg:col-span-2">
            <label className="block text-xs text-slate-500 mb-1">Dataset</label>
            <select
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
              className="w-full px-3 py-2 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  [{d.isOfficial ? "OFFICIAL" : "SYNTHETIC"}] {d.name} ({d.sampleCount})
                </option>
              ))}
            </select>
          </div>
          <div className="lg:col-span-2">
            <label className="block text-xs text-slate-500 mb-1">Experiment Mode</label>
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as "compare" | "ablation" | "baseline" | "trustrag")}
              className="w-full px-3 py-2 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            >
              <option value="compare">Baseline vs. TrustRAG (Paired)</option>
              <option value="ablation">6-Configuration Ablation Study</option>
              <option value="trustrag">Full TrustRAG Only</option>
              <option value="baseline">Baseline RAG Only</option>
            </select>
          </div>
          <div className="grid grid-cols-5 gap-1.5 lg:col-span-2">
            <div>
              <label className="block text-[11px] text-slate-500 mb-1">n</label>
              <input
                type="number"
                min={1}
                max={30}
                value={sampleSize}
                onChange={(e) => setSampleSize(Number(e.target.value))}
                className="w-full px-2 py-2 text-xs font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-500 mb-1">TopK</label>
              <input
                type="number"
                min={1}
                max={10}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-full px-2 py-2 text-xs font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-500 mb-1">Iter</label>
              <input
                type="number"
                min={1}
                max={3}
                value={maxIterations}
                onChange={(e) => setMaxIterations(Number(e.target.value))}
                className="w-full px-2 py-2 text-xs font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-500 mb-1" title="Repeated runs for SD & CI95">
                Runs
              </label>
              <input
                type="number"
                min={1}
                max={10}
                value={numRuns}
                onChange={(e) => setNumRuns(Number(e.target.value))}
                className="w-full px-2 py-2 text-xs font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-500 mb-1" title="Random seed">
                Seed
              </label>
              <input
                type="number"
                min={0}
                max={999999}
                value={randomSeed}
                onChange={(e) => setRandomSeed(Number(e.target.value))}
                className="w-full px-2 py-2 text-xs font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          {selectedDatasetInfo && (
            <div className="text-xs text-slate-500 dark:text-slate-400">
              <span
                className={`font-mono font-semibold mr-2 ${
                  selectedDatasetInfo.isOfficial ? "text-emerald-600" : "text-amber-600"
                }`}
              >
                {selectedDatasetInfo.isOfficial ? "OFFICIAL BENCHMARK" : "INTERNAL SYNTHETIC SANITY FIXTURE"}
              </span>
              {selectedDatasetInfo.licenseNote} · Split: {selectedDatasetInfo.datasetSplit || "sanity"}
            </div>
          )}
          <button
            type="submit"
            disabled={running}
            className="inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-medium rounded-lg bg-blue-600 text-white hover:bg-blue-700 whitespace-nowrap shrink-0 cursor-pointer"
          >
            {mode === "ablation" ? <Layers className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {running
              ? mode === "ablation"
                ? "Running 6 Variants..."
                : "Running..."
              : mode === "ablation"
              ? "Run 6-Variant Ablation Study"
              : "Run Evaluation"}
          </button>
        </div>
      </form>

      {error && (
        <div className="p-4 rounded-lg border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/30 text-xs text-red-700 dark:text-red-300">
          {error}
        </div>
      )}

      {/* Active Experiment Results */}
      {loadingInitial ? (
        <div className="h-64 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse" />
      ) : experiments.length === 0 ? (
        <div className="p-10 rounded-lg border border-dashed border-slate-200 dark:border-slate-800 text-center text-sm text-slate-500">
          No benchmark experiments executed yet. Configure parameters above to compute real comparative or ablation metrics.
        </div>
      ) : (
        <div className="space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-3">
              <label className="text-xs text-slate-500">Inspect Experiment:</label>
              <select
                value={activeExpId}
                onChange={(e) => setActiveExpId(e.target.value)}
                className="px-3 py-1.5 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900"
              >
                {experiments.map((ex) => (
                  <option key={ex.id} value={ex.id}>
                    [{ex.ablation_study ? "ABLATION" : ex.mode.toUpperCase()}] {ex.name} ({ex.dataset_name})
                  </option>
                ))}
              </select>
              {activeExp && (
                <span className="text-xs font-mono text-slate-500">
                  Source: {activeExp.dataset_source || "synthetic_sanity"} · Split: {activeExp.dataset_split || "sanity"} · Runs: {activeExp.repeated_runs || 1} · Seed: {activeExp.random_seed ?? 42}
                </span>
              )}
            </div>
            {activeExpId && (
              <div className="flex flex-wrap items-center gap-2">
                <a
                  href={exportExperimentUrl(activeExpId, "csv")}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
                >
                  <Download className="w-3.5 h-3.5" />
                  CSV
                </a>
                <a
                  href={exportExperimentUrl(activeExpId, "json")}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
                >
                  <Download className="w-3.5 h-3.5" />
                  Raw JSON
                </a>
                <a
                  href={exportReproducibilityUrl(activeExpId)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
                >
                  <Download className="w-3.5 h-3.5" />
                  Reproducibility JSON
                </a>
                {activeExp?.ablation_study && (
                  <a
                    href={exportAblationSvgUrl(activeExpId)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
                  >
                    <Download className="w-3.5 h-3.5" />
                    SVG Chart
                  </a>
                )}
                <a
                  href={exportPaperPackageUrl("markdown", activeExpId)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-blue-200 dark:border-blue-800 text-blue-700 dark:text-blue-300 hover:bg-blue-50 dark:hover:bg-blue-950/30 whitespace-nowrap shrink-0"
                >
                  <Download className="w-3.5 h-3.5" />
                  Paper Package (.md)
                </a>
              </div>
            )}
          </div>

          {chartData.length > 0 && (
            <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900">
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-4">
                Variant Performance Profile (%)
              </h2>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#94a3b825" />
                    <XAxis dataKey="variant" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="Faithfulness" fill="#2563EB" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Support" fill="#16A34A" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Unsupported" fill="#EA580C" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Contradiction" fill="#DC2626" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* Full 12-Metric Matrix Across All Stored Variants (Baseline vs TrustRAG OR 6-Variant Ablation) */}
          <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                <tr>
                  <th className="py-3 px-4 font-medium">Configuration</th>
                  <th className="py-3 px-2 font-medium text-right">P@K</th>
                  <th className="py-3 px-2 font-medium text-right">R@K</th>
                  <th className="py-3 px-2 font-medium text-right">MRR</th>
                  <th className="py-3 px-2 font-medium text-right">nDCG</th>
                  <th className="py-3 px-2 font-medium text-right">Support</th>
                  <th className="py-3 px-2 font-medium text-right">Unsup.</th>
                  <th className="py-3 px-2 font-medium text-right">Contra.</th>
                  <th className="py-3 px-2 font-medium text-right">Faithfulness</th>
                  <th className="py-3 px-2 font-medium text-right">Overlap</th>
                  <th className="py-3 px-2 font-medium text-right">Abstain</th>
                  <th className="py-3 px-2 font-medium text-right">Corr.</th>
                  <th className="py-3 px-4 font-medium text-right">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                {activeMetrics.map((row) => (
                  <tr key={row.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    <td className="py-2.5 px-4 font-medium text-slate-900 dark:text-slate-100 whitespace-nowrap">
                      {VARIANT_LABELS[row.system_variant] || row.system_variant}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums">{formatMetric(row, "precision_at_k", undefined, true, "pct")}</td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums">{formatMetric(row, "recall_at_k", undefined, true, "pct")}</td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums">{formatMetric(row, "mrr", undefined, true, "num")}</td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums">{formatMetric(row, "ndcg", undefined, true, "num")}</td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums">{formatMetric(row, "claim_support_rate", "ci_95_support_rate", false, "pct")}</td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums">{formatMetric(row, "unsupported_claim_rate", undefined, false, "pct")}</td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums">{formatMetric(row, "contradiction_rate", undefined, false, "pct")}</td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums font-semibold text-blue-600 dark:text-blue-400">
                      {formatMetric(row, "answer_faithfulness", "ci_95_faithfulness", false, "pct")}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums">{formatMetric(row, "answer_relevance", undefined, false, "pct")}</td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums">{formatMetric(row, "abstention_rate", undefined, false, "pct")}</td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums">{formatMetric(row, "correction_success_rate", undefined, false, "pct")}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{formatMetric(row, "avg_response_time_ms", undefined, false, "ms")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Statistical Significance Analysis */}
          {statisticalComparisons.length > 0 && (
            <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Statistical Significance &amp; Effect Sizes (Paired Tests)
                </h2>
                <p className="text-xs text-slate-500">
                  Paired two-sided Student&apos;s t-test (Cohen&apos;s d_z) and non-parametric Wilcoxon signed-rank test (rank-biserial r). Significance requires valid non-zero variance and n ≥ 5.
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <tr>
                      <th className="py-2 pr-3 font-medium">Comparison</th>
                      <th className="py-2 px-2 font-medium text-right">n</th>
                      <th className="py-2 px-2 font-medium text-right">Mean Δ ± CI95</th>
                      <th className="py-2 px-2 font-medium text-right">Paired t p</th>
                      <th className="py-2 px-2 font-medium text-right">Wilcoxon p</th>
                      <th className="py-2 px-2 font-medium text-right">Cohen&apos;s d_z</th>
                      <th className="py-2 px-2 font-medium text-right">r</th>
                      <th className="py-2 pl-2 font-medium">Verdict &amp; Caveats</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {statisticalComparisons.map((c, idx) => (
                      <tr key={idx}>
                        <td className="py-2.5 pr-3 font-mono">
                          {c.baseline_variant} → {c.comparison_variant} ({c.metric})
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono tabular-nums">{c.n_pairs}</td>
                        <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                          {c.mean_delta >= 0 ? "+" : ""}
                          {c.mean_delta.toFixed(3)} ±{c.ci95_delta.toFixed(3)}
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                          {c.paired_t_test.p_value.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                          {c.wilcoxon_signed_rank.p_value.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono tabular-nums">{c.cohens_dz.toFixed(3)}</td>
                        <td className="py-2.5 px-2 text-right font-mono tabular-nums">{c.rank_biserial_r.toFixed(3)}</td>
                        <td className="py-2.5 pl-2">
                          <div className="font-mono text-[11px] font-semibold">{c.verdict}</div>
                          {c.warnings?.length > 0 && (
                            <div className="text-[11px] text-amber-600 dark:text-amber-400">
                              {c.warnings[0]}
                            </div>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Separate Human Evaluation Workflow */}
          <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 dark:border-slate-800 pb-3">
              <div className="flex items-center gap-2">
                <ClipboardList className="w-4 h-4 text-blue-600" />
                <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Human Evaluation Annotations (Separated from Automated Metrics)
                </h2>
              </div>
              <span className="text-xs font-mono text-slate-500">
                {humanSummary?.totalAnnotations ?? 0} annotation(s) recorded
              </span>
            </div>

            {humanSummary && Object.keys(humanSummary.byVariant).length > 0 && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                {Object.entries(humanSummary.byVariant).map(([variant, stats]) => (
                  <div
                    key={variant}
                    className="p-3 rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 font-mono space-y-1"
                  >
                    <div className="font-semibold text-slate-800 dark:text-slate-200">
                      Variant: {variant} ({stats.count} ratings)
                    </div>
                    <div>
                      Human Faithfulness: {(stats.avg_human_faithfulness * 100).toFixed(1)}% · Relevance:{" "}
                      {(stats.avg_human_relevance * 100).toFixed(1)}% · Hallucination Rate:{" "}
                      {(stats.human_hallucination_rate * 100).toFixed(1)}%
                    </div>
                  </div>
                ))}
              </div>
            )}

            <form onSubmit={handleSubmitHuman} className="grid grid-cols-1 sm:grid-cols-6 gap-3 text-xs items-end">
              <div>
                <label className="block text-slate-500 mb-1">Sample ID</label>
                <input
                  type="text"
                  value={humanSampleId}
                  onChange={(e) => setHumanSampleId(e.target.value)}
                  className="w-full px-2.5 py-1.5 font-mono rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Variant</label>
                <select
                  value={humanVariant}
                  onChange={(e) => setHumanVariant(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                >
                  <option value="trustrag">trustrag</option>
                  <option value="full_trustrag">full_trustrag</option>
                  <option value="baseline_rag">baseline_rag</option>
                  <option value="hybrid_rag">hybrid_rag</option>
                </select>
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Faithfulness (0–1)</label>
                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.1}
                  value={humanFaithfulness}
                  onChange={(e) => setHumanFaithfulness(Number(e.target.value))}
                  className="w-full px-2.5 py-1.5 font-mono rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Relevance (0–1)</label>
                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.1}
                  value={humanRelevance}
                  onChange={(e) => setHumanRelevance(Number(e.target.value))}
                  className="w-full px-2.5 py-1.5 font-mono rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Annotator</label>
                <input
                  type="text"
                  value={humanAnnotator}
                  onChange={(e) => setHumanAnnotator(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <label className="inline-flex items-center gap-2 pb-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={humanHallucination}
                  onChange={(e) => setHumanHallucination(e.target.checked)}
                />
                <span>Hallucination</span>
              </label>
              <div className="sm:col-span-5">
                <input
                  type="text"
                  value={humanNotes}
                  onChange={(e) => setHumanNotes(e.target.value)}
                  placeholder="Optional qualitative notes on citation grounding or factual accuracy..."
                  className="w-full px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <button
                type="submit"
                disabled={savingHuman}
                className="px-3 py-1.5 font-medium rounded bg-blue-600 text-white hover:bg-blue-700 cursor-pointer"
              >
                {savingHuman ? "Saving..." : "Record Annotation"}
              </button>
            </form>
          </div>
        </div>
      )}
    </div>
  );
};
