import React, { useEffect, useState } from "react";
import { Download, FileText } from "lucide-react";
import {
  api,
  exportExperimentUrl,
  exportPaperPackageUrl,
  exportReproducibilityUrl,
} from "../lib/api";
import type { EvaluationMetricRow, ExperimentRow, PaperPackageResponse } from "../lib/types";

export const ExperimentsView: React.FC = () => {
  const [experiments, setExperiments] = useState<ExperimentRow[]>([]);
  const [metrics, setMetrics] = useState<EvaluationMetricRow[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [paperPkg, setPaperPkg] = useState<PaperPackageResponse | null>(null);
  const [loadingPaper, setLoadingPaper] = useState(false);

  useEffect(() => {
    setLoading(true);
    setError(null);
    api
      .listExperiments()
      .then((res) => {
        setExperiments(res.experiments);
        setMetrics(res.metrics);
        if (res.experiments.length > 0) setSelectedId(res.experiments[0].id);
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Failed to load experiments registry.");
      })
      .finally(() => {
        setLoading(false);
      });
  }, []);

  const handleGeneratePaper = async () => {
    setLoadingPaper(true);
    setError(null);
    try {
      const pkg = await api.getPaperPackage(selectedId || undefined);
      setPaperPkg(pkg);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate research paper package.");
    } finally {
      setLoadingPaper(false);
    }
  };

  const selectedExp = experiments.find((e) => e.id === selectedId);
  const selectedMetrics = metrics.filter((m) => m.experiment_id === selectedId);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-5">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Experiments &amp; Paper Preparation
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Audit reproducible configurations, random seeds, raw per-sample outputs, and generate a grounded 19-section research paper draft package.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleGeneratePaper}
            disabled={loadingPaper}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium rounded-lg bg-blue-600 text-white hover:bg-blue-700 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <FileText className="w-3.5 h-3.5" />
            {loadingPaper ? "Generating Draft..." : "Preview Paper Package (19 Sections)"}
          </button>
          <a
            href={exportPaperPackageUrl("markdown", selectedId || undefined)}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            Download Paper .md
          </a>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-lg border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/30 text-xs text-red-700 dark:text-red-300">
          {error}
        </div>
      )}

      {loading ? (
        <div className="space-y-3">
          <div className="h-32 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse" />
          <div className="h-48 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse" />
        </div>
      ) : experiments.length === 0 ? (
        <div className="p-10 rounded-lg border border-dashed border-slate-200 dark:border-slate-800 text-center text-sm text-slate-500">
          No experiments logged yet. Visit the Evaluation Center to run your first experiment or 6-variant ablation study.
        </div>
      ) : (
        <div className="space-y-6">
          <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                <tr>
                  <th className="py-3 px-4 font-medium">Experiment</th>
                  <th className="py-3 px-3 font-medium">Dataset</th>
                  <th className="py-3 px-3 font-medium">Source / Split</th>
                  <th className="py-3 px-3 font-medium">Mode</th>
                  <th className="py-3 px-3 font-medium text-right">n / Runs / Seed</th>
                  <th className="py-3 px-3 font-medium">Timestamp</th>
                  <th className="py-3 px-4 font-medium text-right">Exports</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                {experiments.map((ex) => (
                  <tr
                    key={ex.id}
                    onClick={() => setSelectedId(ex.id)}
                    className={`cursor-pointer ${
                      selectedId === ex.id
                        ? "bg-blue-50/70 dark:bg-blue-950/20"
                        : "hover:bg-slate-50 dark:hover:bg-slate-800/40"
                    }`}
                  >
                    <td className="py-3 px-4 font-medium text-slate-900 dark:text-slate-100">
                      {ex.name}
                    </td>
                    <td className="py-3 px-3 font-mono">{ex.dataset_name}</td>
                    <td className="py-3 px-3 font-mono text-slate-500">
                      {ex.dataset_source || "synthetic_sanity"} / {ex.dataset_split || "sanity"}
                    </td>
                    <td className="py-3 px-3 font-mono">{ex.ablation_study ? "ablation (6)" : ex.mode}</td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums">
                      {ex.sample_size} / {ex.repeated_runs || 1} / {ex.random_seed ?? 42}
                    </td>
                    <td className="py-3 px-3 font-mono text-slate-500">
                      {new Date(ex.created_at).toLocaleString()}
                    </td>
                    <td className="py-3 px-4 text-right space-x-2 whitespace-nowrap">
                      <a
                        href={exportExperimentUrl(ex.id, "csv")}
                        onClick={(e) => e.stopPropagation()}
                        className="inline-flex items-center gap-1 text-blue-600 hover:underline"
                      >
                        <Download className="w-3 h-3" />
                        CSV
                      </a>
                      <a
                        href={exportExperimentUrl(ex.id, "json")}
                        onClick={(e) => e.stopPropagation()}
                        className="inline-flex items-center gap-1 text-blue-600 hover:underline"
                      >
                        JSON
                      </a>
                      <a
                        href={exportReproducibilityUrl(ex.id)}
                        onClick={(e) => e.stopPropagation()}
                        className="inline-flex items-center gap-1 text-blue-600 hover:underline"
                      >
                        Repro
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {selectedExp && (
            <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 dark:border-slate-800 pb-3">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                    Reproducibility &amp; Raw Outputs: {selectedExp.name}
                  </h2>
                  <p className="text-xs text-slate-500 font-mono">
                    License: {selectedExp.dataset_license || "Internal MIT"} · Version: {selectedExp.dataset_version || "1.0"} · Seed: {selectedExp.random_seed ?? 42}
                  </p>
                </div>
                <span className="text-xs font-mono text-slate-500">ID: {selectedExp.id}</span>
              </div>
              <pre className="p-3 rounded bg-slate-50 dark:bg-slate-950 text-xs font-mono overflow-x-auto">
                {JSON.stringify(JSON.parse(selectedExp.config_json || "{}"), null, 2)}
              </pre>
              {selectedMetrics.map((m) => {
                let details: Array<Record<string, unknown>> = [];
                try {
                  details = JSON.parse(m.details_json || "[]");
                } catch {
                  details = [];
                }
                return (
                  <div key={m.id} className="space-y-2">
                    <h3 className="text-xs font-semibold text-slate-800 dark:text-slate-200 font-mono">
                      {m.system_variant} · Faithfulness {(m.answer_faithfulness * 100).toFixed(1)}%
                      {(m.std_faithfulness || 0) > 0 && ` (SD ${(m.std_faithfulness! * 100).toFixed(1)}%)`}
                      {(m.ci_95_faithfulness || 0) > 0 && ` ±${((m.ci_95_faithfulness || 0) * 100).toFixed(1)}%`}
                      {" · "}Avg Latency {m.avg_response_time_ms} ms
                    </h3>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs border border-slate-200 dark:border-slate-800 rounded">
                        <thead className="bg-slate-50 dark:bg-slate-950 text-slate-500">
                          <tr>
                            <th className="py-2 px-3">Sample</th>
                            <th className="py-2 px-3">Question</th>
                            <th className="py-2 px-3">Status</th>
                            <th className="py-2 px-3 text-right">Support</th>
                            <th className="py-2 px-3 text-right">Faithfulness</th>
                            <th className="py-2 px-3 text-right">Latency</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                          {details.map((d, i) => (
                            <tr key={i}>
                              <td className="py-2 px-3 font-mono">{String(d.sampleId)}</td>
                              <td className="py-2 px-3 max-w-md truncate">{String(d.question)}</td>
                              <td className="py-2 px-3 font-mono">{String(d.status)}</td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums">
                                {(Number(d.supportRate || 0) * 100).toFixed(0)}%
                              </td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums">
                                {(Number(d.faithfulness || 0) * 100).toFixed(0)}%
                              </td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums">
                                {String(d.latencyMs)}ms
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Research Paper Package Preview */}
      {paperPkg && (
        <div className="p-6 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 dark:border-slate-800 pb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Research Paper Preparation Package (Generated from Stored DB Telemetry)
              </h2>
              <p className="text-xs text-slate-500 font-mono">
                Generated UTC: {paperPkg.generated_at_utc} · Embeddings: {paperPkg.runtime_modes?.embedding_mode} · Verifier: {paperPkg.runtime_modes?.verification_mode}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <a
                href={exportPaperPackageUrl("markdown", selectedId || undefined)}
                className="px-3 py-1.5 text-xs font-medium rounded border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800"
              >
                Download .md
              </a>
              <a
                href={exportPaperPackageUrl("json", selectedId || undefined)}
                className="px-3 py-1.5 text-xs font-medium rounded border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800"
              >
                Download .json
              </a>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border border-slate-200 dark:border-slate-800 rounded">
              <thead className="bg-slate-50 dark:bg-slate-950 text-slate-500">
                <tr>
                  <th className="py-2 px-3">Section</th>
                  <th className="py-2 px-3">Review Status</th>
                  <th className="py-2 px-3">Human Review Note</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {paperPkg.human_review_checklist.map((item) => (
                  <tr key={item.section}>
                    <td className="py-2 px-3 font-medium">{item.section}</td>
                    <td
                      className={`py-2 px-3 font-mono ${
                        item.status === "REVIEW_REQUIRED" ? "text-amber-600 dark:text-amber-400" : "text-emerald-600"
                      }`}
                    >
                      {item.status}
                    </td>
                    <td className="py-2 px-3 text-slate-600 dark:text-slate-400">{item.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="space-y-4">
            {paperPkg.sections.map((sec) => (
              <div key={sec.id} className="p-4 rounded border border-slate-200 dark:border-slate-800 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">{sec.title}</h3>
                  <span
                    className={`text-[11px] font-mono ${
                      sec.requires_human_review ? "text-amber-600 dark:text-amber-400" : "text-emerald-600"
                    }`}
                  >
                    {sec.requires_human_review ? "HUMAN REVIEW REQUIRED" : "GROUNDED FROM CODE / DB"}
                  </span>
                </div>
                <pre className="whitespace-pre-wrap font-sans text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                  {sec.content}
                </pre>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
