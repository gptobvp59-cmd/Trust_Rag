import React, { useEffect, useState } from "react";
import { Play, GitCommitHorizontal } from "lucide-react";
import { api } from "../lib/api";

interface CorrectionViewProps {
  selectedAnswerId: string | null;
}

export const CorrectionView: React.FC<CorrectionViewProps> = ({ selectedAnswerId }) => {
  const [answers, setAnswers] = useState<Array<{ id: string; query_text: string; status: string; iterations_count: number }>>([]);
  const [activeId, setActiveId] = useState<string>(selectedAnswerId || "");
  const [runDetail, setRunDetail] = useState<{
    answer: Record<string, unknown>;
    iterations: Array<Record<string, unknown>>;
    report: Record<string, unknown> | null;
  } | null>(null);
  const [newQuery, setNewQuery] = useState("");
  const [running, setRunning] = useState(false);
  const [loadingRun, setLoadingRun] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadList = async () => {
    const res = await api.listAnswers();
    setAnswers(res.answers);
    if (!activeId && res.answers.length > 0) {
      setActiveId(res.answers[0].id);
    }
  };

  useEffect(() => {
    loadList().catch((err) => {
      setError(err instanceof Error ? err.message : "Failed to load persisted correction runs.");
    });
  }, []);

  useEffect(() => {
    if (selectedAnswerId) setActiveId(selectedAnswerId);
  }, [selectedAnswerId]);

  useEffect(() => {
    if (!activeId) return;
    setLoadingRun(true);
    setError(null);
    api
      .getCorrectionRun(activeId)
      .then((res) => {
        setRunDetail({ answer: res.answer, iterations: res.iterations, report: res.report });
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Failed to load correction timeline.");
      })
      .finally(() => {
        setLoadingRun(false);
      });
  }, [activeId]);

  const handleRunNew = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newQuery.trim()) return;
    setRunning(true);
    setError(null);
    try {
      const res = await api.runQuery({ query: newQuery.trim(), adaptiveEnabled: true });
      await loadList();
      setActiveId(res.answerId);
      setNewQuery("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Adaptive correction failed");
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 dark:border-slate-800 pb-5">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
          Adaptive Correction
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Complete auditable timeline of initial generation, verification findings, query reformulation, additional retrieval, regeneration, and abstention decisions.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="p-4 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900">
          <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1.5">
            Inspect Persisted Correction Run
          </label>
          <select
            value={activeId}
            onChange={(e) => setActiveId(e.target.value)}
            className="w-full px-3 py-2 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
          >
            <option value="">Select run...</option>
            {answers.map((a) => (
              <option key={a.id} value={a.id}>
                [{a.status}] {a.query_text.slice(0, 50)} ({a.iterations_count} steps)
              </option>
            ))}
          </select>
        </div>

        <form
          onSubmit={handleRunNew}
          className="lg:col-span-2 p-4 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 flex flex-wrap items-end gap-3"
        >
          <div className="flex-1 min-w-[220px]">
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1.5">
              Execute New Adaptive Correction Pipeline
            </label>
            <input
              type="text"
              value={newQuery}
              onChange={(e) => setNewQuery(e.target.value)}
              placeholder="Ask a complex or unanswerable question to observe correction / abstention..."
              className="w-full px-3 py-2 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            />
          </div>
          <button
            type="submit"
            disabled={running}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium rounded-lg bg-blue-600 text-white hover:bg-blue-700 cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" />
            {running ? "Running Pipeline..." : "Run Correction"}
          </button>
          {error && <div className="w-full text-xs text-red-600">{error}</div>}
        </form>
      </div>

      {loadingRun ? (
        <div className="h-48 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse" />
      ) : !runDetail ? (
        <div className="p-10 rounded-lg border border-dashed border-slate-200 dark:border-slate-800 text-center text-sm text-slate-500">
          No correction run selected yet.
        </div>
      ) : (
        <div className="space-y-6">
          {/* Before & After Comparison */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-500">Initial Generated Answer</span>
                <span
                  className={`font-mono text-[11px] ${
                    String(runDetail.answer.generation_mode || "LLM") === "EXTRACTIVE_FALLBACK"
                      ? "text-amber-600 dark:text-amber-400 font-semibold"
                      : "text-slate-500"
                  }`}
                >
                  Mode: {String(runDetail.answer.generation_mode || "LLM")}
                </span>
              </div>
              <p className="text-sm text-slate-800 dark:text-slate-200 whitespace-pre-wrap leading-relaxed">
                {String(runDetail.answer.initial_answer || "")}
              </p>
            </div>
            <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-500">Final Output</span>
                <span className="font-mono font-semibold text-blue-600 dark:text-blue-400">
                  {String(runDetail.answer.status)} · Conf.{" "}
                  {(Number(runDetail.answer.confidence || 0) * 100).toFixed(0)}%
                </span>
              </div>
              <p className="text-sm text-slate-900 dark:text-slate-100 whitespace-pre-wrap leading-relaxed">
                {String(runDetail.answer.final_answer || "")}
              </p>
            </div>
          </div>

          {/* Initial vs Final Verification Report */}
          {(() => {
            let initRep: Record<string, unknown> | null = null;
            let finalRep: Record<string, unknown> | null = null;
            try {
              initRep = runDetail.answer.initial_report_json
                ? JSON.parse(String(runDetail.answer.initial_report_json))
                : null;
            } catch {
              initRep = null;
            }
            try {
              finalRep = runDetail.report?.report_json
                ? JSON.parse(String(runDetail.report.report_json))
                : null;
            } catch {
              finalRep = null;
            }
            if (!initRep && !finalRep) return null;
            return (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                <div className="p-4 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-1.5">
                  <div className="font-semibold text-slate-500">Initial Verification Snapshot</div>
                  {initRep && Object.keys(initRep).length > 0 ? (
                    <div className="font-mono text-slate-800 dark:text-slate-200 space-y-1">
                      <div>
                        Status: {String(initRep.overallStatus || "—")} · Support:{" "}
                        {(Number(initRep.supportRate || 0) * 100).toFixed(1)}% · Faithfulness:{" "}
                        {(Number(initRep.overallFaithfulness || 0) * 100).toFixed(1)}%
                      </div>
                      <div className="text-[11px] text-slate-500">
                        Supported {String(initRep.supportedCount ?? 0)} / {String(initRep.totalClaims ?? 0)} ·
                        Contradicted {String(initRep.contradictedCount ?? 0)} · Mode:{" "}
                        {String(initRep.verificationMode || "HEURISTIC_FALLBACK")}
                      </div>
                    </div>
                  ) : (
                    <div className="text-slate-500">No initial verification snapshot recorded.</div>
                  )}
                </div>
                <div className="p-4 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-1.5">
                  <div className="font-semibold text-slate-500">Final Verification Snapshot</div>
                  {finalRep ? (
                    <div className="font-mono text-slate-800 dark:text-slate-200 space-y-1">
                      <div>
                        Status: {String(finalRep.overallStatus || "—")} · Support:{" "}
                        {(Number(finalRep.supportRate || 0) * 100).toFixed(1)}% · Faithfulness:{" "}
                        {(Number(finalRep.overallFaithfulness || 0) * 100).toFixed(1)}%
                      </div>
                      <div className="text-[11px] text-slate-500">
                        Supported {String(finalRep.supportedCount ?? 0)} / {String(finalRep.totalClaims ?? 0)} ·
                        Contradicted {String(finalRep.contradictedCount ?? 0)} · Mode:{" "}
                        {String(finalRep.verificationMode || "HEURISTIC_FALLBACK")}
                      </div>
                    </div>
                  ) : (
                    <div className="text-slate-500">No final report available.</div>
                  )}
                </div>
              </div>
            );
          })()}

          {/* Iteration Timeline */}
          <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-4">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Iteration Audit Timeline ({runDetail.iterations.length} recorded decision steps)
            </h2>
            {runDetail.iterations.length === 0 ? (
              <p className="text-xs text-slate-500">No iteration steps recorded for this run.</p>
            ) : (
              <div className="space-y-4">
                {runDetail.iterations.map((it, idx) => (
                  <div
                    key={String(it.id || idx)}
                    className="p-4 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 space-y-2 text-xs"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="inline-flex items-center gap-2 font-semibold text-slate-900 dark:text-slate-100">
                        <GitCommitHorizontal className="w-4 h-4 text-blue-600" />
                        <span>
                          Iteration {String(it.iteration_number)} · Decision: {String(it.decision)}
                        </span>
                      </div>
                      <span className="font-mono tabular-nums text-slate-500">
                        Support {(Number(it.support_rate_before) * 100).toFixed(0)}% →{" "}
                        {(Number(it.support_rate_after) * 100).toFixed(0)}%
                      </span>
                    </div>
                    <p className="text-slate-700 dark:text-slate-300">{String(it.reason)}</p>
                    {Boolean(it.rewritten_query) && (
                      <div className="font-mono text-blue-600 dark:text-blue-400">
                        Rewritten Query: {String(it.rewritten_query)} (+{String(it.additional_chunks_count)} chunks)
                      </div>
                    )}
                    <div className="pt-2 border-t border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400">
                      <span className="font-medium">Candidate Output: </span>
                      {String(it.candidate_answer).slice(0, 350)}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
