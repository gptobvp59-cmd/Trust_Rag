import React, { useEffect, useState } from "react";
import { CheckCircle2, AlertTriangle, XCircle, HelpCircle, ShieldCheck } from "lucide-react";
import { api } from "../lib/api";
import type { ClaimLabel, VerificationReport } from "../lib/types";

interface VerificationViewProps {
  selectedAnswerId: string | null;
}

export const VerificationView: React.FC<VerificationViewProps> = ({ selectedAnswerId }) => {
  const [answers, setAnswers] = useState<Array<{ id: string; query_text: string; status: string; created_at: string }>>([]);
  const [activeId, setActiveId] = useState<string>(selectedAnswerId || "");
  const [loadedAnswerText, setLoadedAnswerText] = useState<string>("");
  const [loadedReport, setLoadedReport] = useState<VerificationReport | null>(null);

  // Manual verifier workbench
  const [customQuery, setCustomQuery] = useState("How does TrustRAG handle insufficient evidence?");
  const [customAnswer, setCustomAnswer] = useState(
    "TrustRAG abstains after exceeding retry limits. It also uses quantum GPUs exclusively."
  );
  const [verifying, setVerifying] = useState(false);
  const [loadingRun, setLoadingRun] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .listAnswers()
      .then((r) => {
        setAnswers(r.answers);
        if (!activeId && r.answers.length > 0) {
          setActiveId(r.answers[0].id);
        }
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Failed to load saved runs.");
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
        setLoadedAnswerText(String(res.answer.final_answer || ""));
        if (res.report?.report_json) {
          setLoadedReport(JSON.parse(String(res.report.report_json)) as VerificationReport);
        } else {
          setLoadedReport(null);
        }
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Failed to load verification report.");
      })
      .finally(() => {
        setLoadingRun(false);
      });
  }, [activeId]);

  const handleVerifyCustom = async (e: React.FormEvent) => {
    e.preventDefault();
    setVerifying(true);
    setError(null);
    try {
      const res = await api.verifyAnswer({ query: customQuery, answerText: customAnswer });
      setLoadedAnswerText(customAnswer);
      setLoadedReport(res.report);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Verification failed");
    } finally {
      setVerifying(false);
    }
  };

  const renderLabelBadge = (label: ClaimLabel) => {
    if (label === "SUPPORTED") {
      return (
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-700 dark:text-emerald-400">
          <CheckCircle2 className="w-4 h-4" />
          SUPPORTED
        </span>
      );
    }
    if (label === "CONTRADICTED") {
      return (
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-red-700 dark:text-red-400">
          <XCircle className="w-4 h-4" />
          CONTRADICTED
        </span>
      );
    }
    if (label === "UNCERTAIN") {
      return (
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-amber-700 dark:text-amber-400">
          <HelpCircle className="w-4 h-4" />
          UNCERTAIN
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-rose-700 dark:text-rose-400">
        <AlertTriangle className="w-4 h-4" />
        UNSUPPORTED
      </span>
    );
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 dark:border-slate-800 pb-5">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
          Evidence Verification
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Inspect claim-by-claim Natural Language Inference (NLI) entailment, contradiction, and neutrality scores against retrieved evidence chunks.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left: Load Run or Verify Custom Answer */}
        <div className="space-y-5">
          <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-3">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Select Persisted Run
            </h2>
            <select
              value={activeId}
              onChange={(e) => setActiveId(e.target.value)}
              className="w-full px-3 py-2 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            >
              <option value="">Choose a saved query run...</option>
              {answers.map((a) => (
                <option key={a.id} value={a.id}>
                  [{a.status}] {a.query_text.slice(0, 55)}
                </option>
              ))}
            </select>
          </div>

          <form
            onSubmit={handleVerifyCustom}
            className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-3"
          >
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Verify Custom Candidate Answer
            </h2>
            <div>
              <label className="block text-xs text-slate-500 mb-1">Retrieval Query</label>
              <input
                type="text"
                value={customQuery}
                onChange={(e) => setCustomQuery(e.target.value)}
                className="w-full px-3 py-1.5 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-500 mb-1">Candidate Answer</label>
              <textarea
                rows={4}
                value={customAnswer}
                onChange={(e) => setCustomAnswer(e.target.value)}
                className="w-full px-3 py-2 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
            <button
              type="submit"
              disabled={verifying}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-medium rounded-lg bg-blue-600 text-white hover:bg-blue-700 cursor-pointer"
            >
              <ShieldCheck className="w-3.5 h-3.5" />
              {verifying ? "Verifying Claims..." : "Run Claim Verification"}
            </button>
            {error && <div className="text-xs text-red-600">{error}</div>}
          </form>
        </div>

        {/* Right: Report & Claims */}
        <div className="lg:col-span-2 space-y-5">
          {loadingRun ? (
            <div className="h-48 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse" />
          ) : !loadedReport ? (
            <div className="p-10 rounded-lg border border-dashed border-slate-200 dark:border-slate-800 text-center text-sm text-slate-500">
              Select a persisted run or submit a candidate answer on the left to inspect claim verification.
            </div>
          ) : (
            <>
              <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 dark:border-slate-800 pb-3">
                  <div>
                    <div className="text-xs text-slate-500">Overall Verification Report</div>
                    <div className="text-base font-semibold text-slate-900 dark:text-slate-100">
                      {loadedReport.overallStatus} · Faithfulness{" "}
                      <span className="font-mono tabular-nums">
                        {(loadedReport.overallFaithfulness * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>
                  <div className="text-right text-xs font-mono text-slate-500 space-y-0.5">
                    <div>Verifier: {loadedReport.verifierModel}</div>
                    <div>
                      Mode:{" "}
                      <span
                        className={
                          loadedReport.verificationMode === "MODEL"
                            ? "text-emerald-600 dark:text-emerald-400 font-semibold"
                            : "text-amber-600 dark:text-amber-400 font-semibold"
                        }
                      >
                        {loadedReport.verificationMode || "HEURISTIC_FALLBACK"}
                      </span>
                      {typeof loadedReport.conflictCount === "number" && loadedReport.conflictCount > 0 && (
                        <span className="ml-2 text-amber-600 dark:text-amber-400">
                          · {loadedReport.conflictCount} Conflict(s)
                        </span>
                      )}
                    </div>
                  </div>
                </div>
                <div className="grid grid-cols-4 gap-3 text-xs">
                  <div>
                    <span className="text-slate-500">Supported</span>
                    <div className="font-mono text-lg font-semibold text-emerald-600 tabular-nums">
                      {loadedReport.supportedCount}
                    </div>
                  </div>
                  <div>
                    <span className="text-slate-500">Contradicted</span>
                    <div className="font-mono text-lg font-semibold text-red-600 tabular-nums">
                      {loadedReport.contradictedCount}
                    </div>
                  </div>
                  <div>
                    <span className="text-slate-500">Unsupported</span>
                    <div className="font-mono text-lg font-semibold text-rose-600 tabular-nums">
                      {loadedReport.unsupportedCount}
                    </div>
                  </div>
                  <div>
                    <span className="text-slate-500">Uncertain</span>
                    <div className="font-mono text-lg font-semibold text-amber-600 tabular-nums">
                      {loadedReport.uncertainCount}
                    </div>
                  </div>
                </div>
                <div className="pt-2 border-t border-slate-100 dark:border-slate-800 text-xs text-slate-700 dark:text-slate-300">
                  <span className="font-medium text-slate-900 dark:text-slate-100">Answer Checked: </span>
                  {loadedAnswerText}
                </div>
              </div>

              <div className="space-y-3">
                {loadedReport.claims.map((c) => (
                  <div
                    key={c.claimIndex}
                    className="p-4 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-2.5 text-xs"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      {renderLabelBadge(c.label)}
                      <span className="font-mono text-slate-500 tabular-nums">
                        Claim #{c.claimIndex + 1} · Confidence {(c.confidence * 100).toFixed(0)}%
                      </span>
                    </div>
                    <p className="text-sm font-medium text-slate-900 dark:text-slate-100">
                      {c.claimText}
                    </p>
                    <div className="grid grid-cols-3 gap-3 pt-1 font-mono tabular-nums text-[11px]">
                      <div>
                        Entailment: {(c.entailmentScore * 100).toFixed(1)}%
                        <div className="h-1.5 mt-1 rounded bg-slate-100 dark:bg-slate-800 overflow-hidden">
                          <div
                            className="h-full bg-emerald-600"
                            style={{ width: `${Math.round(c.entailmentScore * 100)}%` }}
                          />
                        </div>
                      </div>
                      <div>
                        Contradiction: {(c.contradictionScore * 100).toFixed(1)}%
                        <div className="h-1.5 mt-1 rounded bg-slate-100 dark:bg-slate-800 overflow-hidden">
                          <div
                            className="h-full bg-red-600"
                            style={{ width: `${Math.round(c.contradictionScore * 100)}%` }}
                          />
                        </div>
                      </div>
                      <div>
                        Neutral: {(c.neutralScore * 100).toFixed(1)}%
                        <div className="h-1.5 mt-1 rounded bg-slate-100 dark:bg-slate-800 overflow-hidden">
                          <div
                            className="h-full bg-slate-500"
                            style={{ width: `${Math.round(c.neutralScore * 100)}%` }}
                          />
                        </div>
                      </div>
                    </div>
                    {c.hasConflict && (
                      <div className="px-3 py-1.5 rounded border border-amber-200 dark:border-amber-900 bg-amber-50 dark:bg-amber-950/30 text-amber-800 dark:text-amber-300 font-medium">
                        Conflicting Evidence Detected: retrieved sources both entail and contradict this claim.
                      </div>
                    )}
                    {c.classificationReason && (
                      <div className="text-[11px] text-slate-500 dark:text-slate-400">
                        Reason: {c.classificationReason}
                      </div>
                    )}
                    {c.supportingEvidence && (
                      <div className="pt-2 border-t border-slate-100 dark:border-slate-800 text-slate-600 dark:text-slate-400">
                        <span className="font-mono font-semibold text-emerald-700 dark:text-emerald-400">
                          Supporting Evidence ({c.sourceDocument || "Corpus"} p.{c.sourcePage || 1}):{" "}
                        </span>
                        {c.supportingEvidence}
                      </div>
                    )}
                    {c.contradictingEvidence && (
                      <div className="pt-2 border-t border-slate-100 dark:border-slate-800 text-slate-600 dark:text-slate-400">
                        <span className="font-mono font-semibold text-red-700 dark:text-red-400">
                          Contradicting Evidence:{" "}
                        </span>
                        {c.contradictingEvidence}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
