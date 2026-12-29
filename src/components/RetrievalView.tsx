import React, { useState } from "react";
import { Search, Image as ImageIcon } from "lucide-react";
import { api } from "../lib/api";
import type { QueryAnalysis, RetrievalHit } from "../lib/types";

export const RetrievalView: React.FC = () => {
  const [query, setQuery] = useState("How does TrustRAG prevent hallucinations?");
  const [fusionMethod, setFusionMethod] = useState<"rrf" | "weighted">("rrf");
  const [topK, setTopK] = useState(5);
  const [mediaFile, setMediaFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{
    analysis: QueryAnalysis;
    semanticResults: RetrievalHit[];
    bm25Results: RetrievalHit[];
    hybridResults: RetrievalHit[];
    embeddingProvider: string;
    embeddingModel?: string;
    embeddingMode?: string;
    vectorDim?: number;
    retrievalLatencyMs?: number;
  } | null>(null);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      let inlineMedia: { data: string; mimeType: string } | undefined;
      if (mediaFile) {
        const buf = await mediaFile.arrayBuffer();
        const bytes = new Uint8Array(buf);
        let bin = "";
        for (let i = 0; i < bytes.byteLength; i++) bin += String.fromCharCode(bytes[i]);
        inlineMedia = {
          data: btoa(bin),
          mimeType: mediaFile.type || "image/png",
        };
      }
      const res = await api.hybridSearch({
        query,
        semanticTopK: topK,
        bm25TopK: topK,
        finalTopK: topK,
        fusionMethod,
        inlineMedia,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Retrieval search failed");
    } finally {
      setLoading(false);
    }
  };

  const renderColumn = (title: string, items: RetrievalHit[], scoreKey: "semanticScore" | "bm25Score" | "hybridScore") => (
    <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 flex flex-col">
      <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
        <h3 className="text-xs font-semibold text-slate-900 dark:text-slate-100">{title}</h3>
        <span className="text-xs font-mono text-slate-500">{items.length} hits</span>
      </div>
      <div className="divide-y divide-slate-100 dark:divide-slate-800/80">
        {items.length === 0 ? (
          <div className="p-6 text-xs text-slate-500 text-center">No results returned.</div>
        ) : (
          items.map((item) => (
            <div key={`${title}-${item.chunkId}`} className="p-4 space-y-1.5 text-xs">
              <div className="flex items-center justify-between gap-2 text-slate-500 font-mono">
                <span className="truncate font-medium text-slate-800 dark:text-slate-200">
                  #{item.rank} · {item.filename} (p.{item.pageNumber})
                </span>
                <span className="shrink-0 tabular-nums text-blue-600 dark:text-blue-400">
                  {item[scoreKey].toFixed(4)}
                </span>
              </div>
              <p className="text-slate-600 dark:text-slate-400 leading-relaxed line-clamp-4">
                {item.chunkText}
              </p>
            </div>
          ))
        )}
      </div>
    </div>
  );

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 dark:border-slate-800 pb-5">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
          Retrieval Analysis
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Inspect query normalization, keyword routing, dense semantic similarity (SentenceTransformers / FAISS CPU), BM25 Okapi scores, and hybrid fusion rankings.
        </p>
      </div>

      <form
        onSubmit={handleSearch}
        className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-4"
      >
        <div className="flex flex-wrap gap-3">
          <div className="flex-1 min-w-[260px]">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Enter query to test semantic, BM25, and hybrid ranking..."
              className="w-full px-3.5 py-2 text-sm rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            />
          </div>
          <select
            value={fusionMethod}
            onChange={(e) => setFusionMethod(e.target.value as "rrf" | "weighted")}
            className="px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
          >
            <option value="rrf">Reciprocal Rank Fusion (RRF)</option>
            <option value="weighted">Weighted Linear Fusion</option>
          </select>
          <input
            type="number"
            min={1}
            max={20}
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            className="w-20 px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            title="Top-K"
          />
          <label className="inline-flex items-center gap-1.5 px-3 py-2 text-xs rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 cursor-pointer">
            <ImageIcon className="w-3.5 h-3.5" />
            <span>{mediaFile ? mediaFile.name : "Multimodal Query Media"}</span>
            <input
              type="file"
              accept="image/*,audio/*"
              className="hidden"
              onChange={(e) => setMediaFile(e.target.files?.[0] || null)}
            />
          </label>
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium rounded-lg bg-blue-600 text-white hover:bg-blue-700 cursor-pointer"
          >
            <Search className="w-3.5 h-3.5" />
            {loading ? "Searching..." : "Run Hybrid Search"}
          </button>
        </div>
      </form>

      {error && (
        <div className="p-4 rounded-lg border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/30 text-xs text-red-700 dark:text-red-300">
          {error}
        </div>
      )}

      {!result ? (
        <div className="p-10 rounded-lg border border-dashed border-slate-200 dark:border-slate-800 text-center space-y-3">
          <p className="text-sm text-slate-600 dark:text-slate-400">
            Submit a query above to inspect Semantic Vector, BM25 Lexical, and Hybrid Fusion rankings side-by-side.
          </p>
          <div className="flex flex-wrap items-center justify-center gap-2 text-xs">
            {[
              "How does TrustRAG prevent hallucinations?",
              "How does hybrid retrieval combine semantic and BM25?",
              "What happens when evidence is insufficient?",
            ].map((sampleQ) => (
              <button
                key={sampleQ}
                type="button"
                onClick={() => setQuery(sampleQ)}
                className="px-3 py-1.5 rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-300 cursor-pointer"
              >
                {sampleQ}
              </button>
            ))}
          </div>
        </div>
      ) : (
        <>
          <div className="p-4 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 grid grid-cols-1 md:grid-cols-4 gap-4 text-xs">
            <div>
              <div className="text-slate-500">Normalized Query</div>
              <div className="mt-1 font-medium text-slate-900 dark:text-slate-100">
                {result.analysis.normalizedQuery}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Extracted Keywords</div>
              <div className="mt-1 font-mono text-slate-800 dark:text-slate-200">
                {result.analysis.keywords.join(", ") || "none"}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Query Route</div>
              <div className="mt-1 font-mono text-slate-800 dark:text-slate-200">
                {result.analysis.route} ({result.analysis.requiresMultiDoc ? "multi-doc" : "single-doc"})
              </div>
            </div>
            <div>
              <div className="text-slate-500">Embedding Mode &amp; Latency</div>
              <div className="mt-1 font-mono text-blue-600 dark:text-blue-400">
                {result.embeddingProvider} ({result.embeddingMode || "HASH_FALLBACK"})
              </div>
              <div className="mt-0.5 text-[11px] font-mono text-slate-500">
                {result.vectorDim ? `${result.vectorDim}d` : "—"} ·{" "}
                {result.retrievalLatencyMs !== undefined ? `${result.retrievalLatencyMs} ms` : "—"}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            {renderColumn("Semantic Vector Retrieval", result.semanticResults, "semanticScore")}
            {renderColumn("BM25 Lexical Retrieval", result.bm25Results, "bm25Score")}
            {renderColumn("Hybrid Ranked Evidence", result.hybridResults, "hybridScore")}
          </div>
        </>
      )}
    </div>
  );
};
