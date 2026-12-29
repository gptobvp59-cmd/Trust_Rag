import React, { useEffect, useState } from "react";
import { Upload, Search, Trash2, RefreshCw, FileText, Database } from "lucide-react";
import { api } from "../lib/api";
import type { DocumentChunkItem, DocumentItem } from "../lib/types";

export const KnowledgeBaseView: React.FC = () => {
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [search, setSearch] = useState("");
  const [chunkSize, setChunkSize] = useState(500);
  const [chunkOverlap, setChunkOverlap] = useState(100);
  const [uploading, setUploading] = useState(false);
  const [progressMsg, setProgressMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loadingDocs, setLoadingDocs] = useState(true);
  const [selectedDoc, setSelectedDoc] = useState<{
    doc: DocumentItem & { raw_text: string };
    chunks: DocumentChunkItem[];
  } | null>(null);
  const [dragOver, setDragOver] = useState(false);

  const loadDocs = async (q = search) => {
    setLoadingDocs(true);
    try {
      const res = await api.listDocuments(q);
      setDocs(res.documents);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load documents");
    } finally {
      setLoadingDocs(false);
    }
  };

  useEffect(() => {
    loadDocs("");
  }, []);

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    setError(null);
    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      setProgressMsg(`Processing ${f.name} (${i + 1}/${files.length})...`);
      try {
        await api.uploadDocument(f, chunkSize, chunkOverlap);
      } catch (e) {
        setError(e instanceof Error ? e.message : `Failed to upload ${f.name}`);
      }
    }
    setProgressMsg(null);
    setUploading(false);
    await loadDocs();
  };

  const handleInspect = async (id: string) => {
    try {
      const detail = await api.getDocument(id);
      setSelectedDoc({ doc: detail.document, chunks: detail.chunks });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load document chunks");
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteDocument(id);
      if (selectedDoc?.doc.id === id) setSelectedDoc(null);
      await loadDocs();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to delete document");
    }
  };

  const handleReprocess = async (id: string) => {
    setProgressMsg("Re-chunking and re-indexing embeddings...");
    try {
      await api.reprocessDocument(id, chunkSize, chunkOverlap);
      await loadDocs();
      if (selectedDoc?.doc.id === id) await handleInspect(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to reprocess");
    } finally {
      setProgressMsg(null);
    }
  };

  const handleLoadSamples = async () => {
    setUploading(true);
    setProgressMsg("Indexing sample TrustRAG specification documents...");
    try {
      await api.ingestSamples();
      await loadDocs();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Sample ingestion failed");
    } finally {
      setUploading(false);
      setProgressMsg(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-5">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Knowledge Base
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Upload PDF, DOCX, TXT, Markdown, XLSX, or PPTX files for page-aware extraction, configurable chunking, and vector + BM25 indexing.
          </p>
        </div>
        <button
          onClick={handleLoadSamples}
          disabled={uploading}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-800 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Database className="w-3.5 h-3.5" />
          Load Sample Corpus
        </button>
      </div>

      {/* Chunking Controls & Dropzone */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            handleFiles(e.dataTransfer.files);
          }}
          className={`lg:col-span-2 p-6 rounded-lg border-2 border-dashed transition-colors flex flex-col items-center justify-center text-center ${
            dragOver
              ? "border-blue-500 bg-blue-50/50 dark:bg-blue-950/20"
              : "border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900"
          }`}
        >
          <Upload className="w-6 h-6 text-slate-400 mb-2" />
          <p className="text-sm font-medium text-slate-900 dark:text-slate-100">
            Drag and drop research documents here
          </p>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Supported: .pdf, .docx, .txt, .md, .xlsx, .pptx (max 25 MB)
          </p>
          <label className="mt-4 inline-flex items-center gap-2 px-4 py-2 text-xs font-medium rounded-lg bg-blue-600 text-white hover:bg-blue-700 cursor-pointer">
            Select Files
            <input
              type="file"
              multiple
              accept=".pdf,.docx,.txt,.md,.markdown,.xlsx,.pptx"
              className="hidden"
              onChange={(e) => handleFiles(e.target.files)}
            />
          </label>
          {progressMsg && (
            <p className="mt-3 text-xs font-mono text-blue-600 dark:text-blue-400">
              {progressMsg}
            </p>
          )}
        </div>

        <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-4">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Chunking Parameters
          </h2>
          <div>
            <label className="block text-xs text-slate-600 dark:text-slate-400 mb-1">
              Chunk Size (tokens)
            </label>
            <input
              type="number"
              min={80}
              max={2000}
              value={chunkSize}
              onChange={(e) => setChunkSize(Number(e.target.value))}
              className="w-full px-3 py-2 text-sm font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-600 dark:text-slate-400 mb-1">
              Chunk Overlap (tokens)
            </label>
            <input
              type="number"
              min={0}
              max={500}
              value={chunkOverlap}
              onChange={(e) => setChunkOverlap(Number(e.target.value))}
              className="w-full px-3 py-2 text-sm font-mono rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            />
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            SHA-256 hashing prevents duplicate uploads and preserves page numbers for citations.
          </p>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-lg border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/30 text-xs text-red-700 dark:text-red-300">
          {error}
        </div>
      )}

      {/* Search & Table */}
      <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900">
        <div className="p-4 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
          <div className="relative w-full sm:w-80">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
            <input
              type="text"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                loadDocs(e.target.value);
              }}
              placeholder="Search indexed filenames..."
              className="w-full pl-9 pr-3 py-1.5 text-sm rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            />
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 tabular-nums">
            {docs.length} document{docs.length === 1 ? "" : "s"} indexed
          </div>
        </div>

        {loadingDocs && docs.length === 0 ? (
          <div className="p-10 text-center text-sm text-slate-500 dark:text-slate-400">
            Loading indexed documents...
          </div>
        ) : docs.length === 0 ? (
          <div className="p-10 text-center text-sm text-slate-500 dark:text-slate-400">
            No documents indexed yet. Upload a file above or load the sample corpus.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                <tr>
                  <th className="py-3 px-4 font-medium">Document</th>
                  <th className="py-3 px-3 font-medium">Format</th>
                  <th className="py-3 px-3 font-medium text-right">Pages</th>
                  <th className="py-3 px-3 font-medium text-right">Chunks</th>
                  <th className="py-3 px-3 font-medium">Embedding</th>
                  <th className="py-3 px-3 font-medium">Status</th>
                  <th className="py-3 px-4 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                {docs.map((doc) => (
                  <tr key={doc.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    <td className="py-3 px-4 font-medium text-slate-900 dark:text-slate-100">
                      <button
                        onClick={() => handleInspect(doc.id)}
                        className="inline-flex items-center gap-2 hover:text-blue-600 dark:hover:text-blue-400 cursor-pointer text-left"
                      >
                        <FileText className="w-3.5 h-3.5 shrink-0 text-slate-400" />
                        <span>{doc.filename}</span>
                      </button>
                    </td>
                    <td className="py-3 px-3 font-mono text-slate-600 dark:text-slate-400">
                      {doc.file_type}
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums">{doc.page_count}</td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums">{doc.chunk_count}</td>
                    <td className="py-3 px-3 font-mono text-slate-500">
                      <div>{doc.embedding_model}</div>
                      {doc.embedding_mode && (
                        <div className="text-[11px] text-slate-400">
                          {doc.embedding_mode}{doc.ocr_used ? " · OCR" : ""}
                        </div>
                      )}
                    </td>
                    <td className="py-3 px-3 text-emerald-700 dark:text-emerald-400 font-medium">
                      {doc.status}
                    </td>
                    <td className="py-3 px-4 text-right space-x-2 whitespace-nowrap">
                      <button
                        onClick={() => handleReprocess(doc.id)}
                        title="Reprocess chunks"
                        className="inline-flex items-center gap-1 px-2 py-1 text-xs rounded border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
                      >
                        <RefreshCw className="w-3 h-3" />
                        Reprocess
                      </button>
                      <button
                        onClick={() => handleDelete(doc.id)}
                        title="Delete document"
                        className="inline-flex items-center gap-1 px-2 py-1 text-xs rounded border border-red-200 dark:border-red-900/60 text-red-700 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-950/30 cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" />
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Chunk Inspector */}
      {selectedDoc && (
        <div className="p-5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800 pb-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Chunk Inspector: {selectedDoc.doc.filename}
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 font-mono">
                SHA-256: {selectedDoc.doc.doc_hash.slice(0, 16)}... · {selectedDoc.chunks.length} chunks
              </p>
            </div>
            <button
              onClick={() => setSelectedDoc(null)}
              className="text-xs text-slate-500 hover:text-slate-900 dark:hover:text-slate-100 cursor-pointer"
            >
              Close
            </button>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 max-h-96 overflow-y-auto pr-1">
            {selectedDoc.chunks.map((c) => (
              <div
                key={c.id}
                className="p-3 rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 text-xs space-y-1.5"
              >
                <div className="flex items-center justify-between text-slate-500 font-mono">
                  <span>Chunk #{c.chunk_index + 1} · Page {c.page_number}</span>
                  <span>{c.token_count} tok</span>
                </div>
                <p className="text-slate-700 dark:text-slate-300 leading-relaxed">{c.chunk_text}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
