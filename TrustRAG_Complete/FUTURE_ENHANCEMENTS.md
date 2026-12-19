# Future Enhancements

1. **Cross-Encoder Neural Reranking**: Add optional BGE-reranker-base stage between RRF fusion and top-k evidence selection on GPU environments.
2. **Fine-Tuned Domain NLI Verifiers**: Support domain-specific LoRA adapters for biomedical, legal, and financial claim verification.
3. **Distributed Vector Indexes**: Migrate FAISS CPU flat index to Qdrant or pgvector for million-scale multi-tenant corpora.
4. **Automated Citation Span Highlighting**: Character-offset span alignment inside PDF page viewers.
5. **Cloud GPU Batch Benchmarking**: Distributed evaluation pipelines over full HotpotQA (7,405 dev) and FEVER (19,998 dev) splits.
