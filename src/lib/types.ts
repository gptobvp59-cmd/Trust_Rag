export type NavSection =
  | "overview"
  | "chat"
  | "documents"
  | "retrieval"
  | "verification"
  | "correction"
  | "evaluation"
  | "experiments"
  | "settings"
  | "documentation";

export interface DashboardErrorClaim {
  id: string;
  answer_id: string;
  claim_text: string;
  label: string;
  has_conflict: boolean;
  contradiction_score: number;
  entailment_score: number;
  source_document: string | null;
  classification_reason: string;
}

export interface DashboardData {
  stats: {
    totalDocuments: number;
    totalChunks: number;
    totalQuestionsAnswered: number;
    verifiedClaims: number;
    contradictedClaims?: number;
    pureUnsupportedClaims?: number;
    unsupportedClaims: number;
    uncertainClaims: number;
    conflictClaims?: number;
    correctionAttempts: number;
    correctionSuccesses: number;
    abstentions: number;
    avgResponseTimeMs: number;
    experimentsCount: number;
    activeProvider: string;
    activeModel: string;
    embeddingModel: string;
    verifierModel: string;
    supportThreshold?: number;
    contradictionThreshold?: number;
    minClaimSupportRatio?: number;
    fusionMethod?: string;
    topK?: number;
  };
  recentAnswers: Array<{
    id: string;
    query_text: string;
    status: string;
    confidence: number;
    latency_ms: number;
    iterations_count: number;
    created_at: string;
  }>;
  latestExperiment: ExperimentRow | null;
  baselineVsTrustrag: EvaluationMetricRow[];
  latestAblation?: ExperimentRow | null;
  ablationMetrics?: EvaluationMetricRow[];
  errorAnalysis?: DashboardErrorClaim[];
  correctionAnalysis?: {
    totalIterations: number;
    decisionCounts: Record<string, number>;
    avgSupportDelta: number;
    totalAdditionalChunks: number;
  };
  datasets?: DatasetInfo[];
  recentExperiments?: ExperimentRow[];
}

export interface HealthStatus {
  status: string;
  backend?: string;
  database?: string;
  device?: string;
  geminiConfigured: boolean;
  groqConfigured: boolean;
  huggingfaceConfigured: boolean;
  activeProvider: string;
  embeddingModel?: string;
  embeddingMode?: string;
  verifierModel?: string;
  verificationMode?: string;
  authRequired?: boolean;
}

export interface DocumentItem {
  id: string;
  filename: string;
  file_type: string;
  file_size: number;
  page_count: number;
  chunk_count: number;
  doc_hash: string;
  embedding_model: string;
  embedding_mode?: string;
  ocr_used?: boolean;
  chunk_size: number;
  chunk_overlap: number;
  status: string;
  created_at: string;
}

export interface DocumentChunkItem {
  id: string;
  chunk_index: number;
  page_number: number;
  chunk_text: string;
  token_count: number;
  created_at: string;
}

export interface RetrievalHit {
  chunkId: string;
  documentId: string;
  filename: string;
  pageNumber: number;
  chunkIndex: number;
  chunkText: string;
  semanticScore: number;
  bm25Score: number;
  hybridScore: number;
  rank: number;
  fusionMethod: string;
}

export interface QueryAnalysis {
  originalQuery: string;
  normalizedQuery: string;
  keywords: string[];
  mainTopic: string;
  requiresMultiDoc: boolean;
  expandedQueries: string[];
  route: string;
}

export type ClaimLabel = "SUPPORTED" | "CONTRADICTED" | "UNSUPPORTED" | "UNCERTAIN";

export interface VerifiedClaim {
  claimIndex: number;
  claimText: string;
  label: ClaimLabel;
  confidence: number;
  entailmentScore: number;
  contradictionScore: number;
  neutralScore: number;
  sourceDocument: string | null;
  sourcePage: number | null;
  supportingEvidence: string | null;
  contradictingEvidence: string | null;
  hasConflict?: boolean;
  classificationReason?: string;
}

export interface VerificationReport {
  verifierModel: string;
  verificationMode?: "MODEL" | "HEURISTIC_FALLBACK" | string;
  totalClaims: number;
  supportedCount: number;
  contradictedCount: number;
  unsupportedCount: number;
  uncertainCount: number;
  conflictCount?: number;
  supportRate: number;
  overallFaithfulness: number;
  overallStatus: "VERIFIED" | "NEEDS_CORRECTION" | "INSUFFICIENT_EVIDENCE";
  claims: VerifiedClaim[];
}

export interface CorrectionIteration {
  iterationNumber: number;
  decision: "ACCEPT" | "RETRIEVE_AGAIN" | "REGENERATE" | "ABSTAIN";
  reason: string;
  rewrittenQuery: string | null;
  additionalChunksCount: number;
  candidateAnswer: string;
  supportRateBefore: number;
  supportRateAfter: number;
  verificationReport: VerificationReport;
}

export interface TrustRAGRunResult {
  answerId: string;
  query: string;
  queryAnalysis: QueryAnalysis;
  initialAnswer: string;
  finalAnswer: string;
  status: "ACCEPTED" | "CORRECTED" | "ABSTAINED";
  confidence: number;
  provider: string;
  model: string;
  generationMode?: "LLM" | "EXTRACTIVE_FALLBACK" | string;
  verificationMode?: "MODEL" | "HEURISTIC_FALLBACK" | string;
  latencyMs: number;
  iterationsCount: number;
  retrievalAttempts: number;
  evidence: RetrievalHit[];
  semanticResults: RetrievalHit[];
  bm25Results: RetrievalHit[];
  initialVerificationReport?: VerificationReport;
  verificationReport: VerificationReport;
  correctionHistory: CorrectionIteration[];
  groundingLinks: Array<{ title: string; uri: string }>;
  citations: Array<{ filename: string; pageNumber: number; chunkId: string; score: number }>;
}

export interface DatasetInfo {
  id: string;
  name: string;
  description: string;
  licenseNote: string;
  datasetSource?: string;
  datasetVersion?: string;
  datasetSplit?: string;
  isOfficial?: boolean;
  sampleCount: number;
}

export interface DatasetValidationResult {
  valid: boolean;
  errors: string[];
  warnings: string[];
  metadata: Record<string, unknown>;
  recordCount: number;
  groundTruthCoverage: number;
}

export interface StatisticalComparison {
  metric: string;
  baseline_variant: string;
  comparison_variant: string;
  n_pairs: number;
  alpha: number;
  mean_delta: number;
  std_delta: number;
  ci95_delta: number;
  cohens_dz: number;
  rank_biserial_r: number;
  statistically_significant: boolean;
  verdict: string;
  warnings: string[];
  primary_p_value: number;
  paired_t_test: {
    t_stat: number;
    df: number;
    p_value: number;
    cohens_dz: number;
    valid: boolean;
    note: string;
  };
  wilcoxon_signed_rank: {
    statistic: number;
    p_value: number;
    effect_size_r: number;
    effective_n: number;
    method: string;
    valid: boolean;
    note: string;
  };
  mcnemar_test?: {
    n01: number;
    n10: number;
    discordant: number;
    p_value: number;
    valid: boolean;
    note: string;
  } | null;
}

export interface ExperimentRow {
  id: string;
  name: string;
  dataset_name: string;
  dataset_source?: string;
  dataset_version?: string;
  dataset_license?: string;
  dataset_split?: string;
  mode: string;
  sample_size: number;
  repeated_runs?: number;
  random_seed?: number;
  ablation_study?: boolean;
  top_k: number;
  chunk_size: number;
  verification_threshold: number;
  max_iterations: number;
  config_json: string;
  statistical_analysis_json?: string;
  reproducibility_json?: string;
  status: string;
  created_at: string;
}

export interface EvaluationMetricRow {
  id: string;
  experiment_id: string;
  system_variant: string;
  precision_at_k: number;
  recall_at_k: number;
  mrr: number;
  ndcg: number;
  answer_faithfulness: number;
  claim_support_rate: number;
  unsupported_claim_rate: number;
  contradiction_rate: number;
  answer_relevance: number;
  abstention_rate: number;
  correction_success_rate: number;
  avg_response_time_ms: number;
  is_ground_truth_based: number;
  num_runs?: number;
  std_faithfulness?: number;
  std_support_rate?: number;
  ci_95_faithfulness?: number;
  ci_95_support_rate?: number;
  ablation_config_json?: string;
  raw_runs_json?: string;
  heuristic_metrics_json?: string;
  details_json: string;
  created_at: string;
}

export interface PaperPackageSection {
  id: string;
  title: string;
  requires_human_review: boolean;
  content: string;
}

export interface PaperPackageResponse {
  generated_at_utc: string;
  runtime_modes: Record<string, string>;
  human_review_checklist: Array<{ section: string; status: string; reason: string }>;
  references: Array<{ key: string; citation: string; needs_human_verification: boolean }>;
  sections: PaperPackageSection[];
  markdown: string;
}

export interface HumanEvaluationAnnotation {
  id: string;
  experiment_id: string;
  sample_id: string;
  system_variant: string;
  annotator: string;
  faithfulness_score: number;
  relevance_score: number;
  hallucination_present: boolean;
  notes: string;
  created_at: string;
}

export interface HumanEvaluationSummary {
  totalAnnotations: number;
  byVariant: Record<
    string,
    {
      count: number;
      avg_human_faithfulness: number;
      avg_human_relevance: number;
      human_hallucination_rate: number;
    }
  >;
  annotations: HumanEvaluationAnnotation[];
}

export interface ModelConfig {
  id: string;
  active_provider: string;
  gemini_model: string;
  groq_model: string;
  ollama_base_url: string;
  ollama_model: string;
  huggingface_model: string;
  embedding_model: string;
  verifier_model: string;
  semantic_top_k: number;
  bm25_top_k: number;
  final_top_k: number;
  fusion_method: string;
  semantic_weight: number;
  bm25_weight: number;
  chunk_size: number;
  chunk_overlap: number;
  support_threshold: number;
  contradiction_threshold: number;
  min_claim_support_ratio: number;
  max_correction_iterations: number;
  max_retrieval_attempts: number;
  updated_at: string;
}
