import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, Boolean, Index
from sqlalchemy.orm import relationship
from backend.app.database.database import Base


def _now():
    return datetime.now(timezone.utc)


def _uuid():
    return str(uuid.uuid4())


class Document(Base):
    __tablename__ = "documents"
    id = Column(String, primary_key=True, default=_uuid)
    filename = Column(String, nullable=False)
    file_type = Column(String, nullable=False)
    file_size = Column(Integer, nullable=False)
    page_count = Column(Integer, default=1)
    chunk_count = Column(Integer, default=0)
    doc_hash = Column(String, nullable=False, index=True)
    embedding_model = Column(String, nullable=False)
    embedding_mode = Column(String, default="HASH_FALLBACK")
    chunk_size = Column(Integer, default=500)
    chunk_overlap = Column(Integer, default=100)
    status = Column(String, default="processed")
    ocr_used = Column(Boolean, default=False)
    raw_text = Column(Text, nullable=False)
    created_at = Column(DateTime, default=_now)
    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    id = Column(String, primary_key=True, default=_uuid)
    document_id = Column(String, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    page_number = Column(Integer, default=1)
    chunk_text = Column(Text, nullable=False)
    token_count = Column(Integer, nullable=False)
    embedding_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=_now)
    document = relationship("Document", back_populates="chunks")


class Conversation(Base):
    __tablename__ = "conversations"
    id = Column(String, primary_key=True, default=_uuid)
    title = Column(String, nullable=False)
    created_at = Column(DateTime, default=_now)
    updated_at = Column(DateTime, default=_now)


class Message(Base):
    __tablename__ = "messages"
    id = Column(String, primary_key=True, default=_uuid)
    conversation_id = Column(String, ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    role = Column(String, nullable=False)
    content = Column(Text, nullable=False)
    model = Column(String)
    provider = Column(String)
    answer_id = Column(String)
    metadata_json = Column(Text, default="{}")
    created_at = Column(DateTime, default=_now)


class GeneratedAnswer(Base):
    __tablename__ = "generated_answers"
    id = Column(String, primary_key=True, default=_uuid)
    query_text = Column(Text, nullable=False)
    normalized_query = Column(Text, nullable=False)
    initial_answer = Column(Text, nullable=False)
    final_answer = Column(Text, nullable=False)
    status = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    provider = Column(String, nullable=False)
    model = Column(String, nullable=False)
    generation_mode = Column(String, default="LLM")
    latency_ms = Column(Integer, nullable=False)
    iterations_count = Column(Integer, default=0)
    retrieval_attempts = Column(Integer, default=1)
    citations_json = Column(Text, default="[]")
    query_analysis_json = Column(Text, default="{}")
    initial_report_json = Column(Text, default="{}")
    created_at = Column(DateTime, default=_now)


class RetrievalResult(Base):
    __tablename__ = "retrieval_results"
    id = Column(String, primary_key=True, default=_uuid)
    answer_id = Column(String, ForeignKey("generated_answers.id", ondelete="CASCADE"), index=True)
    query_text = Column(Text, nullable=False)
    chunk_id = Column(String, nullable=False)
    document_id = Column(String, nullable=False)
    filename = Column(String, nullable=False)
    page_number = Column(Integer, nullable=False)
    semantic_score = Column(Float, nullable=False)
    bm25_score = Column(Float, nullable=False)
    hybrid_score = Column(Float, nullable=False)
    rank_position = Column(Integer, nullable=False)
    fusion_method = Column(String, nullable=False)
    created_at = Column(DateTime, default=_now)


class Claim(Base):
    __tablename__ = "claims"
    id = Column(String, primary_key=True, default=_uuid)
    answer_id = Column(String, ForeignKey("generated_answers.id", ondelete="CASCADE"), nullable=False, index=True)
    claim_index = Column(Integer, nullable=False)
    claim_text = Column(Text, nullable=False)
    verification_label = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    entailment_score = Column(Float, nullable=False)
    contradiction_score = Column(Float, nullable=False)
    neutral_score = Column(Float, nullable=False)
    source_document = Column(String)
    source_page = Column(Integer)
    supporting_evidence = Column(Text)
    contradicting_evidence = Column(Text)
    has_conflict = Column(Boolean, default=False)
    classification_reason = Column(Text, default="")
    created_at = Column(DateTime, default=_now)


class EvidenceRecord(Base):
    __tablename__ = "evidence_records"
    id = Column(String, primary_key=True, default=_uuid)
    claim_id = Column(String, ForeignKey("claims.id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_id = Column(String, nullable=False)
    document_id = Column(String, nullable=False)
    filename = Column(String, nullable=False)
    page_number = Column(Integer, nullable=False)
    excerpt = Column(Text, nullable=False)
    entailment_score = Column(Float, nullable=False)
    contradiction_score = Column(Float, nullable=False)
    neutral_score = Column(Float, nullable=False)


class VerificationReport(Base):
    __tablename__ = "verification_reports"
    id = Column(String, primary_key=True, default=_uuid)
    answer_id = Column(String, ForeignKey("generated_answers.id", ondelete="CASCADE"), nullable=False)
    verifier_model = Column(String, nullable=False)
    verification_mode = Column(String, default="HEURISTIC_FALLBACK")
    total_claims = Column(Integer, nullable=False)
    supported_count = Column(Integer, nullable=False)
    contradicted_count = Column(Integer, nullable=False)
    unsupported_count = Column(Integer, nullable=False)
    uncertain_count = Column(Integer, nullable=False)
    overall_faithfulness = Column(Float, nullable=False)
    overall_status = Column(String, nullable=False)
    report_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=_now)


class CorrectionIteration(Base):
    __tablename__ = "correction_iterations"
    id = Column(String, primary_key=True, default=_uuid)
    answer_id = Column(String, ForeignKey("generated_answers.id", ondelete="CASCADE"), nullable=False, index=True)
    iteration_number = Column(Integer, nullable=False)
    decision = Column(String, nullable=False)
    reason = Column(Text, nullable=False)
    rewritten_query = Column(Text)
    additional_chunks_count = Column(Integer, default=0)
    candidate_answer = Column(Text, nullable=False)
    support_rate_before = Column(Float, nullable=False)
    support_rate_after = Column(Float, nullable=False)
    verification_summary_json = Column(Text, default="{}")
    created_at = Column(DateTime, default=_now)


class EvaluationExperiment(Base):
    __tablename__ = "evaluation_experiments"
    id = Column(String, primary_key=True, default=_uuid)
    name = Column(String, nullable=False)
    dataset_name = Column(String, nullable=False)
    dataset_source = Column(String, default="synthetic_sanity")
    dataset_version = Column(String, default="1.0")
    dataset_license = Column(String, default="Internal MIT")
    dataset_split = Column(String, default="sanity")
    mode = Column(String, nullable=False)
    sample_size = Column(Integer, nullable=False)
    repeated_runs = Column(Integer, default=1)
    random_seed = Column(Integer, default=42)
    ablation_study = Column(Boolean, default=False)
    top_k = Column(Integer, nullable=False)
    chunk_size = Column(Integer, nullable=False)
    verification_threshold = Column(Float, nullable=False)
    max_iterations = Column(Integer, nullable=False)
    config_json = Column(Text, nullable=False)
    statistical_analysis_json = Column(Text, default="{}")
    reproducibility_json = Column(Text, default="{}")
    status = Column(String, default="completed")
    created_at = Column(DateTime, default=_now)


class EvaluationMetric(Base):
    __tablename__ = "evaluation_metrics"
    id = Column(String, primary_key=True, default=_uuid)
    experiment_id = Column(String, ForeignKey("evaluation_experiments.id", ondelete="CASCADE"), nullable=False)
    system_variant = Column(String, nullable=False)
    precision_at_k = Column(Float, nullable=False)
    recall_at_k = Column(Float, nullable=False)
    mrr = Column(Float, nullable=False)
    ndcg = Column(Float, nullable=False)
    answer_faithfulness = Column(Float, nullable=False)
    claim_support_rate = Column(Float, nullable=False)
    unsupported_claim_rate = Column(Float, nullable=False)
    contradiction_rate = Column(Float, nullable=False)
    answer_relevance = Column(Float, nullable=False)
    abstention_rate = Column(Float, nullable=False)
    correction_success_rate = Column(Float, nullable=False)
    avg_response_time_ms = Column(Float, nullable=False)
    is_ground_truth_based = Column(Boolean, default=False)
    num_runs = Column(Integer, default=1)
    std_faithfulness = Column(Float, default=0.0)
    std_support_rate = Column(Float, default=0.0)
    ci_95_faithfulness = Column(Float, default=0.0)
    ci_95_support_rate = Column(Float, default=0.0)
    ablation_config_json = Column(Text, default="{}")
    raw_runs_json = Column(Text, default="[]")
    heuristic_metrics_json = Column(Text, default="{}")
    details_json = Column(Text, default="[]")
    created_at = Column(DateTime, default=_now)


class HumanEvaluation(Base):
    __tablename__ = "human_evaluations"
    id = Column(String, primary_key=True, default=_uuid)
    experiment_id = Column(String, ForeignKey("evaluation_experiments.id", ondelete="CASCADE"), nullable=False, index=True)
    sample_id = Column(String, nullable=False)
    system_variant = Column(String, nullable=False)
    annotator = Column(String, default="researcher")
    faithfulness_score = Column(Float, nullable=False)
    relevance_score = Column(Float, nullable=False)
    hallucination_present = Column(Boolean, default=False)
    notes = Column(Text, default="")
    created_at = Column(DateTime, default=_now)


class ModelConfiguration(Base):
    __tablename__ = "model_configurations"
    id = Column(String, primary_key=True, default="default")
    active_provider = Column(String, default="ollama")
    gemini_model = Column(String, default="gemini-3.5-flash-lite")
    groq_model = Column(String, default="llama-3.1-8b-instant")
    ollama_base_url = Column(String, default="http://localhost:11434")
    ollama_model = Column(String, default="qwen2.5:0.5b")
    huggingface_model = Column(String, default="Qwen/Qwen2.5-1.5B-Instruct")
    embedding_model = Column(String, default="sentence-transformers/all-MiniLM-L6-v2")
    verifier_model = Column(String, default="cross-encoder/nli-deberta-v3-small")
    semantic_top_k = Column(Integer, default=5)
    bm25_top_k = Column(Integer, default=5)
    final_top_k = Column(Integer, default=5)
    fusion_method = Column(String, default="rrf")
    semantic_weight = Column(Float, default=0.6)
    bm25_weight = Column(Float, default=0.4)
    chunk_size = Column(Integer, default=500)
    chunk_overlap = Column(Integer, default=100)
    support_threshold = Column(Float, default=0.65)
    contradiction_threshold = Column(Float, default=0.55)
    min_claim_support_ratio = Column(Float, default=0.70)
    max_correction_iterations = Column(Integer, default=2)
    max_retrieval_attempts = Column(Integer, default=3)
    updated_at = Column(DateTime, default=_now)

