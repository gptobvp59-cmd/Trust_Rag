import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple

LATEST_SCHEMA_VERSION = "0003_ablation_and_statistics"

BASE_TABLES_DDL = [
    """
    CREATE TABLE IF NOT EXISTS documents (
      id TEXT PRIMARY KEY,
      filename TEXT NOT NULL,
      file_type TEXT NOT NULL,
      file_size INTEGER NOT NULL,
      page_count INTEGER NOT NULL DEFAULT 1,
      chunk_count INTEGER NOT NULL DEFAULT 0,
      doc_hash TEXT NOT NULL,
      embedding_model TEXT NOT NULL,
      chunk_size INTEGER NOT NULL DEFAULT 500,
      chunk_overlap INTEGER NOT NULL DEFAULT 100,
      status TEXT NOT NULL DEFAULT 'processed',
      raw_text TEXT NOT NULL,
      created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(doc_hash)",
    """
    CREATE TABLE IF NOT EXISTS document_chunks (
      id TEXT PRIMARY KEY,
      document_id TEXT NOT NULL,
      chunk_index INTEGER NOT NULL,
      page_number INTEGER NOT NULL DEFAULT 1,
      chunk_text TEXT NOT NULL,
      token_count INTEGER NOT NULL,
      embedding_json TEXT NOT NULL,
      created_at TEXT NOT NULL,
      FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON document_chunks(document_id)",
    """
    CREATE TABLE IF NOT EXISTS conversations (
      id TEXT PRIMARY KEY,
      title TEXT NOT NULL,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
      id TEXT PRIMARY KEY,
      conversation_id TEXT NOT NULL,
      role TEXT NOT NULL,
      content TEXT NOT NULL,
      model TEXT,
      provider TEXT,
      answer_id TEXT,
      metadata_json TEXT,
      created_at TEXT NOT NULL,
      FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id)",
    """
    CREATE TABLE IF NOT EXISTS generated_answers (
      id TEXT PRIMARY KEY,
      query_text TEXT NOT NULL,
      normalized_query TEXT NOT NULL,
      initial_answer TEXT NOT NULL,
      final_answer TEXT NOT NULL,
      status TEXT NOT NULL,
      confidence REAL NOT NULL,
      provider TEXT NOT NULL,
      model TEXT NOT NULL,
      latency_ms INTEGER NOT NULL,
      iterations_count INTEGER NOT NULL DEFAULT 0,
      retrieval_attempts INTEGER NOT NULL DEFAULT 1,
      citations_json TEXT NOT NULL,
      query_analysis_json TEXT NOT NULL,
      created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS retrieval_results (
      id TEXT PRIMARY KEY,
      answer_id TEXT,
      query_text TEXT NOT NULL,
      chunk_id TEXT NOT NULL,
      document_id TEXT NOT NULL,
      filename TEXT NOT NULL,
      page_number INTEGER NOT NULL,
      semantic_score REAL NOT NULL,
      bm25_score REAL NOT NULL,
      hybrid_score REAL NOT NULL,
      rank_position INTEGER NOT NULL,
      fusion_method TEXT NOT NULL,
      created_at TEXT NOT NULL,
      FOREIGN KEY (answer_id) REFERENCES generated_answers(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_retrieval_answer ON retrieval_results(answer_id)",
    """
    CREATE TABLE IF NOT EXISTS claims (
      id TEXT PRIMARY KEY,
      answer_id TEXT NOT NULL,
      claim_index INTEGER NOT NULL,
      claim_text TEXT NOT NULL,
      verification_label TEXT NOT NULL,
      confidence REAL NOT NULL,
      entailment_score REAL NOT NULL,
      contradiction_score REAL NOT NULL,
      neutral_score REAL NOT NULL,
      source_document TEXT,
      source_page INTEGER,
      supporting_evidence TEXT,
      contradicting_evidence TEXT,
      created_at TEXT NOT NULL,
      FOREIGN KEY (answer_id) REFERENCES generated_answers(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_claims_answer ON claims(answer_id)",
    """
    CREATE TABLE IF NOT EXISTS evidence_records (
      id TEXT PRIMARY KEY,
      claim_id TEXT NOT NULL,
      chunk_id TEXT NOT NULL,
      document_id TEXT NOT NULL,
      filename TEXT NOT NULL,
      page_number INTEGER NOT NULL,
      excerpt TEXT NOT NULL,
      entailment_score REAL NOT NULL,
      contradiction_score REAL NOT NULL,
      neutral_score REAL NOT NULL,
      FOREIGN KEY (claim_id) REFERENCES claims(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS verification_reports (
      id TEXT PRIMARY KEY,
      answer_id TEXT NOT NULL,
      verifier_model TEXT NOT NULL,
      total_claims INTEGER NOT NULL,
      supported_count INTEGER NOT NULL,
      contradicted_count INTEGER NOT NULL,
      unsupported_count INTEGER NOT NULL,
      uncertain_count INTEGER NOT NULL,
      overall_faithfulness REAL NOT NULL,
      overall_status TEXT NOT NULL,
      report_json TEXT NOT NULL,
      created_at TEXT NOT NULL,
      FOREIGN KEY (answer_id) REFERENCES generated_answers(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS correction_iterations (
      id TEXT PRIMARY KEY,
      answer_id TEXT NOT NULL,
      iteration_number INTEGER NOT NULL,
      decision TEXT NOT NULL,
      reason TEXT NOT NULL,
      rewritten_query TEXT,
      additional_chunks_count INTEGER NOT NULL DEFAULT 0,
      candidate_answer TEXT NOT NULL,
      support_rate_before REAL NOT NULL,
      support_rate_after REAL NOT NULL,
      verification_summary_json TEXT NOT NULL,
      created_at TEXT NOT NULL,
      FOREIGN KEY (answer_id) REFERENCES generated_answers(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_iterations_answer ON correction_iterations(answer_id)",
    """
    CREATE TABLE IF NOT EXISTS evaluation_experiments (
      id TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      dataset_name TEXT NOT NULL,
      mode TEXT NOT NULL,
      sample_size INTEGER NOT NULL,
      top_k INTEGER NOT NULL,
      chunk_size INTEGER NOT NULL,
      verification_threshold REAL NOT NULL,
      max_iterations INTEGER NOT NULL,
      config_json TEXT NOT NULL,
      status TEXT NOT NULL,
      created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS evaluation_metrics (
      id TEXT PRIMARY KEY,
      experiment_id TEXT NOT NULL,
      system_variant TEXT NOT NULL,
      precision_at_k REAL NOT NULL,
      recall_at_k REAL NOT NULL,
      mrr REAL NOT NULL,
      ndcg REAL NOT NULL,
      answer_faithfulness REAL NOT NULL,
      claim_support_rate REAL NOT NULL,
      unsupported_claim_rate REAL NOT NULL,
      contradiction_rate REAL NOT NULL,
      answer_relevance REAL NOT NULL,
      abstention_rate REAL NOT NULL,
      correction_success_rate REAL NOT NULL,
      avg_response_time_ms REAL NOT NULL,
      is_ground_truth_based INTEGER NOT NULL DEFAULT 0,
      details_json TEXT NOT NULL,
      created_at TEXT NOT NULL,
      FOREIGN KEY (experiment_id) REFERENCES evaluation_experiments(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS model_configurations (
      id TEXT PRIMARY KEY,
      active_provider TEXT NOT NULL,
      gemini_model TEXT NOT NULL,
      groq_model TEXT NOT NULL,
      ollama_base_url TEXT NOT NULL,
      ollama_model TEXT NOT NULL,
      huggingface_model TEXT NOT NULL,
      embedding_model TEXT NOT NULL,
      verifier_model TEXT NOT NULL,
      semantic_top_k INTEGER NOT NULL,
      bm25_top_k INTEGER NOT NULL,
      final_top_k INTEGER NOT NULL,
      fusion_method TEXT NOT NULL,
      semantic_weight REAL NOT NULL,
      bm25_weight REAL NOT NULL,
      chunk_size INTEGER NOT NULL,
      chunk_overlap INTEGER NOT NULL,
      support_threshold REAL NOT NULL,
      contradiction_threshold REAL NOT NULL,
      min_claim_support_ratio REAL NOT NULL,
      max_correction_iterations INTEGER NOT NULL,
      max_retrieval_attempts INTEGER NOT NULL,
      updated_at TEXT NOT NULL
    )
    """,
]

V2_NEW_TABLES_DDL = [
    """
    CREATE TABLE IF NOT EXISTS human_evaluations (
      id TEXT PRIMARY KEY,
      experiment_id TEXT NOT NULL,
      sample_id TEXT NOT NULL,
      system_variant TEXT NOT NULL,
      annotator TEXT NOT NULL DEFAULT 'researcher',
      faithfulness_score REAL NOT NULL,
      relevance_score REAL NOT NULL,
      hallucination_present INTEGER NOT NULL DEFAULT 0,
      notes TEXT NOT NULL DEFAULT '',
      created_at TEXT NOT NULL,
      FOREIGN KEY (experiment_id) REFERENCES evaluation_experiments(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_human_eval_exp ON human_evaluations(experiment_id)",
]

V2_ALTER_COLUMNS: Dict[str, List[Tuple[str, str]]] = {
    "documents": [
        ("embedding_mode", "TEXT NOT NULL DEFAULT 'HASH_FALLBACK'"),
        ("ocr_used", "INTEGER NOT NULL DEFAULT 0"),
    ],
    "generated_answers": [
        ("generation_mode", "TEXT NOT NULL DEFAULT 'LLM'"),
        ("initial_report_json", "TEXT NOT NULL DEFAULT '{}'"),
    ],
    "claims": [
        ("has_conflict", "INTEGER NOT NULL DEFAULT 0"),
        ("classification_reason", "TEXT NOT NULL DEFAULT ''"),
    ],
    "verification_reports": [
        ("verification_mode", "TEXT NOT NULL DEFAULT 'HEURISTIC_FALLBACK'"),
    ],
    "evaluation_experiments": [
        ("dataset_source", "TEXT NOT NULL DEFAULT 'synthetic_sanity'"),
        ("dataset_version", "TEXT NOT NULL DEFAULT '1.0'"),
        ("dataset_license", "TEXT NOT NULL DEFAULT 'Internal MIT'"),
        ("dataset_split", "TEXT NOT NULL DEFAULT 'sanity'"),
        ("repeated_runs", "INTEGER NOT NULL DEFAULT 1"),
    ],
    "evaluation_metrics": [
        ("num_runs", "INTEGER NOT NULL DEFAULT 1"),
        ("ci_95_faithfulness", "REAL NOT NULL DEFAULT 0.0"),
        ("ci_95_support_rate", "REAL NOT NULL DEFAULT 0.0"),
        ("heuristic_metrics_json", "TEXT NOT NULL DEFAULT '{}'"),
    ],
}


V3_ALTER_COLUMNS: Dict[str, List[Tuple[str, str]]] = {
    "evaluation_experiments": [
        ("random_seed", "INTEGER NOT NULL DEFAULT 42"),
        ("ablation_study", "INTEGER NOT NULL DEFAULT 0"),
        ("statistical_analysis_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("reproducibility_json", "TEXT NOT NULL DEFAULT '{}'"),
    ],
    "evaluation_metrics": [
        ("std_faithfulness", "REAL NOT NULL DEFAULT 0.0"),
        ("std_support_rate", "REAL NOT NULL DEFAULT 0.0"),
        ("ablation_config_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("raw_runs_json", "TEXT NOT NULL DEFAULT '[]'"),
    ],
}


def _existing_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {r[1] for r in rows}


def apply_sqlite_migrations(db_path: str | Path) -> str:
    """Apply idempotent base + v2 + v3 schema migrations on a SQLite DB without data loss."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute("PRAGMA foreign_keys=ON")
        for ddl in BASE_TABLES_DDL:
            conn.execute(ddl)
        for ddl in V2_NEW_TABLES_DDL:
            conn.execute(ddl)
        for col_map in (V2_ALTER_COLUMNS, V3_ALTER_COLUMNS):
            for table, cols in col_map.items():
                existing = _existing_columns(conn, table)
                for col_name, col_def in cols:
                    if col_name not in existing:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")
        conn.execute("CREATE TABLE IF NOT EXISTS alembic_version (version_num VARCHAR(64) NOT NULL PRIMARY KEY)")
        conn.execute("DELETE FROM alembic_version")
        conn.execute("INSERT INTO alembic_version (version_num) VALUES (?)", (LATEST_SCHEMA_VERSION,))
        conn.commit()
    return LATEST_SCHEMA_VERSION


def downgrade_sqlite_v3_to_v2(db_path: str | Path) -> str:
    """Rollback v3 additions back to 0002_research_validation_and_audit."""
    path = Path(db_path)
    with sqlite3.connect(str(path)) as conn:
        conn.execute("PRAGMA foreign_keys=ON")
        for table, cols in V3_ALTER_COLUMNS.items():
            existing = _existing_columns(conn, table)
            for col_name, _ in cols:
                if col_name in existing:
                    conn.execute(f"ALTER TABLE {table} DROP COLUMN {col_name}")
        conn.execute("DELETE FROM alembic_version")
        conn.execute("INSERT INTO alembic_version (version_num) VALUES (?)", ("0002_research_validation_and_audit",))
        conn.commit()
    return "0002_research_validation_and_audit"


def downgrade_sqlite_v2_to_v1(db_path: str | Path) -> str:
    """Rollback v3+v2 additions back to 0001_initial_schema."""
    path = Path(db_path)
    with sqlite3.connect(str(path)) as conn:
        conn.execute("PRAGMA foreign_keys=ON")
        for table, cols in V3_ALTER_COLUMNS.items():
            existing = _existing_columns(conn, table)
            for col_name, _ in cols:
                if col_name in existing:
                    conn.execute(f"ALTER TABLE {table} DROP COLUMN {col_name}")
        conn.execute("DROP INDEX IF EXISTS idx_human_eval_exp")
        conn.execute("DROP TABLE IF EXISTS human_evaluations")
        for table, cols in V2_ALTER_COLUMNS.items():
            existing = _existing_columns(conn, table)
            for col_name, _ in cols:
                if col_name in existing:
                    conn.execute(f"ALTER TABLE {table} DROP COLUMN {col_name}")
        conn.execute("DELETE FROM alembic_version")
        conn.execute("INSERT INTO alembic_version (version_num) VALUES (?)", ("0001_initial_schema",))
        conn.commit()
    return "0001_initial_schema"
