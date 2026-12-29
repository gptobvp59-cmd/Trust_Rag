import sqlite3
import tempfile
import unittest
from pathlib import Path
from backend.app.database.migrations import (
    apply_sqlite_migrations,
    downgrade_sqlite_v2_to_v1,
    downgrade_sqlite_v3_to_v2,
)


class TestDatabaseMigrationsAndSecurity(unittest.TestCase):
    def test_fresh_migrations_create_schema_and_are_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "fresh.db"
            apply_sqlite_migrations(db_path)
            apply_sqlite_migrations(db_path)

            conn = sqlite3.connect(db_path)
            try:
                tables = {
                    row[0]
                    for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                self.assertIn("documents", tables)
                self.assertIn("document_chunks", tables)
                self.assertIn("human_evaluations", tables)
                self.assertIn("alembic_version", tables)
                ver = conn.execute("SELECT version_num FROM alembic_version").fetchone()[0]
                self.assertEqual(ver, "0003_ablation_and_statistics")
                exp_cols = {r[1] for r in conn.execute("PRAGMA table_info(evaluation_experiments)").fetchall()}
                self.assertIn("random_seed", exp_cols)
                self.assertIn("ablation_study", exp_cols)
                self.assertIn("statistical_analysis_json", exp_cols)
                self.assertIn("reproducibility_json", exp_cols)
            finally:
                conn.close()

    def test_v1_upgrade_preserves_existing_data_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_v1.db"
            conn = sqlite3.connect(db_path)
            try:
                conn.executescript(
                    """
                    CREATE TABLE documents (
                        id VARCHAR NOT NULL PRIMARY KEY,
                        filename VARCHAR NOT NULL,
                        file_type VARCHAR NOT NULL,
                        file_size INTEGER NOT NULL,
                        page_count INTEGER,
                        chunk_count INTEGER,
                        doc_hash VARCHAR NOT NULL,
                        embedding_model VARCHAR NOT NULL,
                        chunk_size INTEGER,
                        chunk_overlap INTEGER,
                        status VARCHAR,
                        raw_text TEXT NOT NULL,
                        created_at DATETIME
                    );
                    CREATE TABLE document_chunks (
                        id VARCHAR NOT NULL PRIMARY KEY,
                        document_id VARCHAR NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        page_number INTEGER,
                        chunk_text TEXT NOT NULL,
                        token_count INTEGER NOT NULL,
                        embedding_json TEXT NOT NULL,
                        created_at DATETIME,
                        FOREIGN KEY(document_id) REFERENCES documents (id) ON DELETE CASCADE
                    );
                    CREATE TABLE generated_answers (
                        id VARCHAR NOT NULL PRIMARY KEY,
                        query_text TEXT NOT NULL,
                        normalized_query TEXT NOT NULL,
                        initial_answer TEXT NOT NULL,
                        final_answer TEXT NOT NULL,
                        status VARCHAR NOT NULL,
                        confidence FLOAT NOT NULL,
                        provider VARCHAR NOT NULL,
                        model VARCHAR NOT NULL,
                        latency_ms INTEGER NOT NULL,
                        iterations_count INTEGER,
                        retrieval_attempts INTEGER,
                        citations_json TEXT,
                        query_analysis_json TEXT,
                        created_at DATETIME
                    );
                    CREATE TABLE claims (
                        id VARCHAR NOT NULL PRIMARY KEY,
                        answer_id VARCHAR NOT NULL,
                        claim_index INTEGER NOT NULL,
                        claim_text TEXT NOT NULL,
                        verification_label VARCHAR NOT NULL,
                        confidence FLOAT NOT NULL,
                        entailment_score FLOAT NOT NULL,
                        contradiction_score FLOAT NOT NULL,
                        neutral_score FLOAT NOT NULL,
                        source_document VARCHAR,
                        source_page INTEGER,
                        supporting_evidence TEXT,
                        contradicting_evidence TEXT,
                        created_at DATETIME
                    );
                    CREATE TABLE verification_reports (
                        id VARCHAR NOT NULL PRIMARY KEY,
                        answer_id VARCHAR NOT NULL,
                        verifier_model VARCHAR NOT NULL,
                        total_claims INTEGER NOT NULL,
                        supported_count INTEGER NOT NULL,
                        contradicted_count INTEGER NOT NULL,
                        unsupported_count INTEGER NOT NULL,
                        uncertain_count INTEGER NOT NULL,
                        overall_faithfulness FLOAT NOT NULL,
                        overall_status VARCHAR NOT NULL,
                        report_json TEXT NOT NULL,
                        created_at DATETIME
                    );
                    CREATE TABLE evaluation_experiments (
                        id VARCHAR NOT NULL PRIMARY KEY,
                        name VARCHAR NOT NULL,
                        dataset_name VARCHAR NOT NULL,
                        mode VARCHAR NOT NULL,
                        sample_size INTEGER NOT NULL,
                        top_k INTEGER NOT NULL,
                        chunk_size INTEGER NOT NULL,
                        verification_threshold FLOAT NOT NULL,
                        max_iterations INTEGER NOT NULL,
                        config_json TEXT NOT NULL,
                        status VARCHAR,
                        created_at DATETIME
                    );
                    CREATE TABLE evaluation_metrics (
                        id VARCHAR NOT NULL PRIMARY KEY,
                        experiment_id VARCHAR NOT NULL,
                        system_variant VARCHAR NOT NULL,
                        precision_at_k FLOAT NOT NULL,
                        recall_at_k FLOAT NOT NULL,
                        mrr FLOAT NOT NULL,
                        ndcg FLOAT NOT NULL,
                        answer_faithfulness FLOAT NOT NULL,
                        claim_support_rate FLOAT NOT NULL,
                        unsupported_claim_rate FLOAT NOT NULL,
                        contradiction_rate FLOAT NOT NULL,
                        answer_relevance FLOAT NOT NULL,
                        abstention_rate FLOAT NOT NULL,
                        correction_success_rate FLOAT NOT NULL,
                        avg_response_time_ms FLOAT NOT NULL,
                        is_ground_truth_based BOOLEAN,
                        details_json TEXT,
                        created_at DATETIME
                    );
                    INSERT INTO documents (id, filename, file_type, file_size, page_count, chunk_count, doc_hash, embedding_model, chunk_size, chunk_overlap, status, raw_text)
                    VALUES ('doc-1', 'existing.txt', 'txt', 100, 1, 1, 'abc123', 'all-MiniLM-L6-v2', 500, 100, 'processed', 'Preserved body.');
                    INSERT INTO document_chunks (id, document_id, chunk_index, page_number, chunk_text, token_count, embedding_json)
                    VALUES ('ch-1', 'doc-1', 0, 1, 'Preserved body.', 2, '[0.1, 0.2]');
                    """
                )
                conn.commit()
            finally:
                conn.close()

            apply_sqlite_migrations(db_path)

            conn = sqlite3.connect(db_path)
            try:
                conn.execute("PRAGMA foreign_keys = ON")
                doc_row = conn.execute(
                    "SELECT filename, embedding_mode, ocr_used FROM documents WHERE id = 'doc-1'"
                ).fetchone()
                self.assertEqual(doc_row[0], "existing.txt")
                self.assertEqual(doc_row[1], "HASH_FALLBACK")
                self.assertEqual(doc_row[2], 0)

                cols = {r[1] for r in conn.execute("PRAGMA table_info(evaluation_metrics)").fetchall()}
                self.assertIn("ci_95_faithfulness", cols)
                self.assertIn("heuristic_metrics_json", cols)

                # Test foreign key cascade delete
                conn.execute("DELETE FROM documents WHERE id = 'doc-1'")
                remaining = conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
                self.assertEqual(remaining, 0)
            finally:
                conn.close()

            # Backup & restore smoke check
            backup_path = Path(tmp) / "backup.db"
            src_conn = sqlite3.connect(db_path)
            dst_conn = sqlite3.connect(backup_path)
            src_conn.backup(dst_conn)
            src_conn.close()
            dst_conn.close()
            self.assertTrue(backup_path.exists())

            # Downgrade rollback check (v3 -> v2 -> v1)
            downgrade_sqlite_v3_to_v2(db_path)
            conn = sqlite3.connect(db_path)
            try:
                ver = conn.execute("SELECT version_num FROM alembic_version").fetchone()[0]
                self.assertEqual(ver, "0002_research_validation_and_audit")
            finally:
                conn.close()

            downgrade_sqlite_v2_to_v1(db_path)
            conn = sqlite3.connect(db_path)
            try:
                ver = conn.execute("SELECT version_num FROM alembic_version").fetchone()[0]
                self.assertEqual(ver, "0001_initial_schema")
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
