"""Initial TrustRAG schema creation.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-14
"""
from alembic import op
from sqlalchemy import text
from backend.app.database.migrations import BASE_TABLES_DDL

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    for ddl in BASE_TABLES_DDL:
        conn.execute(text(ddl))


def downgrade() -> None:
    conn = op.get_bind()
    for tbl in (
        "model_configurations",
        "evaluation_metrics",
        "evaluation_experiments",
        "correction_iterations",
        "verification_reports",
        "evidence_records",
        "claims",
        "retrieval_results",
        "generated_answers",
        "messages",
        "conversations",
        "document_chunks",
        "documents",
    ):
        conn.execute(text(f"DROP TABLE IF EXISTS {tbl}"))
