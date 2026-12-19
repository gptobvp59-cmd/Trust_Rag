"""Add research provenance, NLI conflict fields, generation/verification modes, and human evaluations.

Revision ID: 0002_research_validation_and_audit
Revises: 0001_initial_schema
Create Date: 2026-12-14
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect, text

revision = "0002_research_validation_and_audit"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)

    if "human_evaluations" not in inspector.get_table_names():
        op.create_table(
            "human_evaluations",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column(
                "experiment_id",
                sa.String(),
                sa.ForeignKey("evaluation_experiments.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("sample_id", sa.String(), nullable=False),
            sa.Column("system_variant", sa.String(), nullable=False),
            sa.Column("annotator", sa.String(), nullable=False, server_default="researcher"),
            sa.Column("faithfulness_score", sa.Float(), nullable=False),
            sa.Column("relevance_score", sa.Float(), nullable=False),
            sa.Column("hallucination_present", sa.Boolean(), nullable=False, server_default=sa.text("0")),
            sa.Column("notes", sa.Text(), nullable=False, server_default=""),
            sa.Column("created_at", sa.String(), nullable=False),
        )
        op.create_index("idx_human_eval_exp", "human_evaluations", ["experiment_id"])

    additions = {
        "documents": [
            sa.Column("embedding_mode", sa.String(), nullable=False, server_default="HASH_FALLBACK"),
            sa.Column("ocr_used", sa.Boolean(), nullable=False, server_default=sa.text("0")),
        ],
        "generated_answers": [
            sa.Column("generation_mode", sa.String(), nullable=False, server_default="LLM"),
            sa.Column("initial_report_json", sa.Text(), nullable=False, server_default="{}"),
        ],
        "claims": [
            sa.Column("has_conflict", sa.Boolean(), nullable=False, server_default=sa.text("0")),
            sa.Column("classification_reason", sa.Text(), nullable=False, server_default=""),
        ],
        "verification_reports": [
            sa.Column("verification_mode", sa.String(), nullable=False, server_default="HEURISTIC_FALLBACK"),
        ],
        "evaluation_experiments": [
            sa.Column("dataset_source", sa.String(), nullable=False, server_default="synthetic_sanity"),
            sa.Column("dataset_version", sa.String(), nullable=False, server_default="1.0"),
            sa.Column("dataset_license", sa.String(), nullable=False, server_default="Internal MIT"),
            sa.Column("dataset_split", sa.String(), nullable=False, server_default="sanity"),
            sa.Column("repeated_runs", sa.Integer(), nullable=False, server_default="1"),
        ],
        "evaluation_metrics": [
            sa.Column("num_runs", sa.Integer(), nullable=False, server_default="1"),
            sa.Column("ci_95_faithfulness", sa.Float(), nullable=False, server_default="0.0"),
            sa.Column("ci_95_support_rate", sa.Float(), nullable=False, server_default="0.0"),
            sa.Column("heuristic_metrics_json", sa.Text(), nullable=False, server_default="{}"),
        ],
    }

    for table_name, cols in additions.items():
        existing_cols = {c["name"] for c in inspector.get_columns(table_name)}
        with op.batch_alter_table(table_name) as batch_op:
            for col in cols:
                if col.name not in existing_cols:
                    batch_op.add_column(col)


def downgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    if "human_evaluations" in inspector.get_table_names():
        bind.execute(text("DROP INDEX IF EXISTS idx_human_eval_exp"))
        op.drop_table("human_evaluations")

    removals = {
        "documents": ["embedding_mode", "ocr_used"],
        "generated_answers": ["generation_mode", "initial_report_json"],
        "claims": ["has_conflict", "classification_reason"],
        "verification_reports": ["verification_mode"],
        "evaluation_experiments": [
            "dataset_source",
            "dataset_version",
            "dataset_license",
            "dataset_split",
            "repeated_runs",
        ],
        "evaluation_metrics": [
            "num_runs",
            "ci_95_faithfulness",
            "ci_95_support_rate",
            "heuristic_metrics_json",
        ],
    }

    for table_name, cols in removals.items():
        existing_cols = {c["name"] for c in inspector.get_columns(table_name)}
        with op.batch_alter_table(table_name) as batch_op:
            for col_name in cols:
                if col_name in existing_cols:
                    batch_op.drop_column(col_name)
