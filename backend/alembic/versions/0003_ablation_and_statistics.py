"""Add ablation study metadata, random seed, statistical summaries, and raw runs storage.

Revision ID: 0003_ablation_and_statistics
Revises: 0002_research_validation_and_audit
Create Date: 2026-12-14
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect

revision = "0003_ablation_and_statistics"
down_revision = "0002_research_validation_and_audit"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)

    additions = {
        "evaluation_experiments": [
            sa.Column("random_seed", sa.Integer(), nullable=False, server_default="42"),
            sa.Column("ablation_study", sa.Boolean(), nullable=False, server_default=sa.text("0")),
            sa.Column("statistical_analysis_json", sa.Text(), nullable=False, server_default="{}"),
            sa.Column("reproducibility_json", sa.Text(), nullable=False, server_default="{}"),
        ],
        "evaluation_metrics": [
            sa.Column("std_faithfulness", sa.Float(), nullable=False, server_default="0.0"),
            sa.Column("std_support_rate", sa.Float(), nullable=False, server_default="0.0"),
            sa.Column("ablation_config_json", sa.Text(), nullable=False, server_default="{}"),
            sa.Column("raw_runs_json", sa.Text(), nullable=False, server_default="[]"),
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

    removals = {
        "evaluation_experiments": [
            "random_seed",
            "ablation_study",
            "statistical_analysis_json",
            "reproducibility_json",
        ],
        "evaluation_metrics": [
            "std_faithfulness",
            "std_support_rate",
            "ablation_config_json",
            "raw_runs_json",
        ],
    }

    for table_name, cols in removals.items():
        existing_cols = {c["name"] for c in inspector.get_columns(table_name)}
        with op.batch_alter_table(table_name) as batch_op:
            for col_name in cols:
                if col_name in existing_cols:
                    batch_op.drop_column(col_name)
