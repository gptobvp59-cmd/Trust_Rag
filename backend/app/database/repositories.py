from typing import List, Optional
from sqlalchemy.orm import Session
from backend.app.database.models import (
    Document,
    DocumentChunk,
    GeneratedAnswer,
    EvaluationExperiment,
    EvaluationMetric,
)


class DocumentRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, doc_id: str) -> Optional[Document]:
        return self.db.query(Document).filter(Document.id == doc_id).first()

    def get_by_hash(self, doc_hash: str) -> Optional[Document]:
        return self.db.query(Document).filter(Document.doc_hash == doc_hash).first()

    def list_all(self) -> List[Document]:
        return self.db.query(Document).order_by(Document.created_at.desc()).all()

    def list_all_chunks(self) -> List[DocumentChunk]:
        return self.db.query(DocumentChunk).all()

    def delete(self, doc_id: str) -> bool:
        doc = self.get_by_id(doc_id)
        if not doc:
            return False
        self.db.delete(doc)
        self.db.commit()
        return True


class AnswerRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, answer_id: str) -> Optional[GeneratedAnswer]:
        return self.db.query(GeneratedAnswer).filter(GeneratedAnswer.id == answer_id).first()

    def list_recent(self, limit: int = 25) -> List[GeneratedAnswer]:
        return (
            self.db.query(GeneratedAnswer)
            .order_by(GeneratedAnswer.created_at.desc())
            .limit(limit)
            .all()
        )


class ExperimentRepository:
    def __init__(self, db: Session):
        self.db = db

    def list_experiments(self) -> List[EvaluationExperiment]:
        return (
            self.db.query(EvaluationExperiment)
            .order_by(EvaluationExperiment.created_at.desc())
            .all()
        )

    def get_metrics(self, experiment_id: str) -> List[EvaluationMetric]:
        return (
            self.db.query(EvaluationMetric)
            .filter(EvaluationMetric.experiment_id == experiment_id)
            .all()
        )
