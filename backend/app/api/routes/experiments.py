from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from backend.app.api.serializers import serialize_experiment
from backend.app.database.database import get_db
from backend.app.database.repositories import ExperimentRepository

router = APIRouter(prefix="/api/experiments", tags=["Experiments"])


@router.get("")
def list_all_experiments(db: Session = Depends(get_db)):
    exps = ExperimentRepository(db).list_experiments()
    return {"experiments": [serialize_experiment(e) for e in exps]}
