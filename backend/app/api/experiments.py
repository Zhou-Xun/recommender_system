from fastapi import APIRouter, HTTPException

from app.schemas.models import ExperimentResult
from app.services.content import ArtifactService

router = APIRouter()
artifacts = ArtifactService()


@router.get("")
def list_experiments():
    return {"algorithms": artifacts.list_experiments()}


@router.get("/{algorithm}", response_model=ExperimentResult)
def get_experiment(algorithm: str):
    exp = artifacts.get_experiment(algorithm)
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return exp
