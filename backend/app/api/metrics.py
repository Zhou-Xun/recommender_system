from fastapi import APIRouter

from app.services.content import ArtifactService

router = APIRouter()
artifacts = ArtifactService()


@router.get("")
def get_metrics():
    return artifacts.get_metrics()


@router.get("/dataset-stats")
def get_dataset_stats():
    return artifacts.get_dataset_stats()
