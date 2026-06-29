from fastapi import APIRouter, HTTPException

from app.config import settings
from app.schemas.models import RecommendRequest, RecommendResponse
from app.services.recommendation import DataRepository, RecommendationService

router = APIRouter()
service = RecommendationService()
repo = DataRepository()


@router.get("/users")
def list_demo_users(limit: int = 20):
    if not settings.sqlite_path.exists():
        return {"users": [], "message": "Demo database not built. Run ml/scripts/build_sqlite.py"}
    return {"users": repo.get_user_ids(limit)}


@router.get("/users/{user_id}/history")
def user_history(user_id: int, limit: int = 10):
    if not settings.sqlite_path.exists():
        raise HTTPException(status_code=503, detail="Database unavailable")
    return {"user_id": user_id, "history": repo.get_user_history(user_id, limit)}


@router.post("/{algorithm}", response_model=RecommendResponse)
def recommend(algorithm: str, body: RecommendRequest):
    if not settings.sqlite_path.exists():
        raise HTTPException(status_code=503, detail="Database unavailable")
    return service.recommend(algorithm, body.user_id, body.top_k, body.exclude_seen)
