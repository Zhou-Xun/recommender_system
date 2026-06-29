from fastapi import APIRouter, HTTPException, Query

from app.schemas.models import AlgorithmDetail, AlgorithmSummary
from app.services.content import ContentService

router = APIRouter()
content = ContentService()


@router.get("", response_model=list[AlgorithmSummary])
def list_algorithms(
    category: str | None = None,
    difficulty: str | None = None,
    dataset: str | None = None,
    q: str | None = None,
):
    items = content.list_algorithms()
    if category:
        items = [a for a in items if a.category == category]
    if difficulty:
        items = [a for a in items if a.difficulty == difficulty]
    if dataset:
        items = [a for a in items if dataset in a.datasets]
    if q:
        q_lower = q.lower()
        items = [
            a
            for a in items
            if q_lower in a.name.lower()
            or q_lower in a.name_en.lower()
            or q_lower in a.summary.lower()
            or any(q_lower in t.lower() for t in a.tags)
        ]
    return items


@router.get("/categories")
def list_categories():
    items = content.list_algorithms()
    cats: dict[str, int] = {}
    for a in items:
        cats[a.category] = cats.get(a.category, 0) + 1
    return [{"id": k, "count": v} for k, v in sorted(cats.items())]


@router.get("/{slug}", response_model=AlgorithmDetail)
def get_algorithm(slug: str):
    algo = content.get_algorithm(slug)
    if not algo:
        raise HTTPException(status_code=404, detail="Algorithm not found")
    return algo
