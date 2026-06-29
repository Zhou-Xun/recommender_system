from fastapi import APIRouter, HTTPException

from app.schemas.models import CompareRequest, CompareResponse
from app.services.content import ArtifactService, ContentService

router = APIRouter()
artifacts = ArtifactService()
content = ContentService()


@router.post("", response_model=CompareResponse)
def compare(body: CompareRequest):
    if not body.algorithms:
        raise HTTPException(status_code=400, detail="At least one algorithm required")
    rows = artifacts.get_compare_data(body.algorithms, body.dataset)
    if body.metrics:
        filtered = []
        for row in rows:
            filtered.append({"algorithm": row["algorithm"], **{m: row.get(m) for m in body.metrics if m in row}})
        rows = filtered
    names = {a.slug: a.name for a in content.list_algorithms()}
    for row in rows:
        row["algorithm_name"] = names.get(row["algorithm"], row["algorithm"])
    return CompareResponse(dataset=body.dataset, algorithms=body.algorithms, rows=rows)
