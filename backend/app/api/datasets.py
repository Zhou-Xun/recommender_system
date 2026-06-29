from fastapi import APIRouter, HTTPException

from app.schemas.models import DatasetInfo
from app.services.content import ContentService

router = APIRouter()
content = ContentService()


@router.get("", response_model=list[DatasetInfo])
def list_datasets():
    return content.list_datasets()


@router.get("/{slug}", response_model=DatasetInfo)
def get_dataset(slug: str):
    ds = content.get_dataset(slug)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return ds
