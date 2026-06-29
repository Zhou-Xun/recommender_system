from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import algorithms, compare, datasets, experiments, metrics, recommendations
from app.config import settings

app = FastAPI(
    title="Recommendation Algorithm Lab API",
    description="Teaching platform API for recommendation algorithms",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(algorithms.router, prefix="/api/algorithms", tags=["algorithms"])
app.include_router(datasets.router, prefix="/api/datasets", tags=["datasets"])
app.include_router(recommendations.router, prefix="/api/recommend", tags=["recommendations"])
app.include_router(experiments.router, prefix="/api/experiments", tags=["experiments"])
app.include_router(compare.router, prefix="/api/compare", tags=["compare"])
app.include_router(metrics.router, prefix="/api/metrics", tags=["metrics"])


@app.get("/api/health")
def health():
    return {"status": "ok", "sqlite_exists": settings.sqlite_path.exists()}
