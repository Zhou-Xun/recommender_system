from typing import Any, Literal

from pydantic import BaseModel, Field


class AlgorithmSummary(BaseModel):
    slug: str
    name: str
    name_en: str
    category: str
    difficulty: Literal["beginner", "intermediate", "advanced", "expert"]
    datasets: list[str]
    tags: list[str] = Field(default_factory=list)
    demo_mode: Literal["live", "precomputed", "concept"] = "concept"
    summary: str


class FormulaBlock(BaseModel):
    title: str
    latex: str
    explanation: str


class CodeBlock(BaseModel):
    language: str
    title: str
    code: str
    file_ref: str | None = None


class FlowStep(BaseModel):
    id: str
    label: str
    description: str


class ChapterFormula(BaseModel):
    title: str | None = None
    latex: str
    explanation: str | None = None


class ChapterCode(BaseModel):
    title: str
    code: str
    language: str = "python"
    file_ref: str | None = None


class PrincipleChapter(BaseModel):
    step: int
    title: str
    body: str
    diagram: str | None = None
    latex: ChapterFormula | None = None
    code: ChapterCode | None = None


class AlgorithmDetail(AlgorithmSummary):
    intuition: str
    overview: str | None = None
    chapters: list[PrincipleChapter] = Field(default_factory=list)
    use_cases: list[str]
    assumptions: list[str]
    formulas: list[FormulaBlock] = Field(default_factory=list)
    flow_steps: list[FlowStep] = Field(default_factory=list)
    mermaid_flow: str | None = None
    architecture_diagram: str | None = None
    code_blocks: list[CodeBlock] = Field(default_factory=list)
    related: list[str] = Field(default_factory=list)
    complexity: str | None = None


class DatasetInfo(BaseModel):
    slug: str
    name: str
    description: str
    source_url: str
    license_note: str
    fields: list[dict[str, str]]
    applicable_algorithms: list[str]
    available_locally: bool = False


class RecommendRequest(BaseModel):
    user_id: int
    top_k: int = Field(default=10, ge=1, le=50)
    exclude_seen: bool = True


class RecommendItem(BaseModel):
    item_id: int
    title: str
    score: float
    reason: str | None = None


class RecommendResponse(BaseModel):
    algorithm: str
    user_id: int
    items: list[RecommendItem]
    latency_ms: float
    mode: Literal["live", "precomputed"]


class MetricValue(BaseModel):
    name: str
    value: float
    higher_is_better: bool = True


class ExperimentResult(BaseModel):
    algorithm: str
    dataset: str
    split: str
    metrics: list[MetricValue]
    training_config: dict[str, Any] = Field(default_factory=dict)
    training_curve: list[dict[str, float]] = Field(default_factory=list)
    sample_recommendations: list[dict[str, Any]] = Field(default_factory=list)
    is_precomputed: bool = True


class CompareRequest(BaseModel):
    algorithms: list[str]
    metrics: list[str] | None = None
    dataset: str = "movielens-1m"


class CompareResponse(BaseModel):
    dataset: str
    algorithms: list[str]
    rows: list[dict[str, Any]]
