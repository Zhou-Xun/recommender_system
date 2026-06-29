import json
from pathlib import Path

from app.config import settings
from app.schemas.models import AlgorithmDetail, AlgorithmSummary, DatasetInfo, ExperimentResult


def _read_json(path: Path) -> dict | list:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


class ContentService:
    def __init__(self) -> None:
        self.algorithms_dir = settings.content_dir / "algorithms"
        self.datasets_dir = settings.content_dir / "datasets"
        self.catalog_path = settings.content_dir / "catalog.json"

    def list_algorithms(self) -> list[AlgorithmSummary]:
        catalog = _read_json(self.catalog_path)
        return [AlgorithmSummary(**item) for item in catalog["algorithms"]]

    def get_algorithm(self, slug: str) -> AlgorithmDetail | None:
        path = self.algorithms_dir / f"{slug}.json"
        if not path.exists():
            return None
        return AlgorithmDetail(**_read_json(path))

    def list_datasets(self) -> list[DatasetInfo]:
        items: list[DatasetInfo] = []
        for path in sorted(self.datasets_dir.glob("*.json")):
            data = _read_json(path)
            data["available_locally"] = self._dataset_available(data["slug"])
            items.append(DatasetInfo(**data))
        return items

    def get_dataset(self, slug: str) -> DatasetInfo | None:
        path = self.datasets_dir / f"{slug}.json"
        if not path.exists():
            return None
        data = _read_json(path)
        data["available_locally"] = self._dataset_available(slug)
        return DatasetInfo(**data)

    def _dataset_available(self, slug: str) -> bool:
        if slug in {"movielens-1m-demo", "movielens-1m"}:
            return settings.sqlite_path.exists()
        return False


class ArtifactService:
    def __init__(self) -> None:
        self.artifacts_dir = settings.artifacts_dir

    def get_experiment(self, algorithm: str) -> ExperimentResult | None:
        path = self.artifacts_dir / "experiments" / f"{algorithm}.json"
        if not path.exists():
            return None
        return ExperimentResult(**_read_json(path))

    def list_experiments(self) -> list[str]:
        exp_dir = self.artifacts_dir / "experiments"
        if not exp_dir.exists():
            return []
        return sorted(p.stem for p in exp_dir.glob("*.json"))

    def get_compare_data(self, algorithms: list[str], dataset: str) -> list[dict]:
        ml_variants = {"movielens-1m", "movielens-1m-demo"}

        def matches(exp_dataset: str) -> bool:
            if exp_dataset == dataset:
                return True
            return exp_dataset in ml_variants and dataset in ml_variants

        rows = []
        for slug in algorithms:
            exp = self.get_experiment(slug)
            if not exp or not matches(exp.dataset):
                continue
            row: dict = {"algorithm": slug, "algorithm_name": slug}
            for m in exp.metrics:
                row[m.name] = m.value
            rows.append(row)
        return rows

    def get_metrics(self) -> dict:
        path = settings.content_dir / "metrics.json"
        if not path.exists():
            return {}
        return _read_json(path)

    def get_dataset_stats(self) -> dict:
        path = settings.artifacts_dir / "dataset_stats.json"
        if not path.exists():
            return {}
        return _read_json(path)
