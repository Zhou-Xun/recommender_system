import sqlite3
import time
from pathlib import Path
import json

import numpy as np

from app.config import settings
from app.schemas.models import RecommendItem, RecommendResponse

# Live algorithms implemented in ml/
LIVE_ALGORITHMS = {"popular", "usercf", "itemcf", "funksvd", "lr", "fm", "random"}


class DataRepository:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.sqlite_path

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def get_user_ids(self, limit: int = 20) -> list[int]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT user_id FROM ratings ORDER BY user_id LIMIT ?", (limit,)
            ).fetchall()
        return [r["user_id"] for r in rows]

    def get_user_history(self, user_id: int, limit: int = 10) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT r.item_id, m.title, r.rating
                FROM ratings r JOIN movies m ON r.item_id = m.item_id
                WHERE r.user_id = ? ORDER BY r.timestamp DESC LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_interaction_matrix(self) -> tuple[np.ndarray, list[int], list[int], dict[int, str]]:
        with self._conn() as conn:
            ratings = conn.execute(
                "SELECT user_id, item_id, rating FROM ratings"
            ).fetchall()
            movies = conn.execute("SELECT item_id, title FROM movies").fetchall()
        user_ids = sorted({r["user_id"] for r in ratings})
        item_ids = sorted({r["item_id"] for r in ratings})
        uid_map = {u: i for i, u in enumerate(user_ids)}
        iid_map = {it: i for i, it in enumerate(item_ids)}
        mat = np.zeros((len(user_ids), len(item_ids)))
        for r in ratings:
            mat[uid_map[r["user_id"]], iid_map[r["item_id"]]] = r["rating"]
        titles = {m["item_id"]: m["title"] for m in movies}
        return mat, user_ids, item_ids, titles

    def get_seen_items(self, user_id: int) -> set[int]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT item_id FROM ratings WHERE user_id = ?", (user_id,)
            ).fetchall()
        return {r["item_id"] for r in rows}


class RecommendationService:
    def __init__(self) -> None:
        self.repo = DataRepository()
        self._model_cache: dict = {}
        self.cache_dir = settings.artifacts_dir / "runtime_cache" / "recommendations"

    def recommend(self, algorithm: str, user_id: int, top_k: int, exclude_seen: bool) -> RecommendResponse:
        algorithm = algorithm.lower()
        start = time.perf_counter()
        cached = self._load_cached_response(algorithm, user_id, top_k, exclude_seen, start)
        if cached:
            return cached

        if algorithm not in LIVE_ALGORITHMS:
            response = self._precomputed_recommend(algorithm, user_id, top_k, start)
            self._store_cached_response(response, top_k, exclude_seen)
            return response

        mat, user_ids, item_ids, titles = self.repo.get_interaction_matrix()
        if user_id not in user_ids:
            latency = (time.perf_counter() - start) * 1000
            response = RecommendResponse(
                algorithm=algorithm,
                user_id=user_id,
                items=[],
                latency_ms=latency,
                mode="live",
            )
            self._store_cached_response(response, top_k, exclude_seen)
            return response

        seen = self.repo.get_seen_items(user_id) if exclude_seen else set()
        uid_idx = user_ids.index(user_id)
        user_scores = self._compute_user_scores(algorithm, mat, user_ids, item_ids, uid_idx)

        ranked = []
        for idx, score in enumerate(user_scores):
            item_id = item_ids[idx]
            if exclude_seen and item_id in seen:
                continue
            ranked.append((item_id, float(score)))
        ranked.sort(key=lambda x: x[1], reverse=True)

        items = [
            RecommendItem(
                item_id=iid,
                title=titles.get(iid, f"Item {iid}"),
                score=score,
                reason=self._reason(algorithm),
            )
            for iid, score in ranked[:top_k]
        ]
        latency = (time.perf_counter() - start) * 1000
        response = RecommendResponse(
            algorithm=algorithm,
            user_id=user_id,
            items=items,
            latency_ms=latency,
            mode="live",
        )
        self._store_cached_response(response, top_k, exclude_seen)
        return response

    def _cache_path(self, algorithm: str, user_id: int, top_k: int, exclude_seen: bool) -> Path:
        safe_algorithm = "".join(ch for ch in algorithm if ch.isalnum() or ch in {"-", "_"})
        seen_flag = "exclude-seen" if exclude_seen else "include-seen"
        return self.cache_dir / f"{safe_algorithm}_u{user_id}_k{top_k}_{seen_flag}.json"

    def _db_fingerprint(self) -> dict[str, int]:
        if not settings.sqlite_path.exists():
            return {"mtime_ns": 0, "size": 0}
        stat = settings.sqlite_path.stat()
        return {"mtime_ns": stat.st_mtime_ns, "size": stat.st_size}

    def _load_cached_response(
        self,
        algorithm: str,
        user_id: int,
        top_k: int,
        exclude_seen: bool,
        start: float,
    ) -> RecommendResponse | None:
        path = self._cache_path(algorithm, user_id, top_k, exclude_seen)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("db") != self._db_fingerprint():
                return None
            response = RecommendResponse(**payload["response"])
            response.latency_ms = (time.perf_counter() - start) * 1000
            return response
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None

    def _store_cached_response(
        self,
        response: RecommendResponse,
        top_k: int,
        exclude_seen: bool,
    ) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": 1,
            "db": self._db_fingerprint(),
            "response": response.model_dump(mode="json"),
        }
        path = self._cache_path(response.algorithm, response.user_id, top_k, exclude_seen)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _compute_user_scores(
        self,
        algorithm: str,
        mat: np.ndarray,
        user_ids: list[int],
        item_ids: list[int],
        user_idx: int,
    ) -> np.ndarray:
        from ml.models.registry import get_recommender

        key = algorithm
        if key not in self._model_cache:
            model = get_recommender(algorithm)
            model.fit(mat)
            self._model_cache[key] = model
        model = self._model_cache[key]
        return model.predict_user_scores(mat, user_idx)

    def _precomputed_recommend(
        self, algorithm: str, user_id: int, top_k: int, start: float
    ) -> RecommendResponse:
        path = settings.artifacts_dir / "recommendations" / f"{algorithm}_u{user_id}.json"
        if not path.exists():
            # fallback generic sample
            path = settings.artifacts_dir / "recommendations" / f"{algorithm}_sample.json"
        items: list[RecommendItem] = []
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            for row in data.get("items", [])[:top_k]:
                items.append(RecommendItem(**row))
        latency = (time.perf_counter() - start) * 1000
        return RecommendResponse(
            algorithm=algorithm,
            user_id=user_id,
            items=items,
            latency_ms=latency,
            mode="precomputed",
        )

    @staticmethod
    def _reason(algorithm: str) -> str:
        reasons = {
            "popular": "全局热门物品",
            "usercf": "相似用户的高分物品",
            "itemcf": "与你历史物品相似的候选",
            "funksvd": "用户/物品隐向量内积预测",
            "lr": "线性特征加权 CTR 预测",
            "fm": "二阶特征交叉 + 线性项",
            "random": "随机探索基线",
        }
        return reasons.get(algorithm, "模型预测分数")
