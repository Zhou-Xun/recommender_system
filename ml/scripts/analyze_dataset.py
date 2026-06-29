"""Compute dataset statistics for teaching dashboards."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "processed" / "demo.db"
OUT = ROOT / "artifacts" / "dataset_stats.json"


def main() -> None:
    if not DB.exists():
        raise SystemExit("Database not found. Run build_sqlite.py first.")

    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row

    n_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    n_movies = conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0]
    n_ratings = conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0]
    avg_rating = conn.execute("SELECT AVG(rating) FROM ratings").fetchone()[0]
    sparsity = 1 - n_ratings / (n_users * n_movies)

    rating_dist = conn.execute(
        "SELECT CAST(rating AS INT) AS r, COUNT(*) AS c FROM ratings GROUP BY r ORDER BY r"
    ).fetchall()
    rating_histogram = [{"rating": row["r"], "count": row["c"]} for row in rating_dist]

    user_activity = conn.execute(
        "SELECT user_id, COUNT(*) AS cnt FROM ratings GROUP BY user_id ORDER BY cnt DESC"
    ).fetchall()
    counts = [r["cnt"] for r in user_activity]
    activity_buckets = {
        "1-20": sum(1 for c in counts if c <= 20),
        "21-50": sum(1 for c in counts if 21 <= c <= 50),
        "51-100": sum(1 for c in counts if 51 <= c <= 100),
        "100+": sum(1 for c in counts if c > 100),
    }

    top_movies = conn.execute(
        """
        SELECT m.title, COUNT(*) AS cnt, ROUND(AVG(r.rating), 2) AS avg_r
        FROM ratings r JOIN movies m ON r.item_id = m.item_id
        GROUP BY m.item_id ORDER BY cnt DESC LIMIT 15
        """
    ).fetchall()

    genre_counter: Counter[str] = Counter()
    for row in conn.execute("SELECT genres FROM movies"):
        for g in row[0].split("|"):
            if g:
                genre_counter[g] += 1
    top_genres = [{"genre": g, "count": c} for g, c in genre_counter.most_common(12)]

    gender_dist = conn.execute(
        "SELECT gender, COUNT(*) AS c FROM users GROUP BY gender"
    ).fetchall()

    age_dist = conn.execute(
        "SELECT age, COUNT(*) AS c FROM users GROUP BY age ORDER BY age"
    ).fetchall()

    conn.close()

    payload = {
        "dataset": "movielens-1m",
        "name": "MovieLens 1M",
        "summary": {
            "users": n_users,
            "items": n_movies,
            "ratings": n_ratings,
            "avg_rating": round(float(avg_rating), 3),
            "sparsity": round(float(sparsity), 4),
            "density_pct": round(100 * (1 - sparsity), 2),
        },
        "rating_histogram": rating_histogram,
        "user_activity_buckets": activity_buckets,
        "top_movies": [dict(r) for r in top_movies],
        "top_genres": top_genres,
        "user_gender": [dict(r) for r in gender_dist],
        "user_age": [dict(r) for r in age_dist],
        "teaching_notes": [
            "评分矩阵高度稀疏，是协同过滤与矩阵分解教学的经典场景。",
            "用户侧有 gender/age/occupation，物品侧有 genres，可构造特征交叉与 Wide&Deep 样例。",
            "timestamp 字段可构造序列推荐与 DIN 的行为序列特征。",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Dataset stats written to {OUT}")


if __name__ == "__main__":
    main()
