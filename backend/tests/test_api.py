import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_list_algorithms():
    res = client.get("/api/algorithms")
    assert res.status_code == 200
    data = res.json()
    assert len(data) >= 40
    assert any(a["slug"] == "usercf" for a in data)


def test_get_algorithm():
    res = client.get("/api/algorithms/usercf")
    assert res.status_code == 200
    assert res.json()["name"] == "UserCF"


def test_list_datasets():
    res = client.get("/api/datasets")
    assert res.status_code == 200
    assert any(d["slug"] == "movielens-1m" for d in res.json())


def test_metrics_endpoints():
    res = client.get("/api/metrics")
    assert res.status_code == 200
    assert res.json()

    stats = client.get("/api/metrics/dataset-stats")
    assert stats.status_code == 200
    assert "summary" in stats.json()


def test_recommend_usercf():
    health = client.get("/api/health").json()
    if not health.get("sqlite_exists"):
        pytest.skip("demo db not built")
    res = client.post("/api/recommend/usercf", json={"user_id": 1, "top_k": 5})
    assert res.status_code == 200
    body = res.json()
    assert body["algorithm"] == "usercf"
    assert len(body["items"]) <= 5


def test_compare():
    res = client.post(
        "/api/compare",
        json={"algorithms": ["popular", "usercf"], "dataset": "movielens-1m"},
    )
    assert res.status_code == 200
    assert len(res.json()["rows"]) >= 1
