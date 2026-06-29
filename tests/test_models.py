import numpy as np
import pytest

from ml.models.registry import get_recommender
from ml.evaluate import rmse, evaluate_topk


@pytest.fixture
def tiny_matrix():
    mat = np.array([
        [5, 3, 0, 4],
        [3, 0, 2, 3],
        [0, 4, 4, 0],
        [1, 0, 5, 2],
    ], dtype=float)
    return mat


def test_popular_recommender(tiny_matrix):
    model = get_recommender("popular")
    model.fit(tiny_matrix)
    scores = model.predict_scores(tiny_matrix)
    assert scores.shape == tiny_matrix.shape
    assert scores[0, 2] == scores[1, 2]


def test_usercf_produces_scores(tiny_matrix):
    model = get_recommender("usercf")
    model.fit(tiny_matrix)
    scores = model.predict_scores(tiny_matrix)
    assert np.any(scores >= 0)


def test_funksvd_rmse(tiny_matrix):
    model = get_recommender("funksvd")
    model.fit(tiny_matrix)
    scores = model.predict_scores(tiny_matrix)
    assert rmse(tiny_matrix, scores) < 2.0


def test_evaluate_topk(tiny_matrix):
    model = get_recommender("itemcf")
    model.fit(tiny_matrix)
    scores = model.predict_scores(tiny_matrix)
    metrics = evaluate_topk(scores, tiny_matrix, k=2)
    assert "Precision@2" in metrics
    assert "NDCG@2" in metrics
