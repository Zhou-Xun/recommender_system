import numpy as np

from ml.models.base import BaseRecommender


class PopularRecommender(BaseRecommender):
    def __init__(self) -> None:
        self.popularity: np.ndarray | None = None

    def fit(self, matrix: np.ndarray) -> None:
        self.popularity = matrix.sum(axis=0)

    def predict_scores(self, matrix: np.ndarray) -> np.ndarray:
        assert self.popularity is not None
        return np.tile(self.popularity, (matrix.shape[0], 1))

    def predict_user_scores(self, matrix: np.ndarray, user_idx: int) -> np.ndarray:
        assert self.popularity is not None
        return self.popularity.copy()


class RandomRecommender(BaseRecommender):
    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.scores: np.ndarray | None = None

    def fit(self, matrix: np.ndarray) -> None:
        self.scores = self.rng.random(matrix.shape[1])

    def predict_scores(self, matrix: np.ndarray) -> np.ndarray:
        assert self.scores is not None
        return np.tile(self.scores, (matrix.shape[0], 1))

    def predict_user_scores(self, matrix: np.ndarray, user_idx: int) -> np.ndarray:
        assert self.scores is not None
        return self.scores.copy()
