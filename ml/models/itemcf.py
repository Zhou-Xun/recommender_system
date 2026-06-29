import numpy as np

from ml.models.base import BaseRecommender
from ml.models.usercf import _cosine_sim_matrix


class ItemCFRecommender(BaseRecommender):
    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.sim: np.ndarray | None = None
        self.matrix: np.ndarray | None = None

    def fit(self, matrix: np.ndarray) -> None:
        self.matrix = matrix.copy()
        self.sim = _cosine_sim_matrix(self.matrix.T)

    def _score_user(self, u: int, n_items: int, rated_mask: np.ndarray | None = None) -> np.ndarray:
        assert self.sim is not None and self.matrix is not None
        scores = np.zeros(n_items)
        if rated_mask is None:
            rated_mask = self.matrix[u]
        rated = np.where(rated_mask > 0)[0]
        if len(rated) == 0:
            return scores
        rated_set = set(rated.tolist())
        k = min(self.k, len(rated))
        for i in range(n_items):
            if i in rated_set:
                continue
            sims = self.sim[i, rated]
            top_local = np.argpartition(-sims, k - 1)[:k]
            neighbors = rated[top_local]
            num, den = 0.0, 0.0
            for j in neighbors:
                num += self.sim[i, j] * self.matrix[u, j]
                den += abs(self.sim[i, j])
            scores[i] = num / den if den > 0 else 0.0
        return scores

    def predict_scores(self, matrix: np.ndarray) -> np.ndarray:
        n_users, n_items = matrix.shape
        return np.vstack([self._score_user(u, n_items, matrix[u]) for u in range(n_users)])

    def predict_user_scores(self, matrix: np.ndarray, user_idx: int) -> np.ndarray:
        return self._score_user(user_idx, matrix.shape[1], matrix[user_idx])
