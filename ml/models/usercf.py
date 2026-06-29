import numpy as np

from ml.models.base import BaseRecommender


def _cosine_sim_matrix(matrix: np.ndarray) -> np.ndarray:
    """Vectorized row-wise cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normed = matrix / norms
    sim = normed @ normed.T
    np.fill_diagonal(sim, 0.0)
    return sim


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class UserCFRecommender(BaseRecommender):
    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.sim: np.ndarray | None = None
        self.matrix: np.ndarray | None = None

    def fit(self, matrix: np.ndarray) -> None:
        self.matrix = matrix.copy()
        self.sim = _cosine_sim_matrix(self.matrix)

    def _score_user(self, u: int, n_items: int, rated_mask: np.ndarray | None = None) -> np.ndarray:
        assert self.sim is not None and self.matrix is not None
        scores = np.zeros(n_items)
        if rated_mask is None:
            rated_mask = self.matrix[u]
        sim_row = self.sim[u]
        k = min(self.k, max(0, int(np.count_nonzero(sim_row)) - 1))
        if k == 0:
            return scores
        neighbor_idx = np.argpartition(-sim_row, k)[:k]
        neighbors = [v for v in neighbor_idx if v != u]
        for i in range(n_items):
            if rated_mask[i] > 0:
                continue
            num, den = 0.0, 0.0
            for v in neighbors:
                if self.matrix[v, i] > 0:
                    num += sim_row[v] * self.matrix[v, i]
                    den += abs(sim_row[v])
            scores[i] = num / den if den > 0 else 0.0
        return scores

    def predict_scores(self, matrix: np.ndarray) -> np.ndarray:
        n_users, n_items = matrix.shape
        return np.vstack([self._score_user(u, n_items, matrix[u]) for u in range(n_users)])

    def predict_user_scores(self, matrix: np.ndarray, user_idx: int) -> np.ndarray:
        return self._score_user(user_idx, matrix.shape[1], matrix[user_idx])
