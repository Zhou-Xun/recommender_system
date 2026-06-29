import numpy as np

from ml.models.base import BaseRecommender


class FMRecommender(BaseRecommender):
    """Simplified FM for user-item pairs with latent factors."""

    def __init__(
        self, k: int = 8, n_epochs: int = 25, lr: float = 0.05, reg: float = 0.01, max_samples: int = 0
    ) -> None:
        self.k = k
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.max_samples = max_samples
        self.w0 = 0.0
        self.wu: np.ndarray | None = None
        self.wi: np.ndarray | None = None
        self.vu: np.ndarray | None = None
        self.vi: np.ndarray | None = None

    def fit(self, matrix: np.ndarray) -> None:
        n_users, n_items = matrix.shape
        self.wu = np.zeros(n_users)
        self.wi = np.zeros(n_items)
        self.vu = np.random.normal(0, 0.01, (n_users, self.k))
        self.vi = np.random.normal(0, 0.01, (n_items, self.k))
        pairs = [(u, i, 1.0) for u in range(n_users) for i in range(n_items) if matrix[u, i] >= 4.0]
        if self.max_samples and len(pairs) > self.max_samples:
            idx = np.random.default_rng(42).choice(len(pairs), self.max_samples, replace=False)
            pairs = [pairs[i] for i in idx]
        for _ in range(self.n_epochs):
            np.random.shuffle(pairs)
            for u, i, y in pairs:
                pred = self._predict_one(u, i)
                err = y - pred
                self.w0 += self.lr * err
                self.wu[u] += self.lr * (err - self.reg * self.wu[u])
                self.wi[i] += self.lr * (err - self.reg * self.wi[i])
                for f in range(self.k):
                    self.vu[u, f] += self.lr * (err * self.vi[i, f] - self.reg * self.vu[u, f])
                    self.vi[i, f] += self.lr * (err * self.vu[u, f] - self.reg * self.vi[i, f])

    def _predict_one(self, u: int, i: int) -> float:
        assert self.wu is not None and self.wi is not None
        assert self.vu is not None and self.vi is not None
        linear = self.w0 + self.wu[u] + self.wi[i]
        sum_v = self.vu[u] + self.vi[i]
        sum_sq = self.vu[u] ** 2 + self.vi[i] ** 2
        interaction = 0.5 * np.sum(sum_v ** 2 - sum_sq)
        return 1 / (1 + np.exp(-(linear + interaction)))

    def predict_scores(self, matrix: np.ndarray) -> np.ndarray:
        n_users, n_items = matrix.shape
        scores = np.zeros((n_users, n_items))
        for u in range(n_users):
            scores[u] = self.predict_user_scores(matrix, u)
        return scores

    def predict_user_scores(self, matrix: np.ndarray, user_idx: int) -> np.ndarray:
        assert self.wu is not None and self.wi is not None
        assert self.vu is not None and self.vi is not None
        linear = self.w0 + self.wu[user_idx] + self.wi
        sum_v = self.vu[user_idx] + self.vi
        interaction = 0.5 * (np.sum(sum_v**2, axis=1) - np.sum(self.vu[user_idx] ** 2) - np.sum(self.vi**2, axis=1))
        logits = linear + interaction
        return 1 / (1 + np.exp(-logits))
