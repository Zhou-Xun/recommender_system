import numpy as np

from ml.models.base import BaseRecommender


class FunkSVDRecommender(BaseRecommender):
    """Matrix factorization with SGD (FunkSVD / LFM)."""

    def __init__(
        self,
        n_factors: int = 20,
        n_epochs: int = 30,
        lr: float = 0.01,
        reg: float = 0.02,
        seed: int = 42,
        max_samples: int = 0,
    ) -> None:
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.seed = seed
        self.max_samples = max_samples
        self.rng = np.random.default_rng(seed)
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.global_mean = 0.0
        self.user_bias: np.ndarray | None = None
        self.item_bias: np.ndarray | None = None

    def fit(self, matrix: np.ndarray) -> None:
        n_users, n_items = matrix.shape
        self.global_mean = float(matrix[matrix > 0].mean()) if (matrix > 0).any() else 3.0
        self.user_factors = self.rng.normal(0, 0.1, (n_users, self.n_factors))
        self.item_factors = self.rng.normal(0, 0.1, (n_items, self.n_factors))
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)

        pairs = [(u, i, matrix[u, i]) for u in range(n_users) for i in range(n_items) if matrix[u, i] > 0]
        if self.max_samples and len(pairs) > self.max_samples:
            idx = self.rng.choice(len(pairs), self.max_samples, replace=False)
            pairs = [pairs[i] for i in idx]
        for _ in range(self.n_epochs):
            self.rng.shuffle(pairs)
            for u, i, r in pairs:
                pred = (
                    self.global_mean
                    + self.user_bias[u]
                    + self.item_bias[i]
                    + np.dot(self.user_factors[u], self.item_factors[i])
                )
                err = r - pred
                uf = self.user_factors[u].copy()
                self.user_factors[u] += self.lr * (err * self.item_factors[i] - self.reg * self.user_factors[u])
                self.item_factors[i] += self.lr * (err * uf - self.reg * self.item_factors[i])
                self.user_bias[u] += self.lr * (err - self.reg * self.user_bias[u])
                self.item_bias[i] += self.lr * (err - self.reg * self.item_bias[i])

    def predict_scores(self, matrix: np.ndarray) -> np.ndarray:
        assert self.user_factors is not None and self.item_factors is not None
        assert self.user_bias is not None and self.item_bias is not None
        return (
            self.global_mean
            + self.user_bias[:, None]
            + self.item_bias[None, :]
            + self.user_factors @ self.item_factors.T
        )

    def predict_user_scores(self, matrix: np.ndarray, user_idx: int) -> np.ndarray:
        assert self.user_factors is not None and self.item_factors is not None
        assert self.user_bias is not None and self.item_bias is not None
        return (
            self.global_mean
            + self.user_bias[user_idx]
            + self.item_bias
            + self.item_factors @ self.user_factors[user_idx]
        )
