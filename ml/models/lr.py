import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from ml.models.base import BaseRecommender


class LRRecommender(BaseRecommender):
    """Logistic regression on one-hot user/item features for implicit feedback."""

    def __init__(self, threshold: float = 4.0, max_samples: int = 0) -> None:
        self.threshold = threshold
        self.max_samples = max_samples
        self.model = LogisticRegression(max_iter=300, C=1.0)
        self.n_users = 0
        self.n_items = 0
        self._fitted = False

    def fit(self, matrix: np.ndarray) -> None:
        self.n_users, self.n_items = matrix.shape
        observed = np.argwhere(matrix > 0)
        if observed.size == 0:
            return
        if self.max_samples and len(observed) > self.max_samples:
            rng = np.random.default_rng(42)
            observed = observed[rng.choice(len(observed), self.max_samples, replace=False)]
        users = observed[:, 0]
        items = observed[:, 1]
        labels = (matrix[users, items] >= self.threshold).astype(int)
        n = len(labels)
        row_idx = np.repeat(np.arange(n), 2)
        col_idx = np.concatenate([users, self.n_users + items])
        data = np.ones(n * 2)
        x = sparse.csr_matrix((data, (row_idx, col_idx)), shape=(n, self.n_users + self.n_items))
        self.model.fit(x, labels)
        self._fitted = True

    def predict_user_scores(self, matrix: np.ndarray, user_idx: int) -> np.ndarray:
        if not self._fitted:
            return np.zeros(matrix.shape[1])
        coef = self.model.coef_[0]
        bias = float(self.model.intercept_[0])
        logits = coef[user_idx] + coef[self.n_users : self.n_users + self.n_items] + bias
        return 1 / (1 + np.exp(-logits))

    def predict_scores(self, matrix: np.ndarray) -> np.ndarray:
        n_users = matrix.shape[0]
        return np.vstack([self.predict_user_scores(matrix, u) for u in range(n_users)])
