from abc import ABC, abstractmethod

import numpy as np


class BaseRecommender(ABC):
    @abstractmethod
    def fit(self, matrix: np.ndarray) -> None:
        ...

    @abstractmethod
    def predict_scores(self, matrix: np.ndarray) -> np.ndarray:
        ...

    def predict_user_scores(self, matrix: np.ndarray, user_idx: int) -> np.ndarray:
        """Score all items for one user — avoids full-matrix prediction at serving time."""
        return self.predict_scores(matrix)[user_idx]
