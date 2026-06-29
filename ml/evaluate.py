"""Offline metrics for recommendation evaluation."""

from __future__ import annotations

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true > 0
    if not mask.any():
        return 0.0
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true > 0
    if not mask.any():
        return 0.0
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if k == 0:
        return 0.0
    hits = sum(1 for i in recommended[:k] if i in relevant)
    return hits / k


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for i in recommended[:k] if i in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    dcg = sum(1 / np.log2(i + 2) for i, item in enumerate(recommended[:k]) if item in relevant)
    ideal = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


def evaluate_topk(scores: np.ndarray, matrix: np.ndarray, k: int = 10) -> dict[str, float]:
    n_users = matrix.shape[0]
    precisions, recalls, ndcgs = [], [], []
    for u in range(n_users):
        relevant = {i for i in range(matrix.shape[1]) if matrix[u, i] >= 4.0}
        if not relevant:
            continue
        seen = {i for i in range(matrix.shape[1]) if matrix[u, i] > 0}
        ranked = sorted(
            [(i, scores[u, i]) for i in range(matrix.shape[1]) if i not in seen],
            key=lambda x: x[1],
            reverse=True,
        )
        rec_items = [i for i, _ in ranked[:k]]
        precisions.append(precision_at_k(rec_items, relevant, k))
        recalls.append(recall_at_k(rec_items, relevant, k))
        ndcgs.append(ndcg_at_k(rec_items, relevant, k))
    return {
        f"Precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"Recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"NDCG@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }


def evaluate_topk_sampled(
    model,
    matrix: np.ndarray,
    k: int = 10,
    max_users: int = 300,
    seed: int = 42,
) -> dict[str, float]:
    """Hold-one-out Top-K eval: hide one liked item per user and check if it is recalled."""
    rng = np.random.default_rng(seed)
    candidates = np.where((matrix >= 4.0).sum(axis=1) >= 2)[0]
    if len(candidates) == 0:
        return {f"Precision@{k}": 0.0, f"Recall@{k}": 0.0, f"NDCG@{k}": 0.0}
    users = rng.choice(candidates, size=min(max_users, len(candidates)), replace=False)
    precisions, recalls, ndcgs = [], [], []
    n_items = matrix.shape[1]
    for u in users:
        liked = [i for i in range(n_items) if matrix[u, i] >= 4.0]
        test_item = int(rng.choice(liked))
        relevant = {test_item}
        seen = {i for i in range(n_items) if matrix[u, i] > 0 and i != test_item}
        mat_eval = matrix.copy()
        mat_eval[u, test_item] = 0
        user_scores = model.predict_user_scores(mat_eval, int(u))
        ranked = sorted(
            [(i, user_scores[i]) for i in range(n_items) if i not in seen],
            key=lambda x: x[1],
            reverse=True,
        )
        rec_items = [i for i, _ in ranked[:k]]
        precisions.append(precision_at_k(rec_items, relevant, k))
        recalls.append(recall_at_k(rec_items, relevant, k))
        ndcgs.append(ndcg_at_k(rec_items, relevant, k))
    return {
        f"Precision@{k}": float(np.mean(precisions)),
        f"Recall@{k}": float(np.mean(recalls)),
        f"NDCG@{k}": float(np.mean(ndcgs)),
    }


def rmse_sampled(model, matrix: np.ndarray, max_pairs: int = 50000, seed: int = 42) -> float:
    """RMSE on a random sample of observed ratings."""
    observed = np.argwhere(matrix > 0)
    if observed.size == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    if len(observed) > max_pairs:
        idx = rng.choice(len(observed), max_pairs, replace=False)
        observed = observed[idx]
    errs = []
    for u, i in observed:
        pred = model.predict_user_scores(matrix, int(u))[int(i)]
        errs.append((matrix[u, i] - pred) ** 2)
    return float(np.sqrt(np.mean(errs)))
