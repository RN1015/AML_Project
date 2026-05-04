from __future__ import annotations

from typing import Dict

import numpy as np
import torch


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return (predictions == targets).float().mean().item()


def classification_metrics(total_loss: float, total_correct: int, total_examples: int) -> Dict[str, float]:
    mean_loss = total_loss / max(total_examples, 1)
    accuracy = total_correct / max(total_examples, 1)
    return {
        "loss": mean_loss,
        "accuracy": accuracy,
    }


def _to_numpy_vector(values) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError("Attribution vectors must be non-empty")
    return array


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]

    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        average_rank = (start + end - 1) / 2.0 + 1.0
        ranks[order[start:end]] = average_rank
        start = end

    return ranks


def compare_attributions(attr_a, attr_b, k: int = 50) -> Dict[str, float]:
    vector_a = _to_numpy_vector(attr_a)
    vector_b = _to_numpy_vector(attr_b)

    if vector_a.shape != vector_b.shape:
        raise ValueError("Attribution vectors must have the same shape")

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)
    if norm_a == 0.0 or norm_b == 0.0:
        cosine_similarity = 0.0
    else:
        cosine_similarity = float(np.dot(vector_a, vector_b) / (norm_a * norm_b))

    ranks_a = _rankdata(vector_a)
    ranks_b = _rankdata(vector_b)
    centered_a = ranks_a - ranks_a.mean()
    centered_b = ranks_b - ranks_b.mean()
    denom = np.linalg.norm(centered_a) * np.linalg.norm(centered_b)
    if denom == 0.0:
        spearman_correlation = 0.0
    else:
        spearman_correlation = float(np.dot(centered_a, centered_b) / denom)

    top_k = max(1, min(k, vector_a.size))
    top_indices_a = set(np.argsort(np.abs(vector_a))[-top_k:].tolist())
    top_indices_b = set(np.argsort(np.abs(vector_b))[-top_k:].tolist())
    top_k_overlap = float(len(top_indices_a & top_indices_b) / top_k)

    return {
        "cosine_similarity": cosine_similarity,
        "spearman_correlation": spearman_correlation,
        "top_k_overlap": top_k_overlap,
    }
