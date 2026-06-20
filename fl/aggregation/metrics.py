from typing import List, Optional
import numpy as np


def is_finite_model(weights: List[np.ndarray]) -> bool:
    """Verifica che il modello non contenga NaN o inf."""
    return all(np.all(np.isfinite(layer)) for layer in weights)


def model_distance(w1: List[np.ndarray], w2: List[np.ndarray]) -> float:
    """Distanza L2 tra due modelli rappresentati come liste di array NumPy."""
    total = 0.0
    for a, b in zip(w1, w2):
        diff = a.astype(np.float64) - b.astype(np.float64)
        total += np.sum(diff ** 2)
    dist = np.sqrt(total)
    return float(dist) if np.isfinite(dist) else float("inf")


def coordinate_wise_median(models: List[List[np.ndarray]]) -> List[np.ndarray]:
    """Mediana coordinata per coordinata dei modelli ricevuti."""
    num_layers = len(models[0])
    median_weights = []
    for i in range(num_layers):
        stacked = np.stack([m[i] for m in models], axis=0)
        layer_median = np.median(stacked, axis=0)
        median_weights.append(layer_median)
    return median_weights


def cosine_similarity(w1: List[np.ndarray], w2: List[np.ndarray]) -> float:
    """Cosine similarity tra due modelli appiattiti."""
    flat1 = np.concatenate([x.flatten() for x in w1])
    flat2 = np.concatenate([x.flatten() for x in w2])
    return float(np.dot(flat1, flat2) / (
        np.linalg.norm(flat1) * np.linalg.norm(flat2) + 1e-8
    ))


def mad_threshold(values: List[float], k: float = 3.0, direction: str = "upper") -> Optional[float]:
    """Soglia robusta basata su median absolute deviation."""
    if len(values) < 3:
        return None

    arr = np.array(values, dtype=np.float64)
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    if mad == 0:
        return None

    sigma_hat = mad / 0.6745
    if direction == "upper":
        return float(med + k * sigma_hat)
    return float(med - k * sigma_hat)