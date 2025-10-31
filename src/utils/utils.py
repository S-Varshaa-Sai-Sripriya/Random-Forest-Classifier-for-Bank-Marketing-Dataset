from typing import Tuple
import numpy as np


def train_test_split(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, random_state: int | None = None) -> Tuple:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    n = X.shape[0]
    rng = np.random.RandomState(random_state)
    indices = np.arange(n)
    rng.shuffle(indices)
    split = int(n * (1 - test_size))
    train_idx = indices[:split]
    test_idx = indices[split:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
