"""
Compute cosine similarity matrix between image embeddings.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def compute_similarity(embeddings) -> np.ndarray:
    """
    Args:
        embeddings: list of 1-D numpy arrays OR (N, D) numpy array
    Returns:
        (N, N) cosine similarity matrix, values in [-1, 1]
    """
    # Fix: handle both list-of-arrays and 2-D array inputs
    if isinstance(embeddings, list):
        embeddings = np.stack(embeddings)
    return cosine_similarity(embeddings)
