"""
Group near-duplicate images using DBSCAN on a cosine-distance matrix.

Threshold: similarity >= 0.90 → same group  (eps = 1 - 0.90 = 0.10)
"""

import numpy as np
from sklearn.cluster import DBSCAN


def group_duplicates(sim_matrix: np.ndarray) -> list:
    """
    Args:
        sim_matrix: (N, N) cosine similarity matrix
    Returns:
        List of integer group IDs (length N).
        Unique images get a unique negative ID (DBSCAN noise label = -1
        is re-mapped so every image has a valid group).
    """
    # Fix: clip to [0, 1] to avoid negative distance values from float precision
    distance_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)

    clustering = DBSCAN(
        eps=0.10,          # = 1 - 0.90 similarity threshold
        min_samples=1,     # even a single image forms a group
        metric="precomputed",
        n_jobs=-1,
    )

    labels = clustering.fit_predict(distance_matrix)

    # Fix: DBSCAN returns -1 for noise points; re-map each to a unique group ID
    # so every image has a valid (non-null) group ID
    next_id = int(labels.max()) + 1
    result = []
    for lbl in labels.tolist():
        if lbl == -1:
            result.append(next_id)
            next_id += 1
        else:
            result.append(lbl)

    return result
