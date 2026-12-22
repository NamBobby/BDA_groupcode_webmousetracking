"""1D K-Means clustering for JCT alignment (Algorithm 2 in Hu & Li, 2022)."""
from typing import List
import numpy as np

from src.scheduler.models import JobSpec


def estimate_num_groups(jobs: List[JobSpec]) -> int:
    """Estimate G using Eq. (15) along the bottleneck normalized resource dimension."""
    if not jobs:
        return 1
    cpu_s = sum(j.cpu_norm for j in jobs)
    ram_s = sum(j.ram_norm for j in jobs)
    dsk_s = sum(j.disk_norm for j in jobs)
    return max(1, int(np.ceil(max(cpu_s, ram_s, dsk_s))))


def kmeans1d_jct(jobs: List[JobSpec], g: int, max_iter: int = 100) -> List[List[JobSpec]]:
    """Iterative while-loop 1D k-means on jct_p (replaces buggy recursion in paper pseudocode)."""
    n = len(jobs)
    if n == 0:
        return []
    g = max(1, min(g, n))
    jcts = np.array([j.jct_p for j in jobs], dtype=np.float64)

    # Deterministic quantile initialization
    quantiles = np.linspace(0, 100, g + 2)[1:-1] if g > 1 else [50.0]
    centroids = np.percentile(jcts, quantiles)

    labels = np.zeros(n, dtype=int)
    for _ in range(max_iter):
        dists = np.abs(jcts[:, None] - centroids[None, :])
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        new_centroids = centroids.copy()
        for i in range(g):
            mask = labels == i
            if np.any(mask):
                new_centroids[i] = jcts[mask].mean()
        if np.allclose(new_centroids, centroids):
            break
        centroids = new_centroids

    groups: List[List[JobSpec]] = [[] for _ in range(g)]
    for idx, grp in enumerate(labels):
        groups[int(grp)].append(jobs[idx])
    return [grp for grp in groups if grp]
