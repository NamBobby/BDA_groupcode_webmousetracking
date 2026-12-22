"""Scheduling policies: SJF, Tetris, and DJSF (Alg. 2 -> Alg. 3 -> Alg. 1)."""
from typing import List, Tuple

from src.scheduler.kmeans1d import estimate_num_groups, kmeans1d_jct
from src.scheduler.models import JobSpec


def fits(req: Tuple[float, float, float], avail: Tuple[float, float, float], eps: float = 1e-9) -> bool:
    return req[0] <= avail[0] + eps and req[1] <= avail[1] + eps and req[2] <= avail[2] + eps


def sub_res(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (max(0.0, a[0] - b[0]), max(0.0, a[1] - b[1]), max(0.0, a[2] - b[2]))


def add_res(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (min(1.0, a[0] + b[0]), min(1.0, a[1] + b[1]), min(1.0, a[2] + b[2]))


def tetris_score(req: Tuple[float, float, float], avail: Tuple[float, float, float]) -> float:
    return req[0] * avail[0] + req[1] * avail[1] + req[2] * avail[2]


def pack_djsf(jobs: List[JobSpec], g: int | None = None) -> List[List[JobSpec]]:
    """Alg. 2 (k-means JCT alignment) -> Alg. 3 (job packing) -> Alg. 1 (sort by JCE desc)."""
    if not jobs:
        return []
    num_groups = g if g is not None else estimate_num_groups(jobs)
    groups = kmeans1d_jct(jobs, num_groups)

    # Alg. 3 line 5-6: sort groups by mean predicted JCT ascending
    groups.sort(key=lambda grp: sum(j.jct_p for j in grp) / len(grp))

    job_sets: List[List[JobSpec]] = []
    c_remain = (1.0, 1.0, 1.0)
    current_set: List[JobSpec] = []

    for grp in groups:
        # Alg. 3 line 10: sort jobs inside group by resource demand ascending
        for job in sorted(grp, key=lambda j: (j.res_sum, j.jct_p)):
            if fits(job.res_vec, c_remain):
                current_set.append(job)
                c_remain = sub_res(c_remain, job.res_vec)
            else:
                if current_set:
                    job_sets.append(current_set)
                current_set = [job]
                c_remain = sub_res((1.0, 1.0, 1.0), job.res_vec)

    if current_set:
        job_sets.append(current_set)

    # Alg. 1: compute JCE_m = N_m / max(jct_p) and sort decreasing
    def jce(jset: List[JobSpec]) -> float:
        span = max(j.jct_p for j in jset)
        return len(jset) / max(span, 1e-9)

    job_sets.sort(key=jce, reverse=True)
    return job_sets
