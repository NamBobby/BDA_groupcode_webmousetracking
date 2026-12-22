"""Unit tests verifying DJSF, Tetris, and SJF against Hu & Li (2022) paper examples."""
import random
import pytest

from src.scheduler.models import JobSpec
from src.scheduler.policies import tetris_score
from src.scheduler.simulator import simulate


def test_fig1_sjf_vs_djsf():
    """Fig. 1: Job1 (4s, full res) + Jobs2-5 (4.2s, 25% res each)."""
    jobs = [
        JobSpec("j1", 4.0, 4.0, 1.0, 1.0, 1.0),
        JobSpec("j2", 4.2, 4.2, 0.25, 0.25, 0.25),
        JobSpec("j3", 4.2, 4.2, 0.25, 0.25, 0.25),
        JobSpec("j4", 4.2, 4.2, 0.25, 0.25, 0.25),
        JobSpec("j5", 4.2, 4.2, 0.25, 0.25, 0.25),
    ]
    res_sjf = simulate(jobs, "sjf", backfill=False)
    res_djsf = simulate(jobs, "djsf", g=2)

    assert pytest.approx(res_sjf.avg_jct, rel=1e-3) == 7.36
    assert pytest.approx(res_djsf.avg_jct, rel=1e-3) == 5.0
    reduction = (res_sjf.avg_jct - res_djsf.avg_jct) / res_sjf.avg_jct
    assert pytest.approx(reduction, abs=1e-3) == 0.3207


def test_table2_tetris_dot_product():
    """Table 2: machine avail <0.2, 0.2, 0.2> dot product scores."""
    avail = (0.2, 0.2, 0.2)
    reqs = [
        (0.2, 0.1, 0.1),
        (0.2, 0.3, 0.1),
        (0.8, 0.7, 0.6),
        (0.2, 0.2, 0.1),
        (0.2, 0.1, 0.1),
    ]
    scores = [round(tetris_score(r, avail), 4) for r in reqs]
    assert scores == [0.08, 0.12, 0.42, 0.10, 0.08]


def test_sec43_jct_alignment_jce():
    """Section 4.3: 6 jobs (R=0.5, JCT=1,2,5,6,9,10) -> aligned JCE=1.533 vs unaligned 0.755."""
    jobs = [JobSpec(f"j{i+1}", t, t, 0.5, 0.5, 0.5) for i, t in enumerate([1, 2, 5, 6, 9, 10])]
    res = simulate(jobs, "djsf", g=3)
    # Aligned pairs: {1,2} (span 2, JCE=1.0), {5,6} (span 6, JCE=0.333), {9,10} (span 10, JCE=0.2)
    assert res.num_sets == 3
    assert pytest.approx(res.avg_jce * 3, abs=0.02) == 1.533


def test_theorem1_higher_jce_first_gives_lower_avg_jct():
    """Theorem 1: across random 2-job-set scenarios, J1->J2 (JCE1 > JCE2) <= J2->J1."""
    rng = random.Random(42)
    for _ in range(20):
        n1, t1 = rng.randint(1, 5), rng.uniform(1.0, 20.0)
        n2, t2 = rng.randint(1, 5), rng.uniform(1.0, 20.0)
        if abs(n1 / t1 - n2 / t2) < 1e-6:
            continue
        if n1 / t1 < n2 / t2:
            n1, t1, n2, t2 = n2, t2, n1, t1
        sum_12 = n1 * t1 + n2 * (t1 + t2)
        sum_21 = n2 * t2 + n1 * (t1 + t2)
        assert sum_12 < sum_21
