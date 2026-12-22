"""Trace-driven discrete-event simulator for SJF, Tetris, and DJSF."""
import heapq
import time
from typing import List, Tuple

from src.scheduler.models import JobSpec, SimResult
from src.scheduler.policies import add_res, fits, pack_djsf, sub_res, tetris_score


def simulate(jobs: List[JobSpec], policy: str, g: int | None = None, backfill: bool = False) -> SimResult:
    """Simulate a batch of jobs arriving at t=0 on normalized cluster capacity C=(1, 1, 1)."""
    if not jobs:
        return SimResult(policy, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)

    t_sched0 = time.perf_counter()
    if policy == "djsf":
        job_sets = pack_djsf(jobs, g=g)
        sched_overhead = time.perf_counter() - t_sched0
        return _run_job_sets(job_sets, policy, sched_overhead)
    elif policy == "sjf":
        ordered = sorted(jobs, key=lambda j: j.jct_p)
        sched_overhead = time.perf_counter() - t_sched0
        return _run_queue(ordered, policy, sched_overhead, mode="sjf", backfill=backfill)
    elif policy == "tetris":
        remaining = list(jobs)
        sched_overhead = time.perf_counter() - t_sched0
        return _run_queue(remaining, policy, sched_overhead, mode="tetris", backfill=True)
    else:
        raise ValueError(f"Unknown policy: {policy}")


def _run_job_sets(job_sets: List[List[JobSpec]], policy: str, initial_overhead: float) -> SimResult:
    """Execute packed job sets in DJSF order; each job frees its own resources on completion."""
    avail = (1.0, 1.0, 1.0)
    t = 0.0
    running: List[Tuple[float, JobSpec]] = []  # min-heap of (end_time, job)
    completions: List[float] = []
    area_cpu = area_ram = area_dsk = 0.0
    jces = []

    idx = 0
    while idx < len(job_sets) or running:
        # Dispatch next job set(s) if total set demand fits available resources
        while idx < len(job_sets):
            jset = job_sets[idx]
            req = (
                sum(j.cpu_norm for j in jset),
                sum(j.ram_norm for j in jset),
                sum(j.disk_norm for j in jset),
            )
            if fits(req, avail):
                avail = sub_res(avail, req)
                max_real = max(j.jct_r for j in jset)
                jces.append(len(jset) / max(max_real, 1e-9))
                for j in jset:
                    heapq.heappush(running, (t + j.jct_r, j.job_id, j))
                idx += 1
            else:
                break

        if not running:
            # Should never happen if every single job <= (1,1,1)
            break

        next_t = running[0][0]
        dt = next_t - t
        if dt > 0:
            used = sub_res((1.0, 1.0, 1.0), avail)
            area_cpu += used[0] * dt
            area_ram += used[1] * dt
            area_dsk += used[2] * dt
        t = next_t
        while running and abs(running[0][0] - t) < 1e-9:
            _, _, done_job = heapq.heappop(running)
            avail = add_res(avail, done_job.res_vec)
            completions.append(t)

    makespan = max(completions) if completions else 0.0
    n = len(completions)
    return SimResult(
        policy=policy,
        avg_jct=sum(completions) / n,
        makespan=makespan,
        throughput=n / max(makespan, 1e-9),
        avg_jce=sum(jces) / len(jces) if jces else 0.0,
        cpu_util=area_cpu / max(makespan, 1e-9),
        ram_util=area_ram / max(makespan, 1e-9),
        disk_util=area_dsk / max(makespan, 1e-9),
        overhead_sec=initial_overhead,
        num_sets=len(job_sets),
        completion_times=completions,
    )


def _run_queue(jobs: List[JobSpec], policy: str, initial_overhead: float, mode: str, backfill: bool) -> SimResult:
    """Execute SJF or Tetris queue."""
    avail = (1.0, 1.0, 1.0)
    t = 0.0
    pending = list(jobs)
    running: List[Tuple[float, JobSpec]] = []
    completions: List[float] = []
    area_cpu = area_ram = area_dsk = 0.0
    overhead = initial_overhead

    while pending or running:
        t_pick0 = time.perf_counter()
        if mode == "sjf":
            dispatched = True
            while dispatched and pending:
                dispatched = False
                if backfill:
                    for i, j in enumerate(pending):
                        if fits(j.res_vec, avail):
                            avail = sub_res(avail, j.res_vec)
                            heapq.heappush(running, (t + j.jct_r, j.job_id, j))
                            pending.pop(i)
                            dispatched = True
                            break
                else:
                    if fits(pending[0].res_vec, avail):
                        j = pending.pop(0)
                        avail = sub_res(avail, j.res_vec)
                        heapq.heappush(running, (t + j.jct_r, j.job_id, j))
                        dispatched = True
        else:  # tetris: pick feasible job with max dot product (res · avail)
            while pending:
                best_i, best_s = -1, -1.0
                for i, j in enumerate(pending):
                    if fits(j.res_vec, avail):
                        s = tetris_score(j.res_vec, avail)
                        if s > best_s:
                            best_s, best_i = s, i
                if best_i >= 0:
                    j = pending.pop(best_i)
                    avail = sub_res(avail, j.res_vec)
                    heapq.heappush(running, (t + j.jct_r, j.job_id, j))
                else:
                    break
        overhead += time.perf_counter() - t_pick0

        if not running:
            break

        next_t = running[0][0]
        dt = next_t - t
        if dt > 0:
            used = sub_res((1.0, 1.0, 1.0), avail)
            area_cpu += used[0] * dt
            area_ram += used[1] * dt
            area_dsk += used[2] * dt
        t = next_t
        while running and abs(running[0][0] - t) < 1e-9:
            _, _, done_job = heapq.heappop(running)
            avail = add_res(avail, done_job.res_vec)
            completions.append(t)

    makespan = max(completions) if completions else 0.0
    n = len(completions)
    return SimResult(
        policy=policy,
        avg_jct=sum(completions) / n,
        makespan=makespan,
        throughput=n / max(makespan, 1e-9),
        avg_jce=n / max(makespan, 1e-9),
        cpu_util=area_cpu / max(makespan, 1e-9),
        ram_util=area_ram / max(makespan, 1e-9),
        disk_util=area_dsk / max(makespan, 1e-9),
        overhead_sec=overhead,
        num_sets=n,
        completion_times=completions,
    )
