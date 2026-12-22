"""Data models for discrete-event job scheduling simulation."""
from dataclasses import dataclass, field
from typing import List


@dataclass
class JobSpec:
    job_id: str
    jct_r: float        # real JCT (seconds)
    jct_p: float        # predicted JCT (seconds)
    cpu_norm: float     # normalized CPU in (0, 1]
    ram_norm: float     # normalized RAM in (0, 1]
    disk_norm: float    # normalized Disk in (0, 1]

    @property
    def res_vec(self) -> tuple[float, float, float]:
        return (self.cpu_norm, self.ram_norm, self.disk_norm)

    @property
    def res_sum(self) -> float:
        return self.cpu_norm + self.ram_norm + self.disk_norm


@dataclass
class SimResult:
    policy: str
    avg_jct: float
    makespan: float
    throughput: float
    avg_jce: float
    cpu_util: float
    ram_util: float
    disk_util: float
    overhead_sec: float
    num_sets: int
    completion_times: List[float] = field(default_factory=list)
