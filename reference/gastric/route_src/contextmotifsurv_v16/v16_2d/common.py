"""Small deterministic I/O and numeric helpers for V16-2D."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_ready(value: Any) -> Any:
    """Convert numpy/pandas scalars and non-finite values to strict JSON."""
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value) if not isinstance(value, (str, bytes, Path)) else False:
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(json_ready(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_tsv_new(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    frame.to_csv(path, sep="\t", index=False, lineterminator="\n")


def strict_close(left: Any, right: Any) -> bool:
    return bool(np.allclose(left, right, rtol=1e-12, atol=1e-12, equal_nan=False))


def set_thread_environment() -> None:
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = "1"


def restrict_current_process_to_one_cpu() -> tuple[list[int], list[int]]:
    before = sorted(os.sched_getaffinity(0))
    if not before:
        raise RuntimeError("scheduler affinity is empty")
    os.sched_setaffinity(0, {before[0]})
    after = sorted(os.sched_getaffinity(0))
    return before, after


def process_identity() -> dict[str, Any]:
    pid = os.getpid()
    comm = Path(f"/proc/{pid}/comm").read_text(encoding="utf-8").strip()
    tokens = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    argv0 = tokens[0].decode("utf-8", errors="replace") if tokens and tokens[0] else ""
    return {
        "pid": pid,
        "ppid": os.getppid(),
        "comm": comm,
        "argv0": argv0,
        "thread_count": len(list(Path(f"/proc/{pid}/task").iterdir())),
        "affinity": sorted(os.sched_getaffinity(0)),
    }


class PidResourceMonitor:
    """Sample this process using the registered per-PID CPU definition."""

    def __init__(self, period_seconds: float = 0.5):
        self.period_seconds = float(period_seconds)
        self.pid = os.getpid()
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_wall = 0.0
        self._start_cpu = 0.0

    @staticmethod
    def _cpu_seconds() -> float:
        times = os.times()
        return float(times.user + times.system)

    def _snapshot(self, previous_wall: float, previous_cpu: float) -> tuple[float, float]:
        wall = time.monotonic()
        cpu = self._cpu_seconds()
        delta_wall = wall - previous_wall
        cpu_percent = 100.0 * (cpu - previous_cpu) / delta_wall if delta_wall > 0 else 0.0
        task_root = Path(f"/proc/{self.pid}/task")
        self.samples.append(
            {
                "monotonic_seconds_from_start": wall - self._start_wall,
                "cpu_seconds": cpu,
                "cpu_percent": cpu_percent,
                "thread_count": len(list(task_root.iterdir())),
                "affinity": sorted(os.sched_getaffinity(self.pid)),
            }
        )
        return wall, cpu

    def _run(self) -> None:
        previous_wall = self._start_wall
        previous_cpu = self._start_cpu
        while not self._stop.wait(self.period_seconds):
            previous_wall, previous_cpu = self._snapshot(previous_wall, previous_cpu)

    def __enter__(self) -> "PidResourceMonitor":
        self._start_wall = time.monotonic()
        self._start_cpu = self._cpu_seconds()
        self._thread = threading.Thread(target=self._run, name="v16_2d_resource_monitor", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if not self.samples or self.samples[-1]["monotonic_seconds_from_start"] < time.monotonic() - self._start_wall:
            previous_wall = self._start_wall if not self.samples else self._start_wall + float(self.samples[-1]["monotonic_seconds_from_start"])
            previous_cpu = self._start_cpu if not self.samples else float(self.samples[-1]["cpu_seconds"])
            self._snapshot(previous_wall, previous_cpu)

    def receipt(self, full_affinity_before_limit: Iterable[int]) -> dict[str, Any]:
        peak = max((float(sample["cpu_percent"]) for sample in self.samples), default=0.0)
        return {
            "schema_version": "contextmotifsurv.v16.v16_2d.resources.1.0.0",
            "pid": self.pid,
            "sampling_period_seconds": self.period_seconds,
            "cpu_percent_definition": "100_times_delta_process_user_plus_system_CPU_seconds_divided_by_monotonic_wall_seconds",
            "full_scheduler_affinity_before_limit": list(full_affinity_before_limit),
            "active_affinity": sorted(os.sched_getaffinity(self.pid)),
            "library_threads": 1,
            "independent_worker_processes": 0,
            "total_compute_processes": 1,
            "maximum_allowed_total_workers": 32,
            "gpu_used": False,
            "samples": self.samples,
            "peak_cpu_percent": peak,
            "cpu200_violation_count": sum(float(sample["cpu_percent"]) > 200.0 for sample in self.samples),
            "wall_seconds": time.monotonic() - self._start_wall,
        }


def weighted_decomposition(
    matrix: np.ndarray, weights: np.ndarray, patient_ids: np.ndarray
) -> dict[str, np.ndarray]:
    """Return per-column T, B, W under the registered patient decomposition."""
    x = np.asarray(matrix, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    patients = np.asarray(patient_ids)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[0] != len(w) or len(w) != len(patients):
        raise ValueError("row/weight/patient lengths differ")
    if np.any(w <= 0) or not strict_close(math.fsum(w), 1.0):
        raise ValueError("diagnostic weights must be positive and sum to one")
    mean = np.sum(w[:, None] * x, axis=0, dtype=np.float64)
    centered = x - mean
    total = np.sum(w[:, None] * centered * centered, axis=0, dtype=np.float64)
    between = np.zeros(x.shape[1], dtype=np.float64)
    within = np.zeros(x.shape[1], dtype=np.float64)
    patient_means: dict[str, np.ndarray] = {}
    patient_weights: dict[str, float] = {}
    for patient in sorted(set(str(value) for value in patients)):
        selected = patients.astype(str) == patient
        q = math.fsum(w[selected])
        patient_mean = np.sum(w[selected, None] * x[selected], axis=0, dtype=np.float64) / q
        between += q * (patient_mean - mean) ** 2
        within += np.sum(
            w[selected, None] * (x[selected] - patient_mean) ** 2,
            axis=0,
            dtype=np.float64,
        )
        patient_means[patient] = patient_mean
        patient_weights[patient] = q
    return {
        "mean": mean,
        "T": total,
        "B": between,
        "W": within,
        "residual": total - between - within,
        "patient_means": patient_means,
        "patient_weights": patient_weights,
    }

