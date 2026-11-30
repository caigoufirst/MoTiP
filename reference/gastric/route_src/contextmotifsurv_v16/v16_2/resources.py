"""Enforced per-PID CPU and GPU resource evidence for V16-2."""
from __future__ import annotations

import fcntl
import json
import os
import resource
import subprocess
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psutil

from contextmotifsurv_v16 import execution_resources


THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def enforce_thread_environment() -> None:
    for name in THREAD_ENV:
        os.environ[name] = "1"


def affinity_assignment(allowed_cpus: Sequence[int], ordinal: int, width: int = 1) -> list[int]:
    cpus = sorted({int(value) for value in allowed_cpus})
    if not cpus or width not in (1, 2) or ordinal < 0:
        raise ValueError("invalid affinity assignment")
    if width > len(cpus):
        raise ValueError("insufficient allowed CPUs")
    start = (ordinal * width) % len(cpus)
    return [cpus[(start + offset) % len(cpus)] for offset in range(width)]


@contextmanager
def limited_current_process(allowed_cpus: Sequence[int], ordinal: int = 0):
    """Limit this compute PID; restore its complete scheduler set afterward."""
    before = sorted(os.sched_getaffinity(0))
    requested = affinity_assignment(allowed_cpus, ordinal, width=1)
    os.sched_setaffinity(0, requested)
    try:
        yield {"full_scheduler_cpu_set": before, "limited_affinity": requested}
    finally:
        os.sched_setaffinity(0, before)


def initialize_compute_worker(allowed_cpus: Sequence[int], role: str) -> None:
    """ProcessPool initializer: one CPU, one library thread, exact python comm."""
    import multiprocessing

    enforce_thread_environment()
    identity = multiprocessing.current_process()._identity  # stable pool ordinal
    ordinal = int(identity[-1] - 1) if identity else os.getpid()
    os.sched_setaffinity(0, affinity_assignment(allowed_cpus, ordinal, width=1))
    if Path("/proc/self/comm").read_text(encoding="utf-8").strip() != "python":
        raise RuntimeError(f"{role} process comm is not python")


class PidResourceMonitor:
    """One-second raw per-PID CPU accounting for one compute process tree."""

    def __init__(self, role: str, output_paths: Sequence[Path], gpu_uuid: str | None = None,
                 period_seconds: float = 1.0,
                 full_scheduler_cpu_set: Sequence[int] | None = None) -> None:
        self.role = role
        self.output_paths = tuple(Path(path) for path in output_paths)
        self.gpu_uuid = gpu_uuid
        self.period_seconds = float(period_seconds)
        self.started = time.monotonic()
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._last: dict[int, tuple[float, float]] = {}
        self.pid_evidence: dict[int, dict[str, Any]] = {}
        self.samples: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self.full_scheduler_cpu_set = sorted(os.sched_getaffinity(0) if full_scheduler_cpu_set is None
                                             else {int(value) for value in full_scheduler_cpu_set})

    def __enter__(self) -> "PidResourceMonitor":
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self._done.set()
        self._thread.join(timeout=max(2.0, 2 * self.period_seconds))
        self._sample()

    def _tree(self) -> list[psutil.Process]:
        root = psutil.Process(os.getpid())
        return [root, *root.children(recursive=True)]

    def _gpu(self, wanted: set[int]) -> dict[str, Any]:
        if self.gpu_uuid is None:
            return {"owned_gpu_bytes": 0, "device_used_bytes": None, "owned_processes": []}
        query = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
             "--format=csv,noheader,nounits"], capture_output=True, text=True,
            timeout=10, check=True,
        )
        owned: list[dict[str, Any]] = []
        total = 0
        for line in query.stdout.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) == 4 and fields[1].isdigit() and int(fields[1]) in wanted:
                row = {"gpu_uuid": fields[0], "pid": int(fields[1]),
                       "raw_process_name": fields[2], "used_memory_mib": int(fields[3])}
                owned.append(row)
                if fields[0] == self.gpu_uuid:
                    total += int(fields[3]) * 1024 ** 2
        device = subprocess.run(
            ["nvidia-smi", f"--id={self.gpu_uuid}", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"], capture_output=True, text=True,
            timeout=10, check=True,
        )
        return {"owned_gpu_bytes": total,
                "device_used_bytes": int(device.stdout.strip().splitlines()[0]) * 1024 ** 2,
                "owned_processes": owned}

    def _namespace_bytes(self) -> int:
        total = 0
        for root in self.output_paths:
            if not root.exists():
                continue
            for path in ([root] if root.is_file() else root.rglob("*")):
                try:
                    if path.is_file():
                        total += path.stat().st_size
                except FileNotFoundError:
                    pass
        return total

    def _sample(self) -> None:
        now = time.monotonic()
        rows: list[dict[str, Any]] = []
        rss = 0
        wanted: set[int] = set()
        try:
            for process in self._tree():
                try:
                    pid = int(process.pid)
                    wanted.add(pid)
                    cpu = process.cpu_times()
                    total_cpu = float(cpu.user + cpu.system)
                    previous = self._last.get(pid)
                    cpu_percent = None
                    if previous is not None and now > previous[0]:
                        cpu_percent = 100.0 * (total_cpu - previous[1]) / (now - previous[0])
                    self._last[pid] = (now, total_cpu)
                    memory = int(process.memory_info().rss)
                    rss += memory
                    affinity = sorted(process.cpu_affinity())
                    comm = process.name()
                    threads = int(process.num_threads())
                    row = {"pid": pid, "ppid": int(process.ppid()), "comm": comm,
                           "cpu_percent": cpu_percent, "threads": threads,
                           "affinity": affinity, "rss_bytes": memory}
                    rows.append(row)
                    item = self.pid_evidence.setdefault(pid, {
                        "pid": pid, "ppid": int(process.ppid()), "comm_values": [],
                        "affinity_values": [], "thread_peak": 0, "cpu_percent_peak": None,
                        "cpu_sample_count": 0,
                    })
                    if comm not in item["comm_values"]:
                        item["comm_values"].append(comm)
                    encoded_affinity = ",".join(map(str, affinity))
                    if encoded_affinity not in item["affinity_values"]:
                        item["affinity_values"].append(encoded_affinity)
                    item["thread_peak"] = max(item["thread_peak"], threads)
                    if cpu_percent is not None:
                        item["cpu_sample_count"] += 1
                        peak = item["cpu_percent_peak"]
                        item["cpu_percent_peak"] = cpu_percent if peak is None else max(peak, cpu_percent)
                except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError):
                    continue
            gpu = self._gpu(wanted)
            self.samples.append({"elapsed_seconds": now - self.started,
                                 "tree_rss_bytes": rss,
                                 "namespace_apparent_bytes": self._namespace_bytes(),
                                 "processes": rows, **gpu})
        except Exception as error:  # monitoring errors are visible and later fail verification
            message = f"{type(error).__name__}:{error}"
            if message not in self.errors:
                self.errors.append(message)

    def _loop(self) -> None:
        while not self._done.wait(self.period_seconds):
            self._sample()

    def summary(self) -> dict[str, Any]:
        def peak(key: str) -> int | float | None:
            values = [row[key] for row in self.samples if row.get(key) is not None]
            return max(values) if values else None

        evidence = sorted(self.pid_evidence.values(), key=lambda row: row["pid"])
        compute = [row for row in evidence if "python" in row["comm_values"]]
        violations = []
        for row in compute:
            if any(len(value.split(",")) > 2 for value in row["affinity_values"] if value):
                violations.append({"pid": row["pid"], "reason": "affinity_over_2"})
            if row["cpu_percent_peak"] is not None and row["cpu_percent_peak"] > 200.0:
                violations.append({"pid": row["pid"], "reason": "cpu_percent_over_200",
                                   "observed": row["cpu_percent_peak"]})
            if any(name != "python" for name in row["comm_values"]):
                violations.append({"pid": row["pid"], "reason": "compute_comm_not_exact_python"})
        gpu_processes = []
        for sample in self.samples:
            for row in sample.get("owned_processes", []):
                if row not in gpu_processes:
                    gpu_processes.append(row)
        for row in gpu_processes:
            if row["gpu_uuid"] == self.gpu_uuid and row["raw_process_name"] != "python":
                violations.append({"pid": row["pid"], "reason": "gpu_raw_name_not_python"})
        return {
            "role": self.role,
            "monitor_period_seconds": self.period_seconds,
            "phase_wall_seconds": time.monotonic() - self.started,
            "full_scheduler_cpu_set_before_limit": self.full_scheduler_cpu_set,
            "per_pid_evidence": evidence,
            "compute_pid_count": len(compute),
            "cpu200_violations": violations,
            "peak_process_tree_rss_bytes": peak("tree_rss_bytes"),
            "peak_namespace_apparent_bytes": peak("namespace_apparent_bytes"),
            "peak_owned_gpu_bytes": peak("owned_gpu_bytes"),
            "peak_device_used_bytes": peak("device_used_bytes"),
            "gpu_uuid": self.gpu_uuid,
            "gpu_process_evidence": gpu_processes,
            "monitor_errors": self.errors,
            "main_ru_maxrss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "cpu_percent_formula": "100*delta(user+system CPU seconds)/delta(monotonic wall seconds)",
        }


class GpuReservation:
    """Route-local advisory lock with a fresh activity/utilization check."""

    def __init__(self, uuid: str, lock_root: Path) -> None:
        self.uuid = uuid
        self.path = Path(lock_root) / f"{uuid}.lock"
        self.handle: Any = None

    def __enter__(self) -> "GpuReservation":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+", encoding="utf-8")
        fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        observations = execution_resources.observe_gpus()
        idle = execution_resources.choose_idle_gpus(observations, maximum=2)
        if self.uuid not in idle:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            self.handle.close()
            self.handle = None
            raise RuntimeError(f"GPU is no longer idle: {self.uuid}")
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self.handle is not None:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            self.handle.close()


def gpu_snapshot() -> dict[str, Any]:
    xml = subprocess.run(["nvidia-smi", "-q", "-x"], check=True,
                         capture_output=True, text=True, timeout=20).stdout
    observations = execution_resources.parse_gpu_xml(xml)
    return {
        "observed_at_unix_seconds": time.time(),
        "observations": [item.__dict__ for item in observations],
        "selected_idle_uuids": execution_resources.choose_idle_gpus(observations, maximum=2),
        "raw_xml_sha256": __import__("hashlib").sha256(xml.encode()).hexdigest(),
    }


def write_json_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
