"""Small resource-policy helpers. No CUDA initialization or resource allocation."""

from dataclasses import dataclass
from pathlib import Path
import os
import subprocess
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class GpuObservation:
    uuid: str
    utilization_percent: float | None
    process_visibility_known: bool
    active_pids: tuple[int, ...]


def parse_gpu_xml(xml_text: str) -> list[GpuObservation]:
    """Use all reported compute/graphics processes, not memory usage as an idle proxy."""
    root = ET.fromstring(xml_text)
    observations = []
    for gpu in root.findall("gpu"):
        uuid = (gpu.findtext("uuid") or "").strip()
        if not uuid.startswith("GPU-"):
            raise ValueError("missing physical GPU UUID")
        utilization_text = (gpu.findtext("utilization/gpu_util") or "").strip()
        try:
            utilization = float(utilization_text.rstrip("% "))
        except ValueError:
            utilization = None
        process_node = gpu.find("processes")
        visible = process_node is not None
        pids = []
        if process_node is not None:
            # N/A and unsupported data are not proof of an empty process list.
            direct_text = (process_node.text or "").strip().lower()
            visible = direct_text in {"", "none", "no running processes found"}
            for process in process_node.findall("process_info"):
                try:
                    pid = int(process.findtext("pid") or "")
                    if pid <= 0:
                        raise ValueError("nonpositive PID")
                    pids.append(pid)
                except ValueError:
                    visible = False
        observations.append(GpuObservation(uuid, utilization, visible, tuple(sorted(set(pids)))))
    if len({item.uuid for item in observations}) != len(observations):
        raise ValueError("duplicate physical GPU UUID")
    return observations


def observe_gpus() -> list[GpuObservation]:
    result = subprocess.run(["nvidia-smi", "-q", "-x"], check=True,
                            capture_output=True, text=True, timeout=15)
    return parse_gpu_xml(result.stdout)


def choose_idle_gpus(observations: list[GpuObservation], maximum: int = 2) -> list[str]:
    """A snapshot selector only; the caller must reserve/recheck before CUDA use."""
    if not isinstance(maximum, int) or isinstance(maximum, bool) or not 0 <= maximum <= 2:
        raise ValueError("at most two physical GPUs are permitted")
    if len({item.uuid for item in observations}) != len(observations):
        raise ValueError("duplicate GPU observation")
    eligible = sorted(item.uuid for item in observations
                      if item.process_visibility_known and not item.active_pids
                      and item.utilization_percent == 0.0)
    return eligible[:maximum]


def validate_worker_pools(pool_sizes: list[int], affinity_count: int | None = None) -> int:
    """All GPU loader and CPU pools share one 32-worker allowance."""
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in pool_sizes):
        raise ValueError("worker counts must be nonnegative integers")
    available = len(os.sched_getaffinity(0)) if affinity_count is None else affinity_count
    if available < 1:
        raise ValueError("no usable CPU affinity")
    total = sum(pool_sizes)
    if total > min(32, available):
        raise ValueError("worker pools exceed the shared CPU/affinity allowance")
    return total


def python_identity(proc_root: Path = Path("/proc/self")) -> dict[str, str]:
    comm = (proc_root / "comm").read_text().strip()
    argv0 = (proc_root / "cmdline").read_bytes().split(b"\0", 1)[0].decode()
    if comm != "python" or argv0 != "python":
        raise RuntimeError("launch this GPU worker through scripts/run_python.sh; comm and argv0 must be python")
    return {"comm": comm, "argv0": argv0}


def validate_gpu_process_names(owned_pids: set[int], reported_names: dict[int, str]) -> None:
    """Validate raw names: basename('/env/bin/python') is deliberately insufficient."""
    for pid in owned_pids:
        if pid not in reported_names:
            raise RuntimeError(f"GPU process {pid} name not observed")
        if reported_names[pid] != "python":
            raise RuntimeError(f"GPU process {pid} name is not exactly python")
