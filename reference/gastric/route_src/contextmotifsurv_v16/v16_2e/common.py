"""Shared constants and immutable-output helpers for V16-2E."""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

RUN_ID = "v16_2e_expansion_pca_panel_v1"
ROOT = Path(__file__).resolve().parents[3]
RESULT = ROOT / "results" / RUN_ID
LOG = ROOT / "logs" / RUN_ID
MANIFEST = ROOT / "manifests" / RUN_ID
ARTIFACT = ROOT / "artifacts" / RUN_ID
WORK = ROOT / "work" / RUN_ID
FIGURE = ROOT / "figures" / RUN_ID
PROVENANCE = ROOT / "provenance" / RUN_ID
ROOTS = (RESULT, LOG, MANIFEST, ARTIFACT, WORK, FIGURE, PROVENANCE)

METADATA_SOURCE = Path(
    "/data5/ruiyan/dyx/routes/contextmotifsurv_v1_3/manifests/slides/tcga_stad_slides.parquet"
)
INPUT_ROOT = Path("/data5/ruiyan/dyx/datasets/TCGA-STAD")
TRAINING_SOURCE = Path(
    "/data5/ruiyan/dyx/routes/contextmotifsurv_v1_3/manifests/pilots/h0b_patients.yaml"
)
REFERENCE_SOURCE = Path(
    "/data5/ruiyan/dyx/routes/contextmotifsurv_v1_3/manifests/reference/reference_panel.yaml"
)
CONFIRMATION_SOURCE = Path(
    "/data5/ruiyan/dyx/routes/contextmotifsurv_v1_3/manifests/local_confirmation/"
    "v1_5_local_domain_confirmation_patients_v1.yaml"
)
CHECKPOINT = Path(
    "/data5/ruiyan/dyx/datasets/contextmotifsurv_v1_3/models/uni2_h/pytorch_model.bin"
)
HISTORICAL_RUN = "v16_2_global_tissue_development_v1"
HISTORICAL_RESULT = ROOT / "results" / HISTORICAL_RUN
HISTORICAL_MANIFEST = ROOT / "manifests" / HISTORICAL_RUN

CORE_UM = 112.0
TARGET_MPP = 0.5
TARGET_PX = 224
DIMENSION = 1536
DESCRIPTOR_DIMENSION = 3072
LOCAL_K = 50
TRAINING_SIZES = (20, 60, 100)
PCA_DIMENSIONS = (32, 128)
G_VALUES = (10, 20, 30, 40, 50, 75, 100, 150, 200)
SEEDS = (11, 23, 37, 53, 71)
MEMBERSHIP_SEED = "v16_2e_cohort_seed_11"
PANEL_SEED = "v16_2e_panel_seed_11"
BLIND_ORDER_SEED = "v16_2e_blind_order_11"
ALGORITHM_VERSION = "v16_2e_expansion_pca_panel_execution_v1"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_roots() -> None:
    for path in ROOTS:
        path.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_array(value: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(value).tobytes())


def stable_hash(kind: str, value: str, seed: str = MEMBERSHIP_SEED) -> str:
    return sha256_bytes(f"{seed}|{kind}|{value}".encode("utf-8"))


def ordered_identity_hash(values: Iterable[str]) -> str:
    return sha256_bytes("".join(f"{value}\n" for value in values).encode("utf-8"))


def set_identity_hash(values: Iterable[str]) -> str:
    return ordered_identity_hash(sorted(set(map(str, values))))


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"YAML mapping required: {path}")
    return value


def write_json_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def write_yaml_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        yaml.safe_dump(value, handle, sort_keys=False, allow_unicode=True)


def write_tsv_new(path: Path, value: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    value.to_csv(path, sep="\t", index=False, lineterminator="\n")


def write_parquet_new(path: Path, value: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    value.to_parquet(path, index=False)


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if value is pd.NA:
        return None
    return value


def boolean_series(value: pd.Series) -> pd.Series:
    """Parse persisted booleans without treating the string ``False`` as truthy."""
    if pd.api.types.is_bool_dtype(value.dtype):
        return value.fillna(False).astype(bool)
    return value.map(
        lambda item: False if pd.isna(item) else str(item).strip().lower() in {"true", "1", "yes"}
    ).astype(bool)


def code_paths() -> list[Path]:
    relative = [
        "src/contextmotifsurv_v16/v16_2e/__init__.py",
        "src/contextmotifsurv_v16/v16_2e/common.py",
        "src/contextmotifsurv_v16/v16_2e/cohort.py",
        "src/contextmotifsurv_v16/v16_2e/frontend.py",
        "src/contextmotifsurv_v16/v16_2e/panel.py",
        "src/contextmotifsurv_v16/v16_2e/comparison.py",
        "src/contextmotifsurv_v16/v16_2e/verification.py",
        "scripts/v16_2e_run.py",
        "scripts/v16_2e_verify.py",
        "scripts/v16_2e_stdin_bootstrap.py",
        "scripts/v16_2e_pathology_review.py",
        "tests/test_v16_2e.py",
    ]
    return [ROOT / item for item in relative]


def code_hashes() -> dict[str, str]:
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in code_paths()}


def relative_or_absolute(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def pid_cmdline_tokens(pid: int | None = None) -> list[str]:
    target = "self" if pid is None else str(int(pid))
    raw = Path(f"/proc/{target}/cmdline").read_bytes()
    return [token.decode("utf-8", "replace") for token in raw.split(b"\0") if token]


def require_python_identity(*, gpu: bool = False) -> dict[str, Any]:
    comm = Path("/proc/self/comm").read_text(encoding="utf-8").strip()
    tokens = pid_cmdline_tokens()
    if comm != "python":
        raise RuntimeError(f"compute comm is not exactly python: {comm!r}")
    if gpu and tokens != ["python"]:
        raise RuntimeError(f"GPU command is not exactly one python token: {tokens!r}")
    return {"pid": os.getpid(), "ppid": os.getppid(), "comm": comm, "cmdline_tokens": tokens}
