"""Paths and small persistence helpers for the isolated V16-2F namespace."""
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

RUN_ID = "v16_2f_full_development_G20_v1"
ROOT = Path(__file__).resolve().parents[3]
RESULT = ROOT / "results" / RUN_ID
LOG = ROOT / "logs" / RUN_ID
MANIFEST = ROOT / "manifests" / RUN_ID
FIGURE = ROOT / "figures" / RUN_ID
PROVENANCE = ROOT / "provenance" / RUN_ID
WORK = ROOT / "work" / RUN_ID
ROOTS = (RESULT, LOG, MANIFEST, FIGURE, PROVENANCE, WORK)

CONFIG = ROOT / "configs/stages/v16_2f_full_development_G20_v1.yaml"
REGISTRATION = ROOT / "protocol/registrations/v16_2f_full_development_G20_v1.yaml"
SOURCE_RUN = "v16_2e_expansion_pca_panel_v1"
SOURCE_RESULT = ROOT / "results" / SOURCE_RUN
SOURCE_MANIFEST = ROOT / "manifests" / SOURCE_RUN
HISTORICAL_RESULT = ROOT / "results/v16_2_global_tissue_development_v1"
HISTORICAL_MANIFEST = ROOT / "manifests/v16_2_global_tissue_development_v1"
ROLE_MANIFEST = ROOT / "manifests/v16_0_asset_contract_audit_v1/patient_roles.tsv"

P = 356
PCA_DIMENSION = 32
G = 20
SEEDS = (11, 23, 37, 53, 71)
LOCAL_K = 50
DESCRIPTOR_DIMENSION = 3072
REFERENCE_POSITIONS = 52896
PATIENT_SUPPORT_MINIMUM = 72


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


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def ordered_identity_hash(values: Iterable[str]) -> str:
    payload = "".join(f"{value}\n" for value in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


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


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def write_json(path: Path, value: Any) -> None:
    payload = json.dumps(
        json_ready(value), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode("utf-8") + b"\n"
    _atomic_bytes(path, payload)


def write_yaml(path: Path, value: Any) -> None:
    payload = yaml.safe_dump(
        json_ready(value), sort_keys=False, allow_unicode=True
    ).encode("utf-8")
    _atomic_bytes(path, payload)


def write_tsv(path: Path, value: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    value.to_csv(temporary, sep="\t", index=False, lineterminator="\n")
    os.replace(temporary, path)


def write_parquet(path: Path, value: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    value.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if value is pd.NA:
        return None
    return value


def boolean_series(value: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(value.dtype):
        return value.fillna(False).astype(bool)
    return value.map(
        lambda item: False if pd.isna(item) else str(item).strip().lower() in {"true", "1", "yes"}
    ).astype(bool)


def code_paths() -> list[Path]:
    names = (
        "src/contextmotifsurv_v16/v16_2f_full/__init__.py",
        "src/contextmotifsurv_v16/v16_2f_full/common.py",
        "src/contextmotifsurv_v16/v16_2f_full/pipeline.py",
        "src/contextmotifsurv_v16/v16_2f_full/verification.py",
        "scripts/v16_2f_full_run.py",
        "scripts/v16_2f_full_verify.py",
        "scripts/v16_2f_full_stdin_bootstrap.py",
        "tests/test_v16_2f_full.py",
    )
    return [ROOT / name for name in names]


def code_hashes() -> dict[str, str]:
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in code_paths()}


def require_python_identity() -> dict[str, Any]:
    comm = Path("/proc/self/comm").read_text(encoding="utf-8").strip()
    tokens = [part.decode("utf-8", "replace") for part in Path("/proc/self/cmdline").read_bytes().split(b"\0") if part]
    if comm != "python":
        raise RuntimeError(f"compute comm is not exactly python: {comm!r}")
    return {"pid": os.getpid(), "ppid": os.getppid(), "comm": comm, "cmdline_tokens": tokens}

