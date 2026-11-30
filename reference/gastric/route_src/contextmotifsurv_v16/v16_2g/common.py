"""Paths and lean persistence helpers for V16-2G."""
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

RUN_ID = "v16_2g_full_descriptor_ablation_v1"
ROOT = Path(__file__).resolve().parents[3]
RESULT = ROOT / "results" / RUN_ID
LOG = ROOT / "logs" / RUN_ID
MANIFEST = ROOT / "manifests" / RUN_ID
FIGURE = ROOT / "figures" / RUN_ID
PROVENANCE = ROOT / "provenance" / RUN_ID
WORK = ROOT / "work" / RUN_ID
ROOTS = (RESULT, LOG, MANIFEST, FIGURE, PROVENANCE, WORK)

CONFIG = ROOT / "configs/stages/v16_2g_full_descriptor_ablation_v1.yaml"
REGISTRATION = ROOT / "protocol/registrations/v16_2g_full_descriptor_ablation_v1.yaml"
SOURCE_RUN = "v16_2f_full_development_G20_v1"
SOURCE_RESULT = ROOT / "results" / SOURCE_RUN
SOURCE_MANIFEST = ROOT / "manifests" / SOURCE_RUN
ASSET_MANIFEST = ROOT / "manifests/v16_2e_expansion_pca_panel_v1/local_asset_manifest.parquet"
ROLE_MANIFEST = ROOT / "manifests/v16_0_asset_contract_audit_v1/patient_roles.tsv"
REFERENCE_POSITIONS_PATH = ROOT / "manifests/v16_2_global_tissue_development_v1/fixed_reference_positions.tsv"
DISPLAY_WSI_PATH = ROOT / "manifests/v16_2_global_tissue_development_v1/fixed_spatial_check_wsi.tsv"

P = 356
G = 20
PCA_DIMENSION = 32
SEEDS = (11, 23, 37, 53, 71)
TRAINING_ROWS = 17800
REFERENCE_ROWS = 300
ALL_ROWS = 18100
REFERENCE_POSITIONS = 52896
PATIENT_MINIMUM = 72
ARMS = ("A_mean_std", "B_mean_only", "C_std_only")
NEW_ARMS = ("B_mean_only", "C_std_only")
ARM_SLICES = {
    "A_mean_std": (0, 3072),
    "B_mean_only": (0, 1536),
    "C_std_only": (1536, 3072),
}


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


def ordered_hash(values: Iterable[str]) -> str:
    payload = "".join(f"{value}\n" for value in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(path)
    return value


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(path)
    return value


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


def _atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def write_json(path: Path, value: Any) -> None:
    _atomic(path, json.dumps(json_ready(value), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")


def write_yaml(path: Path, value: Any) -> None:
    _atomic(path, yaml.safe_dump(json_ready(value), sort_keys=False, allow_unicode=True).encode("utf-8"))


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


def boolean_series(value: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(value.dtype):
        return value.fillna(False).astype(bool)
    return value.map(lambda item: False if pd.isna(item) else str(item).lower() in {"true", "1", "yes"}).astype(bool)


def code_paths() -> list[Path]:
    names = (
        "src/contextmotifsurv_v16/v16_2g/__init__.py",
        "src/contextmotifsurv_v16/v16_2g/common.py",
        "src/contextmotifsurv_v16/v16_2g/pipeline.py",
        "src/contextmotifsurv_v16/v16_2g/verification.py",
        "scripts/v16_2g_run.py", "scripts/v16_2g_verify.py", "scripts/v16_2g_stdin_bootstrap.py",
        "tests/test_v16_2g.py",
    )
    return [ROOT / name for name in names]


def code_hashes() -> dict[str, str]:
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in code_paths()}


def require_python_identity() -> dict[str, Any]:
    comm = Path("/proc/self/comm").read_text(encoding="utf-8").strip()
    tokens = [part.decode("utf-8", "replace") for part in Path("/proc/self/cmdline").read_bytes().split(b"\0") if part]
    if comm != "python":
        raise RuntimeError(f"compute comm is not python: {comm!r}")
    return {"pid": os.getpid(), "comm": comm, "cmdline_tokens": tokens}


def model_dir(arm: str, seed: int) -> Path:
    if arm == "A_mean_std":
        return SOURCE_RESULT / f"fits/seed{seed:03d}"
    return RESULT / f"arms/{arm}/fits/seed{seed:03d}"


def shared_dir(arm: str) -> Path:
    if arm == "A_mean_std":
        return SOURCE_RESULT / "shared"
    return RESULT / f"arms/{arm}/shared"

