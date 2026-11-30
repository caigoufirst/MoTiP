"""Paths, constants, and lean persistence helpers for V16-2I."""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime,timezone
from pathlib import Path
from typing import Any,Iterable

import numpy as np
import pandas as pd
import yaml

from contextmotifsurv_v16.v16_2h.common import EndpointSafePidResourceMonitor

RUN_ID="v16_2i_within_wsi_pca_v1"
ROOT=Path(__file__).resolve().parents[3]
RESULT=ROOT/"results"/RUN_ID;LOG=ROOT/"logs"/RUN_ID;MANIFEST=ROOT/"manifests"/RUN_ID;FIGURE=ROOT/"figures"/RUN_ID;PROVENANCE=ROOT/"provenance"/RUN_ID;WORK=ROOT/"work"/RUN_ID
ROOTS=(RESULT,LOG,MANIFEST,FIGURE,PROVENANCE,WORK)
CONFIG=ROOT/"configs/stages/v16_2i_within_wsi_pca_v1.yaml";REGISTRATION=ROOT/"protocol/registrations/v16_2i_within_wsi_pca_v1.yaml"
SOURCE_F=ROOT/"results/v16_2f_full_development_G20_v1";SOURCE_G=ROOT/"results/v16_2g_full_descriptor_ablation_v1";SOURCE_H=ROOT/"results/v16_2h_source_dependence_v1"
H_MANIFEST=ROOT/"manifests/v16_2h_source_dependence_v1/fixed_42_slot_manifest.tsv";H_MEMBERSHIP=ROOT/"manifests/v16_2h_source_dependence_v1/fixed_42_slot_patient_membership.parquet"
PATIENT_ORDER=ROOT/"manifests/v16_2f_full_development_G20_v1/development_patient_order_356.tsv";REFERENCE_POSITIONS=ROOT/"manifests/v16_2_global_tissue_development_v1/fixed_reference_positions.tsv"
DISPLAY_WSI=ROOT/"manifests/v16_2_global_tissue_development_v1/fixed_spatial_check_wsi.tsv";ASSET_MANIFEST=ROOT/"manifests/v16_2e_expansion_pca_panel_v1/local_asset_manifest.parquet";ROLE_MANIFEST=ROOT/"manifests/v16_0_asset_contract_audit_v1/patient_roles.tsv"
P=356;TRAINING_ROWS=17800;REFERENCE_ROWS=300;ALL_ROWS=18100;REFERENCE_PATCHES=52896;D=1536;PCA=32;G=20;SEEDS=(11,23,37,53,71);ANCHOR_SEED=37
FULL_TASK="full_P356";PRESSURE_TASKS=42;PCA_TASKS=43;NEW_MODELS=47

def now()->str:return datetime.now(timezone.utc).isoformat()
def ensure_roots()->None:
    for path in ROOTS:path.mkdir(parents=True,exist_ok=True)
def sha256_file(path:Path,block_size:int=8*1024*1024)->str:
    digest=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda:handle.read(block_size),b""):digest.update(block)
    return digest.hexdigest()
def ordered_hash(values:Iterable[str])->str:return hashlib.sha256("".join(f"{value}\n" for value in values).encode()).hexdigest()
def load_json(path:Path)->dict[str,Any]:
    value=json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value,dict):raise ValueError(path)
    return value
def load_yaml(path:Path)->dict[str,Any]:
    value=yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value,dict):raise ValueError(path)
    return value
def json_ready(value:Any)->Any:
    if isinstance(value,dict):return {str(key):json_ready(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [json_ready(item) for item in value]
    if isinstance(value,np.integer):return int(value)
    if isinstance(value,np.floating):return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value,np.bool_):return bool(value)
    if value is pd.NA:return None
    return value
def _atomic(path:Path,payload:bytes)->None:
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+f".tmp.{os.getpid()}");temporary.write_bytes(payload);os.replace(temporary,path)
def write_json(path:Path,value:Any)->None:_atomic(path,json.dumps(json_ready(value),indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()+b"\n")
def write_yaml(path:Path,value:Any)->None:_atomic(path,yaml.safe_dump(json_ready(value),sort_keys=False,allow_unicode=True).encode())
def write_tsv(path:Path,value:pd.DataFrame)->None:
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+f".tmp.{os.getpid()}");value.to_csv(temporary,sep="\t",index=False,lineterminator="\n");os.replace(temporary,path)
def write_parquet(path:Path,value:pd.DataFrame)->None:
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+f".tmp.{os.getpid()}");value.to_parquet(temporary,index=False);os.replace(temporary,path)
def code_paths()->list[Path]:
    names=("src/contextmotifsurv_v16/v16_2i/__init__.py","src/contextmotifsurv_v16/v16_2i/common.py","src/contextmotifsurv_v16/v16_2i/pipeline.py","src/contextmotifsurv_v16/v16_2i/verification.py","scripts/v16_2i_run.py","scripts/v16_2i_verify.py","scripts/v16_2i_stdin_bootstrap.py","tests/test_v16_2i.py")
    return [ROOT/name for name in names]
def code_hashes()->dict[str,str]:return {str(path.relative_to(ROOT)):sha256_file(path) for path in code_paths()}
def require_python_identity()->dict[str,Any]:
    comm=Path("/proc/self/comm").read_text().strip();tokens=[part.decode("utf-8","replace") for part in Path("/proc/self/cmdline").read_bytes().split(b"\0") if part]
    if comm!="python":raise RuntimeError(f"compute comm is not python: {comm!r}")
    return {"pid":os.getpid(),"comm":comm,"cmdline_tokens":tokens}
def pca_dir(task_id:str)->Path:return RESULT/("full/shared" if task_id==FULL_TASK else f"pressure/{task_id}/shared")
def model_dir(task_id:str,seed:int)->Path:return RESULT/(f"full/fits/seed{seed:03d}" if task_id==FULL_TASK else f"pressure/{task_id}/fit_seed037")
def ordinary_pca_dir(task_id:str)->Path:return SOURCE_G/"arms/B_mean_only/shared" if task_id==FULL_TASK else SOURCE_H/f"slots/{task_id}"
def ordinary_model_dir(task_id:str,seed:int=37)->Path:return SOURCE_G/f"arms/B_mean_only/fits/seed{seed:03d}" if task_id==FULL_TASK else SOURCE_H/f"slots/{task_id}"
