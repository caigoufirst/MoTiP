from pathlib import Path
import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
RUN_ID = 'v16_3_candidate_validation_v1'
RESULT = ROOT / 'results' / RUN_ID
MANIFEST = ROOT / 'manifests' / RUN_ID
LOG = ROOT / 'logs' / RUN_ID
CONFIG = ROOT / 'configs/stages' / (RUN_ID + '.yaml')
PYTHON = ROOT.parents[1] / 'envs/contextmotifsurv-migrated-v1/bin/python'

def now():
    return datetime.now(timezone.utc).isoformat()

def json_ready(value):
    if isinstance(value, dict): return {str(k): json_ready(v) for k,v in value.items()}
    if isinstance(value, (list, tuple, set)): return [json_ready(v) for v in value]
    if isinstance(value, Path): return str(value)
    if isinstance(value, np.ndarray): return json_ready(value.tolist())
    if isinstance(value, np.generic): return json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(json_ready(value), indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)

def write_tsv(path, frame):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(frame, pd.DataFrame): frame = pd.DataFrame(frame)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    frame.to_csv(temp, sep='\t', index=False); temp.replace(path)

def resolve_path(path):
    path = Path(path)
    if not path.is_absolute(): return ROOT / path
    mappings = yaml.safe_load((ROOT / 'configs/runtime/paths.migrated.yaml').read_text())['prefix_mappings']
    for item in sorted(mappings, key=lambda x: -len(x['old'])):
        try: tail = path.relative_to(item['old'])
        except ValueError: continue
        return Path(item['new']) / tail
    if path.is_relative_to(ROOT.parents[1]): return path
    raise ValueError(f'unmapped external path: {path}')

def load_json(path): return json.loads(Path(path).read_text())

def fixed_six():
    frame = pd.read_csv(ROOT / 'manifests/v16_2_global_tissue_development_v1/fixed_spatial_check_wsi.tsv', sep='\t')
    frame['patient_id'] = frame.wsi_id.str.slice(0,12)
    return frame

def assert_authorized():
    conf = yaml.safe_load(CONFIG.read_text())
    assert conf['execution_authorized'] is True
    assert conf['candidate']['representative_seed'] == 11
    assert conf['confirmation_access_authorized'] is False
    return conf
