from pathlib import Path
import json
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
RUN_ID = 'v16_3k_multirelation_tissue_graph_v1'
RESULT = ROOT / 'results' / RUN_ID
MANIFEST = ROOT / 'manifests' / RUN_ID
LOG = ROOT / 'logs' / RUN_ID
PROVENANCE = ROOT / 'provenance' / RUN_ID
PYTHON = ROOT.parents[1] / 'envs/contextmotifsurv-migrated-v1/bin/python'
PANEL = ('TCGA-3M-AB47', 'TCGA-BR-7703', 'TCGA-CD-8524')

def now():
    return datetime.now(timezone.utc).isoformat()

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    def encode(v):
        if hasattr(v, 'item'): return v.item()
        if hasattr(v, 'tolist'): return v.tolist()
        if isinstance(v, Path): return str(v)
        raise TypeError(type(v).__name__)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=encode)+'\n')
    tmp.replace(path)

def read_json(path):
    return json.loads(Path(path).read_text())
