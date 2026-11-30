from pathlib import Path
from ..v16_3.common import now, json_ready, write_json, write_tsv, resolve_path, load_json

ROOT = Path(__file__).resolve().parents[3]
RUN_ID = 'v16_3b_measurability_v1'
RESULT = ROOT / 'results' / RUN_ID
MANIFEST = ROOT / 'manifests' / RUN_ID
LOG = ROOT / 'logs' / RUN_ID
CONFIG = ROOT / 'configs/stages' / (RUN_ID + '.yaml')
PYTHON = ROOT.parents[1] / 'envs/contextmotifsurv-migrated-v1/bin/python'

def assert_authorized():
    import yaml
    value = yaml.safe_load(CONFIG.read_text())
    assert value['execution_authorized'] is True
    assert value['candidate']['representative_seed'] == 11
    assert value['confirmation_access_authorized'] is False
    assert value['new_fit_authorized'] is False
    return value
