from pathlib import Path
from ..v16_3.common import now, json_ready, write_json, write_tsv, resolve_path, load_json

ROOT = Path(__file__).resolve().parents[3]
RUN_ID = 'v16_3d_state_stratified_reliability_v1'
RESULT = ROOT / 'results' / RUN_ID
MANIFEST = ROOT / 'manifests' / RUN_ID
LOG = ROOT / 'logs' / RUN_ID
CONFIG = ROOT / 'configs/stages' / (RUN_ID + '.yaml')
PYTHON = ROOT.parents[1] / 'envs/contextmotifsurv-migrated-v1/bin/python'

def assert_authorized():
    import yaml
    conf = yaml.safe_load(CONFIG.read_text())
    assert conf['execution_authorized'] is True
    assert conf['candidate']['representative_seed'] == 11
    for key in ('confirmation_access_authorized', 'new_fit_authorized',
                'new_geometry_authorized', 'new_WSI_header_pixel_authorized',
                'V16_4_execution_authorized'):
        assert conf[key] is False
    return conf
