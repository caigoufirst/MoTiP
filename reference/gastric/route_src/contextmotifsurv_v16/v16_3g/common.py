from pathlib import Path
from ..v16_3.common import now, json_ready, write_json, write_tsv, resolve_path, load_json

ROOT = Path(__file__).resolve().parents[3]
RUN_ID = 'v16_3g_frozen_prototype_patch_assignment_v1'
RESULT = ROOT / 'results' / RUN_ID
MANIFEST = ROOT / 'manifests' / RUN_ID
LOG = ROOT / 'logs' / RUN_ID
CONFIG = ROOT / 'configs/stages' / (RUN_ID + '.yaml')
PYTHON = ROOT.parents[1] / 'envs/contextmotifsurv-migrated-v1/bin/python'
ASSIGNMENT_ID = 'patch_to_frozen_seed11_prototype_probe_v1'
PANEL = ('TCGA-3M-AB47', 'TCGA-BR-7703', 'TCGA-CD-8524')

def assert_authorized():
    import yaml
    conf = yaml.safe_load(CONFIG.read_text())
    assert conf['execution_authorized'] is True
    assert conf['candidate']['representative_seed'] == 11
    assert conf['scope']['max_assignments'] == 365
    for key in ('confirmation_access_authorized', 'new_fit_authorized',
                'new_WSI_header_pixel_authorized', 'V16_4_execution_authorized',
                'production_method_adopted', 'v3_formally_adopted'):
        assert conf[key] is False
    return conf
