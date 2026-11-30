"""Read original code lock plus explicit, hash-bound engineering amendment."""
from common4 import *
def effective_code_hashes(lock):
    p=RUN/'locks/CODE_AMENDMENT_v2.json'
    if not p.exists():return lock['code_sha256']
    amendment=read(p);assert amendment['base_analysis_lock_sha256']==sha(RUN/'CT_OS_ANALYSIS_LOCK.json')
    assert amendment['clinical_mapping_unchanged'] and amendment['scientific_definition_unchanged']
    return amendment['code_sha256']
