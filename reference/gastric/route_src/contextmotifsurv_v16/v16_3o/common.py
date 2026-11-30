"""O-only paths and atomic small-file operations."""
from .runtime import ROOT, RUN_ID, RESULT, MANIFEST, LOG, PROVENANCE, PYTHON, now, write_json
from pathlib import Path
import hashlib
import json
PANEL = ('TCGA-3M-AB47', 'TCGA-BR-7703', 'TCGA-CD-8524')
CONTRACT = RUN_ID

def read_json(path):
    return json.loads(Path(path).read_text())

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check_lock():
    lock = read_json(MANIFEST / 'input_lock.json')
    for name, expected in lock['sha256'].items():
        assert digest(MANIFEST / name) == expected, ('frozen_manifest_changed', name)
    return lock
