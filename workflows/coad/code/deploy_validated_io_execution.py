#!/usr/bin/env python3
"""Sequential deployment, each formal step gated on completed validations."""
import json
import os
from pathlib import Path
import subprocess
import time

W=Path('/ics/yixuandai/dyx/cross_cancer_runs/COAD_v1')

def main():
    print(json.dumps(dict(deployment_pid=os.getpid())),flush=True)
    deadline=time.monotonic()+1200
    while True:
        p=W/'audit/IO_COMPACT_COMMIT_VALIDATION.json'
        if p.exists():
            if not json.loads(p.read_text()).get('passed'):raise ValueError('Compact commit gate failed')
            break
        if not Path('/proc/1506158').exists():raise RuntimeError('Compact validator exited without passing gate; no deployment')
        if time.monotonic()>deadline:raise TimeoutError('Validation wait exceeded; no deployment')
        time.sleep(5)
    for name in ['prepare_io_execution.py','validate_io_bootstrap.py','handoff_io_execution.py']:
        print(json.dumps(dict(deployment_step=name)),flush=True)
        subprocess.run([str(W/'env/numeric/bin/python'),str(W/'code'/name)],cwd=W,check=True)
    print(json.dumps(dict(deployment_passed=True)),flush=True)

if __name__=='__main__':main()
