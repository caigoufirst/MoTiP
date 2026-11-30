"""Resume the isolated, authorized PAAD V2 stages; preserve every failed stage."""
from pathlib import Path
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ['environment', 'fixtures', 'graph-fixtures', 'model-fixtures', 'target-selection-fixtures',
              'perturbation-fixtures', 'nested-fixtures', 'integration-fixtures',
              'svd-fixtures', 'union-fixtures', 'build-release', 'verify-release']
FORMAL = ['analysis-lock', 'dictionaries', 'measurements', 'train', 'perturb',
          'statistics', 'accept', 'report']


def write_status(value):
    path = ROOT / 'audit/V2_CONTROLLER_STATUS.json'
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['validation', 'formal'], required=True)
    args = parser.parse_args()
    lock = (ROOT / 'locks/V2_CONTROLLER.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stages = VALIDATION if args.phase == 'validation' else FORMAL
    cfg = ROOT / 'config/PAAD.json'
    receipt = ROOT / ('audit/V2_' + args.phase.upper() + '_COMPLETE.json')
    completed = []
    for stage in stages:
        if (ROOT / 'STOP_REQUESTED').exists():
            write_status(dict(pid=os.getpid(), phase=args.phase, state='stopped_by_marker', completed=completed))
            return 2
        status = dict(pid=os.getpid(), phase=args.phase, stage=stage,
                      state='running', completed=completed.copy(), updated_epoch=time.time())
        write_status(status)
        print(json.dumps(status), flush=True)
        with (ROOT / 'logs' / ('V2_' + stage + '.log')).open('a') as log:
            run = subprocess.run([sys.executable, str(ROOT / 'code/launch.py'), str(cfg),
                                  '--stage', stage], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if run.returncode:
            status.update(state='failed', returncode=run.returncode, updated_epoch=time.time())
            write_status(status)
            print(json.dumps(status), flush=True)
            return run.returncode
        completed.append(stage)
    result = dict(pid=os.getpid(), phase=args.phase, state='complete', passed=True,
                  completed=completed, updated_epoch=time.time())
    write_status(result)
    receipt.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
