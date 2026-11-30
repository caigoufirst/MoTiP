#!/usr/bin/env python3
"""Run original numerical fixtures in fresh CPU-only workspaces."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
PAAD_CHECKS = [
    ('fixtures', 'FRONTEND_FIXTURES.json'),
    ('graph-fixtures', 'GRAPH_FIXTURES.json'),
    ('model-fixtures', 'MODEL_COMPONENT_FIXTURES.json'),
    ('target-selection-fixtures', 'TARGET_SELECTION_FIXTURES.json'),
    ('perturbation-fixtures', 'PERTURBATION_FIXTURES.json'),
    ('svd-fixtures', 'SVD_FIXTURES.json'),
    ('union-fixtures', 'UNION_FIXTURES.json'),
]

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')

def isolated_environment(work):
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='')
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','ARROW_NUM_THREADS'):
        env[k] = '1'
    for key, sub in [('TMPDIR','tmp'),('MPLCONFIGDIR','matplotlib'),('XDG_CACHE_HOME','xdg')]:
        p = work/'cache'/sub
        p.mkdir(parents=True, exist_ok=True)
        env[key] = str(p)
    return env

def prepare(workflow, work):
    shutil.copytree(ROOT/'workflows'/workflow/'code', work/'code', ignore=shutil.ignore_patterns('__pycache__','*.so','*.pyc'))
    for name in ('audit','environment','config','locks','results'):
        (work/name).mkdir(parents=True, exist_ok=True)
    cfg = dict(cohort=workflow.upper(), work_root=str(work), output_root=str(work/'results'),
               bundle_root=str(work.parent/'unused_input_bundle'), raw_wsi_root=str(work.parent/'unused_wsi'))
    if workflow == 'paad':
        cfg['shared_protocol'] = str(ROOT/'protocols/paad/SHARED_PROTOCOL.json')
        shutil.copyfile(ROOT/'protocols/paad/SCIENCE_CONFIG.json', work/'config/SCIENCE_CONFIG.json')
    else:
        shutil.copyfile(ROOT/'protocols/coad/REFERENCE_PORT_MANIFEST.json', work/'locks/REFERENCE_PORT_MANIFEST.json')
    path = work/'config'/f'{workflow.upper()}.json'
    write(path, cfg)
    return path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workflow', choices=['all','gastric','paad','coad'], default='all')
    parser.add_argument('--suite', help='Run only this named suite within the selected workflow')
    parser.add_argument('--output', type=Path, help='New empty directory for logs and receipts')
    parser.add_argument('--timeout', type=int, default=600, help='Timeout in seconds per suite')
    args = parser.parse_args()
    known = {name for name,_ in PAAD_CHECKS} | {'candidate-selection','numerics','gastric-primitives'}
    if args.suite and args.suite not in known:
        parser.error('Unknown suite: '+args.suite)
    if args.suite and args.workflow=='paad' and args.suite not in {name for name,_ in PAAD_CHECKS}:
        parser.error('Suite does not belong to PAAD')
    if args.suite and args.workflow=='coad' and args.suite not in {'candidate-selection','numerics'}:
        parser.error('Suite does not belong to COAD')
    if args.suite and args.workflow=='gastric' and args.suite!='gastric-primitives':
        parser.error('Suite does not belong to the gastric checks')
    if sys.version_info < (3,11):
        parser.error('Use Python 3.11 or newer; see environments/README.md')
    if shutil.which('g++') is None:
        parser.error('A C++17 compiler (g++) is required; see environments/README.md')
    if args.output:
        out = args.output.expanduser().resolve()
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = Path(tempfile.mkdtemp(prefix='motip-checks-'))
    all_results = []
    started = time.monotonic()
    for workflow in (['gastric','paad','coad'] if args.workflow == 'all' else [args.workflow]):
        work = out/workflow
        if workflow=='gastric':
            (work/'audit').mkdir(parents=True)
        else:
            cfg = prepare(workflow, work)
        env = isolated_environment(work)
        if workflow=='gastric':
            commands=[('gastric-primitives',[sys.executable,'-B',str(ROOT/'scripts/check_gastric_primitives.py'),
                       '--output',str(work/'audit/GASTRIC_PRIMITIVES.json')],'GASTRIC_PRIMITIVES.json')]
        elif workflow == 'paad':
            commands = [(name,[sys.executable,'-B',str(work/'code/run_cross_cancer.py'),'--config',str(cfg),'--stage',name], receipt) for name, receipt in PAAD_CHECKS]
        else:
            env.update(MOTIP_COAD_CONFIG=str(cfg), MOTIP_COAD_WORK_ROOT=str(work))
            commands = [
                ('candidate-selection',[sys.executable,'-B',str(work/'code/validate_candidate_selection.py')],'CANDIDATE_SELECTION_VALIDATION.json'),
                ('numerics',[sys.executable,'-B',str(work/'code/validate_numerics.py')],'NUMERIC_VALIDATION.json'),
            ]
        for name, command, receipt_name in commands:
            if args.suite and args.suite != name:
                continue
            print(f'Running {workflow}/{name}', flush=True)
            t = time.monotonic()
            log = out/f'{workflow}-{name}.log'
            with log.open('w') as handle:
                try:
                    result = subprocess.run(command, cwd=work, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=args.timeout)
                    code = result.returncode
                except subprocess.TimeoutExpired:
                    code = 124
            path = work/'audit'/receipt_name
            receipt = json.loads(path.read_text()) if path.exists() else {}
            checks = receipt.get('checks', [])
            ok = code == 0 and receipt.get('passed') is True
            all_results.append(dict(workflow=workflow, suite=name, passed=ok, returncode=code,
                checks=len(checks) if isinstance(checks,list) else checks,
                seconds=round(time.monotonic()-t,3), log=log.name,
                receipt=str(path.relative_to(out)) if path.exists() else None))
            print(f'  {"PASS" if ok else "FAIL"}: {all_results[-1]["checks"]} checks', flush=True)
            if not ok:
                print(log.read_text()[-4000:], flush=True)
    packages = {}
    for name in ('numpy','scipy','pandas','shapely','scikit-learn','scikit-survival','Pillow','mpmath','threadpoolctl'):
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name] = None
    report = dict(passed=all(r['passed'] for r in all_results),
        scope='Synthetic CPU fixtures for gastric primitives and frozen PAAD/COAD algorithms; no cohort rerun or GPU use',
        python=sys.version, packages=packages, seconds=round(time.monotonic()-started,3), suites=all_results,
        source_manifest_sha256=hashlib.sha256((ROOT/'provenance/SOURCE_MANIFEST.json').read_bytes()).hexdigest())
    write(out/'CHECK_REPORT.json', report)
    print(f'Report: {out / "CHECK_REPORT.json"}', flush=True)
    return 0 if report['passed'] else 1

if __name__ == '__main__':
    raise SystemExit(main())
