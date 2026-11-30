#!/usr/bin/env python3
"""Copy an implementation into a NEW workspace and bind user-supplied paths.

Prepares files only. Never launches training, downloads, GPU jobs or historical
resume scripts. Full-run input gates still apply after preparation.
"""
from pathlib import Path
import argparse
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workflow',choices=['paad','coad'],required=True)
    parser.add_argument('--paths',type=Path,required=True,help='Completed paths.example.json')
    parser.add_argument('--destination',type=Path,required=True,help='New directory outside the source repository')
    args = parser.parse_args()
    cfg_path = args.paths.expanduser().resolve()
    cfg = json.loads(cfg_path.read_text())
    dest = args.destination.expanduser().resolve()
    if dest.exists() or dest==ROOT or dest.is_relative_to(ROOT) or ROOT.is_relative_to(dest):
        parser.error('Destination must be a new directory outside the source repository.')
    fields=['raw_wsi_root','clinical_table','encoder_checkpoint','bundle_root']
    if args.workflow=='paad':fields+=['metadata_json','sample_sheet','gdc_clinical_json','biospecimen_json']
    for field in fields:
        value = cfg.get(field)
        if not isinstance(value,str) or not value or value.startswith('REQUIRED_'):
            parser.error(f'Missing path: {field}')
        path = Path(value).expanduser()
        path = (cfg_path.parent/path).resolve() if not path.is_absolute() else path.resolve()
        if not path.exists():parser.error(f'Input does not exist: {field}: {path}')
        if dest==path or dest.is_relative_to(path) or path.is_relative_to(dest):
            parser.error(f'Destination overlaps input {field}')
        cfg[field]=str(path)
    # Validate everything before creating anything.
    dest.mkdir(parents=True)
    shutil.copytree(ROOT/'workflows'/args.workflow/'code', dest/'code',ignore=shutil.ignore_patterns('__pycache__','*.so','*.pyc'))
    for name in ('config','audit','environment','locks','logs','results','models','handoff'):
        (dest/name).mkdir()
    cfg.update(work_root=str(dest),output_root=str(dest/'results'),runtime_python=sys.executable)
    if args.workflow=='paad':
        for name in ('SHARED_PROTOCOL.json','SCIENCE_CONFIG.json'):
            shutil.copyfile(ROOT/'protocols/paad'/name,dest/'config'/name)
        cfg['shared_protocol']=str(dest/'config/SHARED_PROTOCOL.json')
    cfg_out=dest/'config'/f'{args.workflow.upper()}.json'
    cfg_out.write_text(json.dumps(cfg,indent=2)+'\n')
    (dest/'PREPARATION.json').write_text(json.dumps(dict(prepared=True,training_started=False,
        historical_analysis_locks_reused=False,inputs_validated_for_existence_only=True,
        workflow=args.workflow,config=str(cfg_out),
        next_step='Follow docs/REPRODUCING.md. Cohort/source integrity and analysis locks must be established before fitting.'),indent=2)+'\n')
    print(f'Workspace prepared: {dest}\nConfig: {cfg_out}\nNo scientific job has been started.')
    if args.workflow=='coad':
        print('Set MOTIP_COAD_WORK_ROOT and MOTIP_COAD_CONFIG before importing local_method. Source preparation assets and receipts are still required for full replay.')

if __name__=='__main__':
    main()
