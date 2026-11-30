#!/usr/bin/env python3
"""Prepare an empty isolated rerun; never copies datasets or old accounting."""
import argparse,shutil,subprocess,sys,json
from pathlib import Path
from datetime import datetime,timezone,timedelta
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--destination',required=True);ap.add_argument('--execute',action='store_true');a=ap.parse_args()
    source=Path(__file__).resolve().parents[1];dest=Path(a.destination).absolute();assert not dest.exists(),'Destination must not exist'
    assert dest.parent==source.parent and dest.name.startswith('paper_external_location_recipient_ABL239_run_')
    dest.mkdir()
    for name in ['code','plan','protocol']:shutil.copytree(source/name,dest/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ['results','inputs','locks','logs','checkpoints','cache/tmp','cache/xdg','cache/matplotlib','datasets/states','datasets/masks','datasets/patients','datasets/calibration','figures']:(dest/name).mkdir(parents=True,exist_ok=True)
    (dest/'RUN_IDENTITY.json').write_text(json.dumps(dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),source_delivery=str(source),run=str(dest),scope='fresh E0-E5 replay',old_datasets_copied=False,old_budget_inherited=False),indent=2)+'\n')
    command=[sys.executable,str(dest/'code/run_ext_abl239.py'),'--stage','all','--workers','32','--resume'];print(' '.join(command),flush=True)
    if a.execute:subprocess.run(command,cwd=dest,check=True)
if __name__=='__main__':main()
