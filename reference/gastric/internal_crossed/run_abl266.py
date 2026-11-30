#!/usr/bin/env python3
"""Actual isolated K0--K5 entry; no legacy reproduce/stage driver is invoked."""
import argparse,sys,os,json,shutil,subprocess,datetime
from pathlib import Path
sys.dont_write_bytecode=True

def fresh(destination):
    root=Path(__file__).resolve().parents[1];dest=Path(destination).resolve()
    assert not dest.exists(),'Fresh destination must not already exist.'
    for folder in ['code','protocol','plan']:shutil.copytree(root/folder,dest/folder)
    for folder in ['results','logs','inputs','cache/tmp','cache/xdg','cache/matplotlib','datasets/masks','datasets/states','datasets/patients','figures']:(dest/folder).mkdir(parents=True,exist_ok=True)
    cfg=json.loads((dest/'plan/CONFIG.json').read_text());history=Path(cfg['historical_run'])
    for name in ['actual_cases.tsv','CLINICAL_INPUT_LOCK.tsv','RAW_TRIANGLE_KEY_MAP.json']:shutil.copy2(root/'results'/name,dest/'results'/name)
    for name in ['baseline_CT_CLOSURE_FULL111.npz','bootstrap_draws.npz']:shutil.copy2(history/'inputs'/name,dest/'inputs'/name)
    for p in cfg['patients']:
        (dest/'cache'/p).mkdir();shutil.copy2(history/'cache'/p/'source_array_identity.npz',dest/'cache'/p/'source_array_identity.npz')
    subprocess.run([sys.executable,'-B',str(dest/'plan/verify_plan.py')],cwd=dest,check=True)
    return subprocess.call([sys.executable,'-B',str(dest/'code/run_abl266.py'),'--resume'],cwd=dest)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');parser.add_argument('--stage',choices=['K0','K1','K2','K3','K4','K5']);parser.add_argument('--fresh-run')
    a=parser.parse_args()
    if a.fresh_run:return fresh(a.fresh_run)
    from abl_utils import RUN,OUT,read,js,say,verify_lock
    from pool_runner import run_cases
    def call(script,*args):
        command=[sys.executable,'-B',str(RUN/'code'/script),*args];say('ENTRY_COMMAND',command=command)
        subprocess.run(command,cwd=RUN,check=True)
    stages=[a.stage] if a.stage else ['K0','K1','K2','K3','K4','K5']
    for stage in stages:
        say('STAGE_BEGIN',stage=stage)
        if stage in ['K0','K1','K2'] and (OUT/(stage+'_COMPLETE.json')).exists():
            assert read(OUT/(stage+'_COMPLETE.json'))['passed']
            if stage=='K2':verify_lock()
            say('STAGE_ALREADY_COMPLETE',stage=stage);continue
        if stage=='K0':call('k0_audit.py')
        elif stage=='K1':call('pool_runner.py','K1')
        elif stage=='K2':call('k2_lock.py')
        elif stage=='K3':
            assert read(OUT/'K2_COMPLETE.json')['passed'];verify_lock()
            call('pool_runner.py','K3',str(read(OUT/'RESOURCE_GATE_K2.json')['admitted_workers']));call('production.py','finalize')
        elif stage=='K4':call('k4_statistics.py')
        elif stage=='K5':
            assert read(OUT/'K4_COMPLETE.json')['passed'];verify_lock()
            call('pool_runner.py','K5',str(read(OUT/'RESOURCE_GATE_K2.json')['admitted_workers']))
            call('independent_stats.py');call('deliver.py')
        say('STAGE_FINISH',stage=stage)
    return 0

if __name__=='__main__':sys.exit(main())
