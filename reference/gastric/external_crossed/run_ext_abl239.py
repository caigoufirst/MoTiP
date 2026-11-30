#!/usr/bin/env python3
"""Actual isolated E0--E5 CLI; deterministic resume, no legacy drivers."""
from common import *
import argparse,subprocess
from concurrent.futures import ThreadPoolExecutor,as_completed

def invoke(script,arg=None,log=None):
    cmd=[sys.executable,str(RUN/'code'/script)]+([] if arg is None else [str(arg)])
    target=RUN/'logs'/(log or (Path(script).stem+('_'+str(arg) if arg else '')+'.log'))
    with target.open('a') as f:
        f.write(json.dumps(dict(at=now(),command=cmd))+'\n');f.flush()
        r=subprocess.run(cmd,cwd=RUN,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
    if r.returncode:raise RuntimeError(f'{script} {arg} failed ({r.returncode}); see {target}')

def pool(script,patients,workers,stage):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        pending={ex.submit(invoke,script,p):p for p in patients}
        count=0
        for fut in as_completed(pending):
            try:fut.result()
            except Exception:
                for f in pending:f.cancel()
                raise
            count+=1;say('POOL_PROGRESS',stage=stage,complete=count,total=len(patients),patient=pending[fut],workers=workers)
            if count%4==0:
                assert shutil.disk_usage(RUN).free>=20_000_000_000,'disk reserve reached'
                assert mem_available()>=32*2**30,'RAM reserve reached'
                if stage=='E3':
                    size={c['patient_id']:int(c['historical_max_state_bytes']) for c in CASES}
                    todo=[m for m in read(OUT/'MASK_LOCK.json')['new_unique_states'] if not (RUN/'datasets/states'/m['state_id']/'COMPLETE.json').exists()]
                    expected=sum(size[m['patient_id']] for m in todo)+1_000_000_000
                    resource_gate('E3_runtime',expected,workers,read(OUT/'ENGINE_VALIDATION.json')['peak_bytes'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['all','E0','E1','E2','E3','E4','E5'],default='all');ap.add_argument('--workers',type=int,default=8);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    cap=read(RUN/'protocol/RESOURCE_USER_AMENDMENT.json')['maximum_case_workers'] if (RUN/'protocol/RESOURCE_USER_AMENDMENT.json').exists() else 8
    assert 1<=args.workers<=cap
    with (RUN/'locks/controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'E5_COMPLETE.json').exists():
            assert read(OUT/'E5_COMPLETE.json')['passed']
            for item in read(OUT/'DATASET_MANIFEST.json')['files']:
                p=RUN/item['path'];assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],p
            for item in rows(OUT/'DELIVERY_HASHES.tsv'):
                p=RUN/item['path'];assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],p
            say('COMPLETED_DELIVERY_REVERIFIED',scientific_calls=0);return
        for stage in PLAN['stages']:
            if args.stage not in ['all',stage]:continue
            if (OUT/(stage+'_COMPLETE.json')).exists():
                assert read(OUT/(stage+'_COMPLETE.json'))['passed']
                if stage in ['E2','E3','E4']:
                    from runtime import verify_lock
                    verify_lock()
                if stage=='E3':
                    for m in read(OUT/'MASK_LOCK.json')['new_unique_states']:verify_receipt(RUN/'datasets/states'/m['state_id'])
                say('STAGE_REUSED',stage=stage);continue
            if stage=='E0':invoke('audit_e0.py')
            elif stage=='E1':
                assert read(OUT/'E0_COMPLETE.json')['passed'];invoke('inherited_records.py');invoke('engine_e1.py','fixture')
                initial=PATIENTS[:2];pool('engine_e1.py',initial,2,'E1_calibration')
                peak=max(read(RUN/'datasets/patients'/p/'E1_COMPLETE.json')['peak_rss_bytes'] for p in initial)
                gate=resource_gate('E1_workers',PLAN['resources']['estimated_new_state_bytes']+3_000_000_000,args.workers,peak)
                pool('engine_e1.py',PATIENTS[2:],gate['admitted_workers'],'E1');invoke('engine_e1.py','finalize')
            elif stage=='E2':invoke('lock_e2.py')
            elif stage=='E3':
                assert read(OUT/'E2_COMPLETE.json')['passed'];gate=read(OUT/'RESOURCE_GATE_E2.json')
                pool('production_e3.py',PATIENTS,min(args.workers,gate['admitted_workers']),'E3');invoke('production_e3.py','finalize')
            elif stage=='E4':invoke('statistics_e4.py')
            elif stage=='E5':
                peak=read(OUT/'ENGINE_VALIDATION.json')['peak_bytes']
                gate=resource_gate('E5_workers',100_000_000,args.workers,peak)
                pool('independent_validate.py',PATIENTS,gate['admitted_workers'],'E5');invoke('independent_stats.py');invoke('deliver_e5.py')
            say('STAGE_PASS',stage=stage)
        say('REQUESTED_STAGES_FINISHED',stage=args.stage)
if __name__=='__main__':
    try:main()
    except Exception as ex:
        js(OUT/'LAST_CONTROLLER_FAILURE.json',dict(at=now(),error=repr(ex),traceback=traceback.format_exc(),technical_failure_not_zero=True));raise
