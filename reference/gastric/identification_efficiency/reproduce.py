"""Reproduce V1.21 in a new persistent directory; stops after P5."""
from pathlib import Path
import argparse,json,shutil,subprocess,sys,datetime

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--destination',required=True);parser.add_argument('--execute',action='store_true');a=parser.parse_args()
    source=Path(__file__).resolve().parents[1];dest=Path(a.destination).resolve()
    commands=[('P0','p0_audit.py',[]),('P1 fixtures','fixtures.py',[]),('P1 originals','original_pipeline.py',['P1']),
        ('P1 engineering','stages.py',['P1']),('P1 independent','engineering_independent.py',[]),
        ('P2 originals','original_pipeline.py',['P2']),('P2 locks and final resources','stages.py',['P2']),
        ('P3 all locked states','stages.py',['P3']),('P4 co-primary analyses','analysis.py',[]),
        ('P5 independent acceptance','p5_validate.py',[]),('P5 figures and report','report.py',[]),('P5 package and STOP','package.py',[])]
    print(json.dumps(dict(source=str(source),new_destination=str(dest),python=sys.executable,commands=[dict(stage=n,script=s,args=e) for n,s,e in commands],execute=a.execute),indent=2))
    if not a.execute:return
    assert not dest.exists(),'Refuse existing output root'
    assert not dest.is_relative_to(Path('/tmp')),'A persistent output directory is required'
    dest.mkdir(parents=True,exist_ok=False)
    for name in ['inputs','results','logs','cache','datasets','figures','code_provenance']: (dest/name).mkdir()
    shutil.copytree(source/'protocol',dest/'protocol');shutil.copytree(source/'code',dest/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    if (source/'code_provenance').exists():shutil.copytree(source/'code_provenance',dest/'code_provenance',dirs_exist_ok=True)
    shutil.copy2(source/'results/RUNTIME_WORKER_CONFIG.json',dest/'results/RUNTIME_WORKER_CONFIG.json')
    (dest/'results/WRITE_PERMISSION_PROBE.json').write_text(json.dumps(dict(root=str(dest),at=datetime.datetime.now(datetime.timezone.utc).isoformat(),write_probe=True,historical_assets_read_only=True,disk=dict(zip(['total','used','free'],shutil.disk_usage(dest)))),indent=2)+'\n')
    for stage,script,extra in commands:
        print(stage,flush=True)
        with (dest/'logs'/('reproduce_'+script.replace('.py','')+'_'+('_'.join(extra) or 'main')+'.log')).open('a') as log:
            r=subprocess.run([sys.executable,'-B','-u',str(dest/'code'/script),*extra],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError(stage+' failed; stop at the hard gate, never omit patients/doses or impute a technical failure as zero')
    print('P5 complete; stopped. '+str(dest/'RESULTS.html'),flush=True)

if __name__=='__main__':main()
