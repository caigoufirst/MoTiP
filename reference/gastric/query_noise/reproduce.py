"""Portable verification, arbitrary-answer reconstruction and locked-design rerun."""
from pathlib import Path
import argparse,json,hashlib,shutil,subprocess,sys,os
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(2**20),b''):h.update(x)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--verify-bundle',action='store_true');p.add_argument('--destination');p.add_argument('--offline',action='store_true')
    p.add_argument('--answer');p.add_argument('--sigma-index',type=int,default=1);p.add_argument('--teacher',default='T_POS');p.add_argument('--replicate',type=int,default=0)
    a=p.parse_args()
    if a.verify_bundle:
        m=json.loads((ROOT/'results/DATASET_MANIFEST.json').read_text())
        for row in m['files']:assert (ROOT/row['path']).stat().st_size==row['bytes'] and sha(ROOT/row['path'])==row['sha256'],row['path']
        print(json.dumps(dict(passed=True,files=len(m['files']),read_only=True)));return
    if a.answer:
        sys.path.insert(0,str(ROOT/'code'));from common import np,read,teachers,SIGMAS;from decoder import prepare,apply
        d=next(x for x in read(ROOT/'results/OBSERVATION_LOCK.json')['designs'] if x['design_id']==a.answer)
        z=np.load(ROOT/'datasets'/d['patient_id']/'STATE_NOISE.npz');rec=np.load(ROOT/'datasets'/d['patient_id']/'RECOVERY.npz')
        ti=z['teacher_ids'].tolist().index(a.teacher);di=rec['design_ids'].tolist().index(a.answer);sigma=SIGMAS[a.sigma_index]
        ii=[z['state_ids'].tolist().index(s) for s in d['state_ids']];X=np.array(d['X'],float).reshape(-1,3)
        y=z['true_delta_g'][ii,ti]+sigma*(z['standard_normal'][ii,ti,a.replicate]-z['standard_normal'][0,ti,a.replicate])
        if a.sigma_index:
            pr=prepare(X,np.eye(len(X))+np.ones((len(X),len(X))));b,ans,lo,hi=apply(pr,y[:,None],sigma)
        else:
            from recover_legacy import recover
            X=np.array(d['legacy_X'],float).reshape(-1,3);coef=teachers()[1];r=recover(X,X@coef.T);b=r['beta'][:,ti,None];ans=np.where(np.isfinite(r['answers'][:,ti,None]),r['answers'][:,ti,None],3).astype(int);lo=b;hi=b
        saved=rec['answers'][di,a.sigma_index,:,ti,a.replicate];assert np.array_equal(ans[:,0],saved)
        print(json.dumps(dict(design=a.answer,teacher=a.teacher,replicate=a.replicate,sigma=float(sigma),X=X.tolist(),y=y.tolist(),beta=b[:,0].tolist(),CI_lower=lo[:,0].tolist(),CI_upper=hi[:,0].tolist(),answers=saved.tolist(),answer_codes={'-1':'negative','0':'near_zero','1':'positive','2':'uncertain','3':'nonidentifiable'},saved_answers_exact=True),indent=2));return
    if not a.destination:p.error('choose --verify-bundle, --answer or --destination')
    dest=Path(a.destination).resolve();assert not dest.exists();dest.mkdir(parents=True)
    for folder in ['protocol','inputs','code']:shutil.copytree(ROOT/folder,dest/folder)
    for folder in ['results','datasets','figures','logs','cache','cache/matplotlib']:(dest/folder).mkdir(parents=True,exist_ok=True)
    if (ROOT/'cache/deps').is_dir():shutil.copytree(ROOT/'cache/deps',dest/'cache/deps')
    names=['COMPUTATION_BUDGET.json','RUN_IDENTITY.json','PLAN_SOURCE_VERIFICATION.json','MIGRATION_INPUTS.tsv',
        'S0_COMPLETE.json','S1_COMPLETE.json','CODE_LOCK.json','SHARED_STATE_ALIAS_LOCK.json','SHARED_STATE_ALIAS_LOCK.tsv',
        'CODE_AMENDMENTS.json','S5_AUDIT_FINDING.json',
        'OBSERVATION_LOCK.json','OBSERVATION_LOCK.tsv','PATIENT_LOCK.json','NOISE_LOCK.json','ANALYSIS_LOCK.json',
        'L_ORIGINAL_SUPPORT_AUDIT.tsv','L_ORIGINAL_SUPPORT_SLOT_COUNTS.tsv','L_ORIGINAL_SUPPORT_CANDIDATES.parquet',
        'L_IMBALANCE_REPLAY.tsv','ZERO_NOISE_BRIDGE.tsv','ZERO_NOISE_INTERVAL_BRIDGE.tsv','ZERO_NOISE_AUGMENTED_BRIDGE.tsv','ZERO_NOISE_PATIENT_SEED.tsv']
    for name in names:shutil.copyfile(ROOT/'results'/name,dest/'results'/name)
    if (ROOT/'code_provenance').is_dir():shutil.copytree(ROOT/'code_provenance',dest/'code_provenance')
    if (ROOT/'logs/S5_attempt1_failed.log').is_file():shutil.copyfile(ROOT/'logs/S5_attempt1_failed.log',dest/'logs/S5_attempt1_failed.log')
    (dest/'results/S5_ATTEMPT_LEDGER.tsv').write_text('attempt\tindependent_GLS_mappings\tindependent_lstsq_solves\tindependent_factor_answer_checks\thigh_precision_matrix_inverse_calls\tindependent_noise_key_checks\n80_digit_reference_in_this_rerun\t1\t0\t0\t1\t0\n')
    (dest/'results/RERUN_PROVENANCE.json').write_text(json.dumps(dict(source_bundle=str(ROOT),S0_S1_frozen_receipts_reused=True,offline=a.offline)))
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    for script,args in [('fixtures.py',[]),('simulate.py',[]),('statistics.py',[]),('covariance_precision_audit.py',[]),('verify.py',['--offline'] if a.offline else []),('report.py',[]),('package.py',[])]:
        with (dest/'logs'/(script+'.log')).open('w') as out:subprocess.run([sys.executable,str(dest/'code'/script),*args],cwd=dest,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    print(json.dumps(dict(destination=str(dest),stopped_at='S5',passed=True)))
if __name__=='__main__':main()
