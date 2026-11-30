"""Explicit full rerun only, always in a fresh timestamp directory; no old code execution."""
from pathlib import Path
import argparse,datetime,json,shutil,subprocess,os,sys

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true',help='actually run the authorized F0-F5 training and perturbation protocol in a NEW directory');args=parser.parse_args()
    if not args.execute:parser.error('Full rerun needs --execute; for existing artifacts use verify_artifacts.py (no training).')
    origin=Path(__file__).resolve().parents[1];cfg=json.loads((origin/'protocol/TRIANGLE_CLOSEOUT_CONFIG.json').read_text());run=Path(cfg['output_parent'])/(cfg['output_prefix']+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'));run.mkdir(exist_ok=False)
    for name in ['code','protocol']:shutil.copytree(origin/name,run/name)
    for name in ['inputs','results','models','figures','logs','locks','environment','cache']:(run/name).mkdir()
    roots=[Path(cfg['sources'][key]) for key in ['triangle_run','c02_c03_run','triangle_prepare_run','triangle_pilot_run','triangle_member_run']]+[Path(cfg['sources']['triangle_run']).parent/'baseline_motif_perturbation_plan_20261015'];snap={}
    for root in roots:snap[str(root)]={str(f.relative_to(root)):{'size':f.stat().st_size,'mtime_ns':f.stat().st_mtime_ns} for f in root.rglob('*') if f.is_file()}
    (run/'inputs/historical_inventory_before.json').write_text(json.dumps(snap));(run/'RUN_PATH.txt').write_text(str(run)+'\n');env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
    for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS']:env[key]='1'
    for name in ['f0_setup','f1_catalogue','instance_coordinates','f2_train','f3_perturb','f4_evidence','f4_reused_position','f4_dose_intervals','f4_figures','f5_numeric','f5_hard','f5_budget_columns','f5_report','f5_finalize']:
        print(name,str(run),flush=True)
        with (run/f'logs/{name}.log').open('w') as log:subprocess.run([cfg['python'],'-B','-u',str(run/f'code/{name}.py')],cwd=run,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    subprocess.run([cfg['python'],'-B',str(run/'code/verify_artifacts.py')],cwd=run,env=env,check=True);print('Completed F5; layer3_started=false; '+str(run),flush=True)
if __name__=='__main__':main()
