"""Reproduce J0-J5 in a NEW directory only, never edit historical runs/models."""
from pathlib import Path
import argparse,subprocess,shutil,json,datetime,os,concurrent.futures,hashlib
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parents[1]
PYTHON='/data/yixuandai/project/envs/contextmotifsurv-v16-3p-v1/bin/python'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path);parser.add_argument('--workers',type=int,default=12);parser.add_argument('--publish-findings',action='store_true',help='explicitly append after acceptance; by default a reproduction leaves shared findings unchanged');args=parser.parse_args()
    dest=args.output or HERE.parent/('baseline_motif_tissue_roles_v1_15_'+datetime.datetime.now(ZoneInfo('Asia/Hong_Kong')).strftime('%Y%m%d_%H%M%S'))
    dest=dest.absolute();assert not dest.exists() and dest!=HERE
    dest.mkdir();shutil.copytree(HERE/'code',dest/'code');shutil.copytree(HERE/'protocol',dest/'protocol')
    scratch=Path('/tmp')/dest.name;assert not scratch.exists();scratch.mkdir()
    for d in ['cache','artifacts']:(scratch/d).mkdir();(dest/d).symlink_to(scratch/d,target_is_directory=True)
    for d in ['results','figures','inputs','logs','rule_models','backups']:(dest/d).mkdir()
    for d in ['tmp','matplotlib','xdg']:(dest/'cache'/d).mkdir()
    (dest/'results/STORAGE_LAYOUT.json').write_text(json.dumps(dict(run=str(dest),scratch=str(scratch),cache=str(scratch/'cache'),large_artifacts=str(scratch/'artifacts'),historical_assets_untouched=True),indent=2))
    if (HERE/'results/FINDINGS_UPDATE.json').exists():
        receipt=HERE/'results/FINDINGS_UPDATE.json';(dest/'inputs/reproduction_lineage.json').write_text(json.dumps(dict(accepted_source_run=str(HERE),findings_update_receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest()),indent=2))
    def call(argv,log):
        with (dest/'logs'/log).open('w') as f:result=subprocess.run([PYTHON,'-B',*argv],cwd=dest,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(str(dest/'logs'/log))
    call(['code/roles_prepare.py','initialize'],'J0.log')
    cases=[r.split('\t')[0] for r in (dest/'protocol/NODE_ROLE_CASES.tsv').read_text().splitlines()[1:]]
    def prep(p):call(['code/roles_prepare.py','patient',p],'prepare_'+p+'.log')
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:list(pool.map(prep,cases))
    call(['code/roles_prepare.py','finish'],'J1_finish.log');call(['code/roles_match.py'],'J2.log')
    print((dest/'results/RESOURCE_ESTIMATE.json').read_text(),flush=True)
    def edit(p):call(['code/roles_execute.py',p],'execute_'+p+'.log')
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:list(pool.map(edit,cases))
    for script in ['roles_assemble.py','roles_rules.py','roles_report.py','roles_explain_paired_blocks.py','roles_verify.py','roles_delivery.py']:
        call(['code/'+script],script+'.log')
    if args.publish_findings:call(['code/roles_publish.py'],'publish.log')
    print(json.dumps({'run':str(dest),'stopped':'J5','heldout_tissue_edit_started':False},ensure_ascii=False))

if __name__=='__main__':main()
