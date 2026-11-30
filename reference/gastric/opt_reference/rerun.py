"""Rerun in a new isolated timestamp directory; never overwrite this run."""
import os,sys,json,shutil,datetime,subprocess
from pathlib import Path
SOURCE=Path(__file__).resolve().parents[1]

def main():
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');dest=SOURCE.parent/('motif_optimization_supplement_OPT1_run_'+stamp);dest.mkdir()
    for n in ['code','protocol']:shutil.copytree(SOURCE/n,dest/n)
    for n in ['results','logs','locks','validation','datasets','figures','inputs','cache/tmp','cache/matplotlib','cache/xdg']:(dest/n).mkdir(parents=True,exist_ok=True)
    shutil.copy2(SOURCE/'results/actual_cases.tsv',dest/'results/actual_cases.tsv')
    shutil.copy2(SOURCE/'results/PROTECTED_START.tsv',dest/'results/PROTECTED_START.tsv');shutil.copy2(SOURCE/'results/ASSET_AUDIT.json',dest/'results/ASSET_AUDIT.json')
    (dest/'RUN_ID.json').write_text(json.dumps(dict(run=str(dest),rerun_source=str(SOURCE),source_read_only=True),indent=2))
    def call(script,*args):
        with (dest/'logs'/('_'.join([Path(script).stem,*args])+'.log')).open('a') as f:subprocess.run([sys.executable,'-B',str(dest/'code'/script),*args],cwd=dest,stdout=f,stderr=subprocess.STDOUT,check=True)
    for stage in ['opt0','opt2a','opt2b']:call('metadata_opt.py',stage)
    call('select_opt.py');call('pipeline.py','engineering');call('run_validation.py','engineering');call('check_direct_mapping.py');call('pipeline.py','science');call('run_validation.py','science');call('summarize_opt.py');call('common_range.py');call('validate_saved_design.py');call('validate_range_support.py');call('validate_protocol.py');call('deliver_opt.py')
    # Do not redirect this final command into the tree it hashes.
    subprocess.run([sys.executable,'-B',str(dest/'code/finalize_manifest.py')],cwd=dest,check=True)
    print(dest)

if __name__=='__main__':main()
