"""Reproduce in a fresh isolated output; never overwrite historical results."""
from pathlib import Path
import argparse,shutil,subprocess,sys,json

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--new-output',required=True)
    args=parser.parse_args();source=Path(__file__).resolve().parents[1];run=Path(args.new_output).resolve()
    cfg=json.loads((source/'protocol/GRAPH_VALIDATION_CONFIG.json').read_text())
    assert run.parent==Path(cfg['output_parent']), 'Use a fresh sibling run under the registered output_parent; original scientific assets remain read-only.'
    run.mkdir(parents=False,exist_ok=False)
    for d in ['code','protocol','inputs','results','locks','logs','figures','cache','cache/tmp','cache/matplotlib','cache/xdg','cache/states','cache/patient_results']:(run/d).mkdir(exist_ok=False)
    for folder in ['code','protocol']:
        for p in (source/folder).iterdir():
            if p.is_file():shutil.copy2(p,run/folder/p.name)
    (run/'ORIGIN.json').write_text(json.dumps(dict(reproduced_from=str(source),run=str(run),historical_assets_read_only=True),indent=2)+'\n')
    for name in ['h0_h1.py','h2_gate.py','h3_lock.py','h4_execute.py','ledger_policy.py','analyze.py','finalize.py']:
        with (run/'logs'/('reproduce_'+name+'.log')).open('w') as f:subprocess.run([sys.executable,'-B',str(run/'code'/name)],cwd=run,stdout=f,stderr=subprocess.STDOUT,check=True)
    print(str(run/'RESULTS.html'))

if __name__=='__main__':main()
