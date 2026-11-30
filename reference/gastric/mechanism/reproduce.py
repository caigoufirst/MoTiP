"""Explicit manual rerun into a new isolated directory; never overwrites a historical run."""
from pathlib import Path
import argparse,datetime,shutil,json,subprocess,os,sys
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--new-run',action='store_true',required=True);args=parser.parse_args()
    source=Path(__file__).resolve().parents[1];stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');dest=source.parent/('motif_structure_mechanism_SM1_run_'+stamp);dest.mkdir()
    for name in ['protocol','code']:shutil.copytree(source/name,dest/name)
    for name in ['locks','audit','results','tables','ledgers','figures','cards','datasets','logs','cache']:(dest/name).mkdir()
    config=json.loads((source/'CONFIG.json').read_text());config.update(run=str(dest),status='executing_manual_reproduction');(dest/'CONFIG.json').write_text(json.dumps(config,indent=2));(dest/'logs/START.json').write_text(json.dumps({'started':stamp,'stop_after':'SM6','reproduction_of':str(source)}))
    python='/data/yixuandai/project/envs/contextmotifsurv-v16-3p-v1/bin/python';env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    for script in ['sm0.py','sm1.py','trace_local.py','trace_members.py','sm2.py','sm3.py','sm4.py','sm5.py','enrich_delivery.py','plot_rewire_detail.py','validate_saved.py']:
        with (dest/'logs'/(script+'.log')).open('w') as f:subprocess.run([python,str(dest/'code'/script)],cwd=dest,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    print(dest)
if __name__=='__main__':main()
