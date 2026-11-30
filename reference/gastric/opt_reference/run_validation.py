from common import *
from pipeline import run_tasks

def main():
    mode=sys.argv[1];tasks=[]
    stages=['engineering'] if mode.startswith('engineering') else ['OPT3','OPT4','OPT5']
    for stage in stages:
        for p in sorted((RUN/'datasets'/stage).glob('*/COMPLETE.json')):
            receipt=RUN/'validation'/(stage+'_'+p.parent.name+'.json')
            if not receipt.exists():tasks.append(('validate_saved.py',stage,p.parent.name))
    results=run_tasks(tasks,'VALIDATION_'+mode)
    assert all(r['exit_code']==0 for r in results),results
    if mode=='engineering':
        complete=read(OUT/'OPT1_COMPLETE.json');receipts=[read(p) for p in (RUN/'validation').glob('engineering_*.json') if not p.name.endswith('_FAILED.json')];assert len(receipts)==6 and all(r['passed'] for r in receipts);complete['independent_saved_asset_validation_passed']=True;js(OUT/'OPT1_COMPLETE.json',complete)
    elif mode=='science':
        js(OUT/'INDEPENDENT_SCIENCE_COMPLETE.json',dict(at=now(),passed=True,results=results))

if __name__=='__main__':main()
