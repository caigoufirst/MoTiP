"""Read-only, no-fit verification of an existing final run."""
from pathlib import Path
import hashlib,json,sys
run=Path(__file__).resolve().parents[1]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def main():
    manifest=json.loads((run/'outputs_manifest.json').read_text());bad=[]
    for rec in manifest['artifacts']:
        p=run/rec['path']
        if not p.is_file() or p.stat().st_size!=rec['bytes'] or sha(p)!=rec['sha256']:bad.append(rec['path'])
    validation=json.loads((run/'results/VALIDATION_COMPLETE.json').read_text());close=json.loads((run/'results/TRIANGLE_L1_CLOSEOUT.json').read_text());assert validation['status']=='passed' and validation['F0_F5_complete'] and close['triangle_L1_complete'] and not close['layer3_started']
    if bad:print(json.dumps({'status':'failed','bad_artifacts':bad}));sys.exit(1)
    print(json.dumps({'status':'passed','artifacts_verified':len(manifest['artifacts']),'triangle_L1_complete':True,'layer3_started':False,'new_fits':0,'read_only':True}))
if __name__=='__main__':main()
