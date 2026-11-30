"""Read-only verification of the delivered files (optionally historical assets)."""
from pathlib import Path
import hashlib,json,argparse,concurrent.futures

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--historical',action='store_true');args=parser.parse_args()
    run=Path(__file__).resolve().parents[1];v=json.loads((run/'results/FINAL_ARTIFACT_VERIFICATION.json').read_text())
    for name,r in v['artifacts'].items():assert sha(run/name)==r['sha256'],name
    if args.historical:
        assets=json.loads((run/'inputs_manifest.json').read_text())['inputs']
        def check(item):p,r=item;assert sha(p)==r['sha256'],p
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:list(ex.map(check,assets.items()))
    closed=json.loads((run/'results/GRAPH_VALIDATION_CLOSEOUT.json').read_text())
    assert closed['H0_H5_complete'] and closed['graph_validation_complete'] and not closed['layer3_complete'] and not closed['tissue_edit_started']
    print(json.dumps(dict(passed=True,artifacts=len(v['artifacts']),historical_rechecked=args.historical,closeout=closed),ensure_ascii=False))

if __name__=='__main__':main()
