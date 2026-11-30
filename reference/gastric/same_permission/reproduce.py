"""Portable local audit or complete rerun in a new persistent directory."""
from pathlib import Path
import argparse,json,hashlib,shutil,subprocess,sys,os

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(2**20),b''):h.update(x)
    return h.hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify-bundle',action='store_true');parser.add_argument('--destination');a=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    if a.verify_bundle:
        manifest=json.loads((root/'results/DATASET_MANIFEST.json').read_text());count=0
        for r in manifest['files']:
            p=root/r['path'];assert p.resolve().is_relative_to(root);assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],str(p);count+=1
        # No external historical path or experiment runtime needed for bundle identity verification.
        print(json.dumps({'passed':True,'local_files_verified':count,'historical_assets_opened':0,'read_only':True}));return
    if not a.destination:parser.error('Use --verify-bundle, or --destination NEW_PERSISTENT_DIRECTORY for a full registered rerun.')
    dest=Path(a.destination).resolve();assert not dest.exists(),'destination must be new'
    dest.mkdir(parents=True)
    for folder in ['code','protocol','code_provenance']:shutil.copytree(root/folder,dest/folder)
    for folder in ['results','logs','cache','figures','datasets/original_metadata','datasets/states','datasets/identification']:(dest/folder).mkdir(parents=True,exist_ok=True)
    (dest/'results/RUN_IDENTITY.json').write_text(json.dumps({'run':str(dest),'origin_run':str(root),'full_registered_rerun':True,'stop':'R5'},indent=2))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for script,args in [('stages.py',['R0']),('stages.py',['R1']),('stages.py',['R2']),('identify.py',[]),('analyze.py',[]),('finish.py',[])]:
        with (dest/'logs'/(script+'_'+('_'.join(args) or 'main')+'.log')).open('w') as f:subprocess.run([sys.executable,str(dest/'code'/script),*args],cwd=dest,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    print(dest/'RESULTS.html')

if __name__=='__main__':main()
