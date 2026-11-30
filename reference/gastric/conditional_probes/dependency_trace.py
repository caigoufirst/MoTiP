"""Read-only dependency trace of the exact backbone data constructor; no fits."""
from common import *
from backbone_offsets import engine
def main():
    seen=set()
    def observe(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        p=Path(os.fsdecode(args[0])).absolute()
        if str(p).startswith(('/data/yixuandai/','/data1/yixuandai/')) and RUN not in p.parents and '/project/envs/' not in str(p) and '/.codex/' not in str(p):
            mode=args[1]
            if mode is None or (isinstance(mode,str) and not any(v in mode for v in ['w','a','+'])):seen.add(str(p))
    sys.addaudithook(observe)
    e,d=engine()
    for mod in list(sys.modules.values()):
        f=getattr(mod,'__file__',None)
        if f and str(f).startswith(('/data/yixuandai/','/data1/yixuandai/')) and '/project/envs/' not in str(f) and '/.codex/' not in str(f) and RUN not in Path(f).parents:
            p=Path(f)
            if p.suffix=='.pyc' and Path(str(p).replace('__pycache__/','').split('.cpython-')[0]+'.py').exists():p=Path(str(p).replace('__pycache__/','').split('.cpython-')[0]+'.py')
            seen.add(str(p))
    # The asset manifest is a historical pre-fit anchor, not a newly generated one.
    manifest=e.original.read(e.nf.ROOT/'inputs/asset_manifest.json')
    historical={str(e.nf.ROOT/'inputs'/f'{name}.npy'):digest for name,digest in manifest['files'].items()}
    files={}
    for path in sorted(seen.copy()):
        p=Path(path)
        if not p.is_file() or p.suffix=='.pyc':continue
        digest=sha(p)
        if path in historical:assert digest==historical[path],path
        files[path]=dict(sha256=digest,bytes=p.stat().st_size,capture='exact_read_only_backbone_data_constructor_and_imported_source',historical_asset_hash_verified=path in historical)
    assert set(historical)<=set(files)
    js(RUN/'inputs/backbone_dependency_manifest.json',dict(files=files,captured_at=now(),historical_assets_verified=len(historical),no_models_fit=True))
    say('BACKBONE_DEPENDENCIES_HASHED',files=len(files),historical_assets_verified=len(historical))
if __name__=='__main__':main()
