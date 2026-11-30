from abl_utils import *
import re, platform, importlib.metadata

def main():
    assert read(RUN/'plan/PLAN_CHECKS.json')['status']=='PASS'
    expected={}
    def add(p,entry=None):
        p=str(Path(p).resolve())
        if entry:
            n=entry.get('bytes',entry.get('size'));digest=entry['sha256']
            if p in expected:assert expected[p]==(n,digest),p
            expected[p]=(n,digest)
        else:expected.setdefault(p,(None,None))
    for x in read(RUN/'plan/REFERENCE_SOURCES.json')['files']:add(x['path'],x)
    # Audit the relevant closure of the frozen historical dependency manifest.
    external=read(H/'results/EXTERNAL_DEPENDENCIES.json')['files']
    for x in external:
        matches=re.findall(r'TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}',x['path'])
        if not matches or any(s in PATIENTS for s in matches):add(x['path'],x)
    hm=read(H/'results/DATASET_MANIFEST.json')['outputs']
    for x in hm:
        rel=x['path'];matches=re.findall(r'TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}',rel)
        if (not matches and rel.startswith(('code/','protocol/','inputs/','results/'))) or any(s in PATIENTS for s in matches):add(H/rel,x)
    for p in (RUN/'plan').rglob('*'):
        if p.is_file():add(p)
    for p in Path('/data/yixuandai/dyx/paper_latest').glob('*'):
        if p.is_file():add(p)
    rows=[];fail=[]
    for i,(p,(size,digest)) in enumerate(sorted(expected.items())):
        path=Path(p)
        if not path.is_file():fail.append(dict(path=p,error='missing'));continue
        stat=path.stat();actual=sha(path)
        if size is not None and (size!=stat.st_size or digest!=actual):fail.append(dict(path=p,error='identity mismatch',expected_sha256=digest,actual_sha256=actual))
        rows.append(dict(path=p,bytes=stat.st_size,sha256=actual,mtime_ns=stat.st_mtime_ns,read_only=True))
        if i%500==0:say('K0_HASH_PROGRESS',checked=i,total=len(expected))
    save('PROTECTED_INPUTS_START.tsv',rows)
    # Prime per-process frozen read registry with audited identities.
    INPUTS.update({x['path']:dict(size=x['bytes'],sha256=x['sha256'],mtime_ns=x['mtime_ns']) for x in rows if not Path(x['path']).is_relative_to(RUN)})
    js(RUN/'inputs_manifest.json',dict(inputs=INPUTS,historical_assets_read_only=True))
    assert not fail,fail
    cases=frame(OUT/'actual_cases.tsv');assert cases.patient_id.tolist()==PATIENTS
    identities=frame(H/'results/PATIENT_MODEL_IDENTITY.tsv');identities=identities[identities.patient_id.isin(PATIENTS)&identities.model_identity.eq(PRIMARY)]
    assert len(identities)==30 and identities.test.all() and not identities.training.any()
    # Preserve every original definition needed by the sole predictor and its backbone.
    from repository import Repository
    from frozen_forward import FrozenForward
    ds=Repository();ff=FrozenForward(ds);b=next(iter(ds.bundles.values()))
    ff.forward_bone(b['bone_path'],ds.original_features(int(cases.row_index.iloc[0])),[int(cases.row_index.iloc[0])])
    assets={str(Path(x).resolve()):sha(x) for x in ff.cache}
    assets.update({x['path']:x['sha256'] for x in PLAN['models']})
    assert all(p in expected for p in assets),[p for p in assets if p not in expected]
    for name in ['support_coordinate_mapping.tsv','frozen_training_input_ranges.parquet']:
        d=frame(H/'results'/name);d=d[d.model_identity.eq(PRIMARY)];save(name,d)
    js(OUT/'MODEL_LOCK.json',dict(at=now(),model_identity=PRIMARY,new_fits=0,full_frozen_assets=assets,
       clinical_inputs_sha256=sha(OUT/'CLINICAL_INPUT_LOCK.tsv'),source_config_sha256=sha(RUN/'protocol/GRAPH_VALIDATION_CONFIG.json'),
       predictor='full outer frozen backbone, transforms, coefficients and baseline; no training offset stitching'))
    env=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),packages={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','pyarrow','shapely','matplotlib']})
    js(OUT/'ENVIRONMENT.json',env)
    js(OUT/'INPUT_AUDIT.json',dict(passed=True,at=now(),protected_files=len(rows),hashed_bytes=sum(x['bytes'] for x in rows),
      all_reference_sources_exact=True,transitive_dependency_closure_exact=True,patients=30,models=1,internal_test_identity_exact=True,
      model_assets=len(assets),historical_validation_passed=read(H/'results/VALIDATION_COMPLETE.json')['passed'],
      raw_WSI_contract='Frozen derived inputs rehashed; raw WSI patient/slide/path/exact-size checked in K1; no new feature extraction.'))
    resource_gate('K0',35_000_000_000,workers=2)
    js(OUT/'K0_COMPLETE.json',dict(passed=True,at=now()));say('K0_COMPLETE',files=len(rows))

if __name__=='__main__':main()
