"""AST migration of exact frozen saved-feature functions; no graph imports."""
from common4 import *
ASSET=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_next_six_v1_20260923/inputs')
CFG=read(EXT/'protocol/GRAPH_VALIDATION_CONFIG.json')
CODE_RECEIPTS={}
def migrate(filename,names,class_methods=None):
    p=EXT/'code'/filename;tree=ast.parse(p.read_text());nodes=[]
    for n in tree.body:
        if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names:
            if class_methods and isinstance(n,ast.ClassDef):n.body=[f for f in n.body if isinstance(f,ast.FunctionDef) and f.name in class_methods]
            nodes.append(n)
    assert {n.name for n in nodes}==set(names)
    module=ast.Module(body=nodes,type_ignores=[]);ast.fix_missing_locations(module)
    CODE_RECEIPTS[filename]=dict(source_sha256=sha(p),symbols=list(names),selected_AST_sha256=hashlib.sha256(ast.dump(module,include_attributes=False).encode()).hexdigest())
    exec(compile(module,str(p),'exec'),globals())
migrate('original_numeric.py',['canonical_lookup'])
migrate('repository.py',['tri_numeric','Repository'],['raw_ap','transform','rawcoef'])
migrate('portable.py',['ExplicitSchema'])
GRID=np.linspace(730/12,730,12)
migrate('frozen_forward.py',['logbaseline','survival_logH','FrozenForward','attribution'])
migrate('forward_cache.py',['fast_forward_install'])
migrate('tissue_engine.py',['feature_hash'])
def schema(clinical,total_pixels):
    assert set(clinical)=={'age','male','stage'}
    assert clinical['stage'] in ['I','II','III','IV','unknown']
    assert clinical['male'] in [0,1]
    ds=ExplicitSchema(clinical,int(total_pixels));assert len(ds.co)==1 and len(ds.bundles)==4
    return ds
def predict(ds,features,identity,category,logical_identity):
    bg,rep,slot=identity.split('/');assert slot=='slot25'
    if category in ['original_CT','nonzero_CT','retry']:
        gate=read(RUN/'locks/MAPPING_LOCK.json')['branches']['CT']
        assert bg=='CT' and gate['eligible'] is True
        assert ds.external_patient_id in gate['patients_admitted']
        assert (RUN/'ANALYSIS_LOCK.json').exists()
    key=(25,bg,rep);assert key in ds.bundles
    event('attempt',category,identity=logical_identity,model_identity=identity,input_hash=feature_hash(features),clinical_hash=hashlib.sha256(ds.co.to_json().encode()).hexdigest())
    if not hasattr(ds,'_frozen_ff'):ds._frozen_ff=fast_forward_install(FrozenForward(ds))
    p=ds._frozen_ff.model(ds.bundles[key],features,0)
    assert 0<=p['risk730']<=1 and np.isfinite(p['eta'])
    assert abs(float(np.asarray(p['survival']).ravel()[-1])-(1-p['risk730']))<=1e-15
    event('success',category,identity=logical_identity,model_identity=identity)
    return p
