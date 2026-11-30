"""Saved-feature validation: separate backbone and raw AP implementation."""
from common4 import *
from frozen_api import tri_numeric,GRID
_source=EXT/'code/independent_forward.py'
_tree=ast.parse(_source.read_text());_names={'log_hazard','clinical','backbone'}
exec(compile(ast.Module(body=[n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name in _names],type_ignores=[]),str(_source),'exec'),globals())
def independent_predict(ds,features,identity,validation_id):
    bg,rep,_=identity.split('/');b=ds.bundles[(25,bg,rep)]
    event('attempt','validation',identity=validation_id,model_identity=identity,independent_implementation=True)
    bone=backbone(b['bone_path'],features,ds.co,[0],ds.cg,GRID)
    n=np.asarray(features['AP_counts'][:16 if rep=='EXT16' else 9],float);order=(ds.keys16[:len(n)]>>np.uint64(60)).astype(int)-4
    frac=np.zeros_like(n);np.divide(n,np.asarray(features['opportunities'])[order],out=frac,where=np.asarray(features['opportunities'])[order]>0)
    raw=np.r_[np.log1p(n/ds.m['areas'][0]),np.sqrt(frac)]
    if b['state'].get('groups'):
        amounts=[];alloc=[]
        for g in b['state']['groups']:
            c=np.array([features['type_counts'].get(tri_numeric(k),0) for k in g['keys']],float);total=c.sum();a=np.log1p(total/ds.m['areas'][0]);p=c/total if total>0 else np.asarray(g['pi']);amounts.append(a)
            if len(g['x_cols']):alloc.extend(a*((p-g['pi'])@g['H']))
        raw=np.r_[raw,amounts,alloc]
    st=b['state'];z=(raw[st['keep']]-st['mean'])/st['scale'];z[st.get('zero_design_positions',[])]=0
    inc=float(z@b['beta']);eta=float(np.asarray(bone['eta']).ravel()[0]+inc);logh=bone['logH']+inc
    with np.errstate(over='ignore',under='ignore'):surv=np.exp(-np.exp(logh))
    result=dict(eta=eta,risk730=float(1-surv[...,-1].ravel()[0]),survival=surv,raw=raw)
    event('success','validation',identity=validation_id,model_identity=identity,independent_implementation=True)
    return result
