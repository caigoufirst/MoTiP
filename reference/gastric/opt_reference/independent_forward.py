"""Independent frozen predictor replay. Does not import production forward code."""
from common import np, load, Path

def log_hazard(b, t):
    j = np.searchsorted(b.unique_times_, np.asarray(t), side='right') - 1
    out = np.full(np.shape(j), -np.inf, dtype=float)
    ok = j >= 0
    out[ok] = b.log_cumulative_hazard_[j[ok]]
    return out

def clinical(context, cohort, rows, grid):
    cl = load(Path(context)/'clinical.pkl')['base']; st=cl['state']
    p=cohort.iloc[np.atleast_1d(rows)]
    raw=np.column_stack([p.age.fillna(st['median']),p.male,*[p.stage.eq(s) for s in ['II','III','IV','unknown']],p.age.isna()]).astype(float)
    x=(raw[:,st['ids']]-st['mean'])/st['scale']
    return x@cl['model'].coef_ + log_hazard(cl['baseline'],grid)[-1]

def backbone(path, features, cohort, rows, cg, grid):
    b=load(path); f=b['features']
    if 'generators' in f:
        assert len(f['generators'])==1
        g=load(Path(b['context'])/'generators'/(f['generators'][0]+'.pkl'))
        child=backbone(g['full_model_path'],features,cohort,rows,cg,grid)
        details=child['parts']
        x=((child['logH'][...,-1]-g['mean'])/g['scale'])[...,None]
        eta=(x@b['model'].coef_)+clinical(b['context'],cohort,rows,grid)
    else:
        parts=[];details=[]
        for bank,keep in zip(f['banks'],f['keeps']):
            st=load(Path(b['context'])/'transforms'/(bank+'.pkl'))
            assert np.array_equal(st['training_rows'],b['training_rows'])
            ids=st['ids']
            if bank=='area':
                a=features['area'][...,ids]; d=features['den'][...,cg[ids]]
                raw=np.broadcast_to(st['prior'],a.shape).copy()
                np.divide(a,d,out=raw,where=d>0); np.sqrt(raw,out=raw)
            elif bank=='area_local':
                raw=np.concatenate([features['coverage'][...,ids],features['concentration'][...,ids],features['valid'],features['empty']],axis=-1)
            else:raise ValueError(bank)
            standardized=(raw[...,st['positions']]-st['mean'])/st['scale']
            details.append(dict(bank=bank,standardized=standardized,raw=raw))
            factors=[]
            for block in st['blocks']:
                factors.append(standardized[...,block['positions']]@block['loadings'])
            projected=np.concatenate(factors,axis=-1)[...,keep]
            parts.append(projected)
        x=np.concatenate(parts,axis=-1); eta=x@b['model'].coef_
    return {'eta':eta,'logH':eta[...,None]+log_hazard(b['baseline'],grid),'design':x,'parts':details}

def replay_bundle(ds,b,features):
    grid=np.linspace(730/12,730,12)
    bone=backbone(b['bone_path'],features,ds.co,np.arange(len(ds.co)),ds.cg,grid)
    raw=b['original_raw']; st=b['state']
    x=(raw[:,st['keep']]-st['mean'])/st['scale']
    for j in st.get('zero_design_positions',[]):x[:,j]=0
    increment=x@b['beta']; logh=bone['logH']+increment[:,None]
    with np.errstate(over='ignore',under='ignore'):
        survival=np.exp(-np.exp(logh))
    return {'eta':bone['eta']+increment,'survival':survival,'bone':bone}

def raw_single(ds,b,features,row,numeric_type_map):
    count=np.asarray(features['AP_counts'][:9],float)
    order=(ds.keys16[:9]>>np.uint64(60)).astype(int)-4
    den=np.asarray(features['opportunities'])[order]
    fraction=np.zeros_like(count)
    np.divide(count,den,out=fraction,where=den>0)
    raw=np.concatenate([np.log1p(count/ds.m['areas'][row]),np.sqrt(fraction)])
    if b['state'].get('groups'):
        amount=[];allocation=[]
        for g in b['state']['groups']:
            counts=np.array([features['type_counts'].get(numeric_type_map[k],0) for k in g['keys']],float)
            total=float(counts.sum());a=np.log1p(total/ds.m['areas'][row])
            p=counts/total if total else np.asarray(g['pi'])
            amount.append(a)
            if len(g['x_cols']):allocation.extend(a*((p-g['pi'])@g['H']))
        raw=np.concatenate([raw,np.array(amount),np.array(allocation)])
    return raw

def predict_single(ds,b,features,row,numeric_type_map):
    grid=np.linspace(730/12,730,12)
    bone=backbone(b['bone_path'],features,ds.co,[row],ds.cg,grid)
    raw=raw_single(ds,b,features,row,numeric_type_map);st=b['state']
    z=(raw[st['keep']]-st['mean'])/st['scale']
    for j in st.get('zero_design_positions',[]):z[j]=0
    increment=float(z@b['beta']);eta=float(np.asarray(bone['eta']).ravel()[0]+increment)
    logh=float(np.asarray(bone['logH'])[...,-1].ravel()[0]+increment)
    with np.errstate(over='ignore',under='ignore'):risk=float(-np.expm1(-np.exp(logh)))
    return {'eta':eta,'risk730':risk,'raw':raw,'bone_parts':bone['parts']}
