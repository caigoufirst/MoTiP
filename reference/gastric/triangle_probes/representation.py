"""V1.11 exact total + mass-weighted orthonormal allocation representation."""
from common import *
import itertools

def canonical(states,edges):
    candidates=[];lookup={frozenset(e):v for e,v in zip(PAIRS,edges)}
    for ix in itertools.permutations(range(3)):
        ss=tuple(states[j] for j in ix);ee=tuple(lookup[frozenset((ix[a],ix[b]))] for a,b in PAIRS);candidates.append((ss,ee))
    ss,ee=min(candidates);return 'S'+'.S'.join(f'{s:02d}' for s in ss)+'|'+''.join({0:'0',1:'C',2:'P'}[v] for v in ee)
def helmert(k):
    h=np.zeros((k,k-1))
    for j in range(k-1):h[:j+1,j]=1/np.sqrt((j+1)*(j+2));h[j+1,j]=-(j+1)/np.sqrt((j+1)*(j+2))
    assert np.allclose(h.T@h,np.eye(k-1),atol=1e-14) and np.allclose(h.T@np.ones(k),0,atol=1e-14)
    return h

def dataset():
    path=RUN/'inputs/dataset.pkl'
    if path.exists():return load(path)
    co=frame(CFG['sources']['cohort']).sort_values('row_index').reset_index(drop=True);m=load(CFG['sources']['effective_area_measurements']);scopes=read(CFG['sources']['scopes'])['outer']
    assert np.array_equal(co.patient_id,m['patients']) and np.array_equal(co.source_id,m['sites'])
    n=np.asarray(m['fixed_instances'],float);D=np.asarray(m['areas'],float);orders=(m['fixed_keys']>>np.uint64(60)).astype(int)-4;den=m['opportunities'][:,orders]
    raw9=np.c_[np.log1p(n/D[:,None]),np.sqrt(np.divide(n,den,out=np.zeros_like(n),where=den>0))]
    assert np.array_equal(raw9,np.load(track(BASE/'motif_clinical_ap_cv_20261010/results/AP_raw_features.npy')))
    cat=frame(RUN/'protocol/TRIANGLE_CLOSEOUT_TYPES.tsv');pairs=frame(RUN/'protocol/TRIANGLE_CLOSEOUT_OPERATIONS.tsv');dictionary=frame(CFG['sources']['exact_dictionary']);full=np.load(track(CFG['sources']['exact_counts']),mmap_mode='r')
    wanted=np.sort(cat.type_index.unique());counts=np.array(full[:,wanted]);assert np.isfinite(counts).all() and (counts>=0).all() and np.array_equal(counts,counts.astype(np.int64))
    y=np.empty(len(co),dtype=[('event',bool),('time',float)]);y['event']=co.event.astype(bool);y['time']=co.time
    ds=dict(co=co,m=m,D=D,raw9=raw9,scopes=scopes,cat=cat,pairs=pairs,dictionary=dictionary,counts=counts,count_indices=wanted,index={int(k):j for j,k in enumerate(wanted)},y=y,original_columns=[f'{v}_A' for v in m['fixed_ids']]+[f'{v}_P_num' for v in m['fixed_ids']])
    dump(path,ds);return ds

def group_counts(ds,slot):
    result=[]
    for c in next(x['original_five_compositions'] for x in CFG['selection']['folds'] if x['slot']==slot):
        cat=ds['cat'][(ds['cat'].slot==slot)&(ds['cat'].composition==c['composition'])].sort_values('canonical_key');idx=cat.type_index.to_numpy(int)
        result.append(dict(composition=c['composition'],route=c['route'],keys=cat.canonical_key.tolist(),indices=idx,counts=ds['counts'][:,[ds['index'][int(i)] for i in idx]],H=helmert(len(idx)),closed_mask=np.array(['0' not in k.split('|')[1] for k in cat.canonical_key]),target=c['composition'] in CFG['selection']['target_compositions_by_slot'][str(slot)]))
    return result

def encode_group(counts,D,gs):
    counts=np.asarray(counts,float);total=counts.sum(1);A=np.log1p(total/np.asarray(D));p=np.divide(counts,total[:,None],out=np.tile(gs['pi'],(len(counts),1)),where=total[:,None]>0);X=A[:,None]*((p-gs['pi'])@gs['H'])
    return A,p,X
def raw_matrix(ds,groups):
    As=[];Xs=[]
    for g in groups:
        A,p,X=encode_group(g['counts'],ds['D'],g);As.append(A)
        if len(g['x_cols']):Xs.append(X)
    return np.c_[ds['raw9'],np.column_stack(As),*Xs]

def fit_state(ds,slot,tr,rep):
    assert rep in REPS
    groups=group_counts(ds,slot);xcol=23;columns=list(ds['original_columns'])+[g['composition']+'_A_R' for g in groups]
    for j,g in enumerate(groups):
        totals=g['counts'][tr].sum(0);nk=len(g['indices'])-1 if rep=='CLOSURE_FULL111' or not g['target'] else 0
        g.update(pi=totals/totals.sum(),a_col=18+j,x_cols=np.arange(xcol,xcol+nk));xcol+=nk
        columns.extend(g['composition']+f'_X{q+1}' for q in range(nk))
    raw=raw_matrix(ds,groups);old=legacy_state(ds['raw9'],tr);keep=list(old['keep']);means=list(old['mean']);scales=list(old['scale']);zero=[];scale_info=[]
    for g in groups:
        j=g['a_col'];a=raw[tr,j];sd=float(a.std());keep.append(j);means.append(float(a.mean()));scales.append(sd if sd>1e-12 else 1.)
        if sd<=1e-12:zero.append(len(keep)-1)
        scale_info.append(dict(composition=g['composition'],block='amount',columns=[j],mean=[float(a.mean())],common_scale=sd if sd>1e-12 else 1.,zero_scale=sd<=1e-12))
    for g in groups:
        cols=g['x_cols'];xx=raw[np.ix_(tr,cols)];mu=xx.mean(0);var=xx.var(0);sd=float(np.sqrt(var.mean())) if len(cols) else 0.
        for j,m,v in zip(cols,mu,var):
            keep.append(int(j));means.append(float(m));scales.append(sd if sd>1e-12 else 1.)
            if v<=1e-24:zero.append(len(keep)-1)
        scale_info.append(dict(composition=g['composition'],block='allocation',columns=cols,mean=mu,common_scale=sd if sd>1e-12 else 1.,zero_scale=sd<=1e-12,zero_individual_variance_columns=cols[var<=1e-24]))
    st=dict(training_rows=np.asarray(tr),keep=np.array(keep),mean=np.array(means),scale=np.array(scales),penalty=np.ones(len(keep)),zero_design_positions=np.array(zero,int),projection=old['projection'],groups=groups,raw_columns=columns,raw_dimension=len(columns),representation=rep,scale_info=scale_info,original18_keep=old['keep'])
    expected=next(f for f in CFG['selection']['folds'] if f['slot']==slot)['raw_dimensions'][rep]
    assert raw.shape[1]==expected==len(columns)
    return raw,st
def transform110(raw,st):
    x=(raw[:,st['keep']]-st['mean'])/st['scale']
    if len(st.get('zero_design_positions',[])):x[:,st['zero_design_positions']]=0
    return x
def effective(st,beta):
    b=np.zeros(len(st['raw_columns']));b[st['keep']]=beta/st['scale']
    for z in st.get('zero_design_positions',[]):b[st['keep'][z]]=0.
    groups=[]
    for g in st['groups']:
        ba=b[g['a_col']];gamma=b[g['x_cols']] if len(g['x_cols']) else np.zeros(len(g['keys'])-1);u=g['H']@gamma;bm=ba+u-u@g['pi'];groups.append(dict(composition=g['composition'],beta_A=ba,gamma=gamma,u=u,b_m=bm,pi=g['pi'],H=g['H'],a_col=g['a_col'],x_cols=g['x_cols'],keys=g['keys'],indices=g['indices']))
    return b,groups

def ledger_group(n0,n1,D,g,eff):
    A,p,X=encode_group(n0,D,g);Ap,pp,Xp=encode_group(n1,D,g);zero=n1.sum(1)==0;pp[zero]=p[zero]
    b0=eff['beta_A']+(p-eff['pi'])@eff['u'];b1=eff['beta_A']+(pp-eff['pi'])@eff['u'];amount=(Ap-A)*(b0+b1)/2;allocation=(Ap+A)*((pp-p)@eff['u'])/2
    return dict(A_before=A,A_after=Ap,p_before=p,p_after=pp,observed_fraction_after_defined=~zero,X_before=X,X_after=Xp,amount=amount,allocation=allocation,total=amount+allocation)
