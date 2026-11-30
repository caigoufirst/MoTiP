"""Final outer frozen forward pass; no crossfit training-offset stitching."""
from repository import *
GRID=np.linspace(730/12,730,12)
def logbaseline(b,grid=GRID):
    j=np.searchsorted(b.unique_times_,grid,side='right')-1
    out=np.full(len(grid),-np.inf);ok=j>=0;out[ok]=b.log_cumulative_hazard_[j[ok]];return out
def survival_logH(logh):
    with np.errstate(over='ignore',under='ignore'):sv=np.exp(-np.exp(logh))
    assert np.isfinite(sv).all();return sv
class FrozenForward:
    def __init__(self,ds):self.ds=ds;self.cache={};self.receipts=[]
    def bundle(self,path):
        path=str(path)
        if path not in self.cache:self.cache[path]=load(path)
        return self.cache[path]
    def clinical(self,context,rows):
        cl=self.bundle(Path(context)/'clinical.pkl')['base'];st=cl['state'];p=self.ds.co.iloc[rows]
        raw=np.column_stack([p.age.fillna(st['median']),p.male,*[p.stage.eq(s) for s in ['II','III','IV','unknown']],p.age.isna()]).astype(float)
        x=(raw[:,st['ids']]-st['mean'])/st['scale'];eta=x@cl['model'].coef_
        return eta+logbaseline(cl['baseline'])[-1]
    def bank(self,st,bank,features):
        ids=st['ids'];pos=st['positions']
        if bank=='area':
            ar=features['area'];den=features['den'];raw=np.broadcast_to(st['prior'],(*ar.shape[:-1],len(ids))).copy()
            np.divide(ar[...,ids],den[...,self.ds.cg[ids]],out=raw,where=den[...,self.ds.cg[ids]]>0);raw=np.sqrt(raw)
        elif bank=='area_local':
            raw=np.concatenate([features['coverage'][...,ids],features['concentration'][...,ids],features['valid'],features['empty']],axis=-1)
        else:raise RuntimeError('Unimplemented required frozen backbone bank: '+bank)
        z=(raw[...,pos]-st['mean'])/st['scale']
        L=np.zeros((len(pos),len(st['factor_groups'])));start=0
        for bb in st['blocks']:
            k=bb['loadings'].shape[1];L[np.ix_(bb['positions'],np.arange(start,start+k))]=bb['loadings'];start+=k
        assert start==L.shape[1]
        return raw,z,L
    def forward_bone(self,path,features,rows,ledger=False):
        b=self.bundle(path);f=b['features'];rows=np.atleast_1d(rows);out={};parts=[];xparts=[];position=0
        if 'generators' in f:
            assert len(f['generators'])==1
            g=self.bundle(Path(b['context'])/'generators'/f'{f["generators"][0]}.pkl')
            child=self.forward_bone(g['full_model_path'],features,rows,ledger)
            zz=(child['logH'][...,-1]-g['mean'])/g['scale'];mult=float(b['model'].coef_[0]/g['scale'])
            eta=zz*b['model'].coef_[0]+self.clinical(b['context'],rows)
            out['parts']=[dict(p,delta_multiplier=p.get('delta_multiplier',1.)*mult) for p in child['parts']]
            out['clinical_fixed']=self.clinical(b['context'],rows)
        else:
            for bank,keep in zip(f['banks'],f['keeps']):
                st=self.bundle(Path(b['context'])/'transforms'/f'{bank}.pkl');assert np.array_equal(st['training_rows'],b['training_rows'])
                raw,z,L=self.bank(st,bank,features);L=L[:,keep];xp=z@L;xparts.append(xp)
                beta=b['model'].coef_[position:position+L.shape[1]];position+=L.shape[1];coef=L@beta
                parts.append(dict(bank=bank,raw=raw,standardized=z,raw_positions=st['positions'],ids=st['ids'],standardized_coefficients=coef,mean=st['mean'],scale=st['scale'],delta_multiplier=1.))
            x=np.concatenate(xparts,axis=-1);eta=x@b['model'].coef_;out['parts']=parts;out['design']=x
            if len(rows)==345:
                err=float(abs(x[b['training_rows']]-b['training_features']).max(initial=0));assert err<1e-10,(path,err)
                self.receipts.append(dict(path=str(path),training_design_max_error=err,full_outer_training_identity=True))
        out['eta']=eta;out['logH']=np.asarray(eta)[...,None]+logbaseline(b['baseline']);out['survival']=survival_logH(out['logH']);return out
    def original_features_all(self):
        ar=np.asarray(self.ds.origarea)
        return dict(area=ar,den=np.asarray(ar@self.ds.groupmat),**{k:np.asarray(v) for k,v in self.ds.origlocal.items()})
    def model(self,b,feat,pi):
        raw=self.ds.raw_ap(feat,pi,b);x=self.ds.transform(raw,b);inc=float(x@b['beta'])
        bone=self.forward_bone(b['bone_path'],feat,[pi],True)
        logh=bone['logH']+inc
        return dict(raw=raw,standardized=x,AP_increment=inc,bone=bone,logH=logh,survival=survival_logH(logh),eta=float(np.asarray(bone['eta']).ravel()[0]+inc),risk730=float(1-survival_logH(logh)[...,-1].ravel()[0]))
    def replay(self):
        orig=self.original_features_all();rows=np.arange(345);receipts=[]
        for r in self.ds.models.itertuples():
            b=self.ds.bundles[(r.slot,r.background,r.representation)];bone=self.forward_bone(b['bone_path'],orig,rows)
            if 'original_raw' in b:
                raw=b['original_raw'];inc=self.ds.transform(raw,b)@b['beta']
            else:
                # EXT16 already stores its exact heldout raw/count inputs through
                # the original complete combination bank, read without fitting.
                c23=read(RUN/'protocol/C02_C03_CONFIG.json')
                bank=load(c23['data']['complete_combination_bank']);ix=np.searchsorted(bank['keys'],self.ds.keys16);assert np.array_equal(bank['keys'][ix],self.ds.keys16)
                n=bank['instances'][:,ix].toarray();orders=(self.ds.keys16>>np.uint64(60)).astype(int)-4
                raw=np.c_[np.log1p(n/self.ds.m['areas'][:,None]),np.sqrt(div(n,self.ds.m['opportunities'][:,orders]))];inc=self.ds.transform(raw,b)@b['beta']
            test=b['test_rows'];sv=survival_logH(bone['logH'][test]+inc[test,None]);err=float(abs(sv-b['heldout_survival']).max(initial=0));assert err<=1e-10,(r.slot,r.background,r.representation,'outer heldout replay',err)
            receipts.append(dict(slot=r.slot,background=r.background,representation=r.representation,model_sha256=r.sha256,heldout_rows=len(test),zero_edit_only=True,max_survival_error=err,reference='final_outer_full_frozen_forward',status='passed'))
        save('model_reference_replay.tsv',receipts);save('backbone_training_design_replay.tsv',self.receipts)
        return receipts

def attribution(ds,b,before,after,operation):
    raw0,raw1=before['raw'],after['raw'];coef=ds.rawcoef(b,len(raw0));terms=(raw1-raw0)*coef
    st=b['state'];rep=b['representation'];target=np.zeros(len(terms),bool)
    if rep=='EXT16' and operation=='G_C02_BC_CP':
        for j,name in enumerate(b['types']):
            if name in ['C02','EDGE_08']:target[j]=True;target[j+len(b['types'])]=True
    elif rep=='CLOSURE_FULL111' and operation!='G_C02_BC_CP':
        for g in st['groups']:
            if g['composition']=='S02_S02_S19':target[g['a_col']]=True;target[g['x_cols']]=True
    if rep in ['EXT16','CLOSURE_FULL111']:assert target.any(),(rep,operation,'target block not mapped')
    parts=dict(target_block=float(terms[target].sum()),other_AP_or_composition=float(terms[~target].sum()),coarse_global=0.,coarse_local_and_flags=0.,clinical_fixed=0.)
    rows=[]
    for j in np.flatnonzero(raw1!=raw0):
        name=st.get('raw_columns',[str(x) for x in range(len(raw0))])[j] if 'raw_columns' in st else b['types'][j%len(b['types'])]+('_A' if j<len(b['types']) else '_P_num')
        rows.append(dict(block='target_block' if target[j] else 'other_AP_or_composition',coordinate=name,raw_index=int(j),raw_before=float(raw0[j]),raw_after=float(raw1[j]),raw_coefficient=float(coef[j]),delta_eta=float(terms[j])))
    for p0,p1 in zip(before['bone']['parts'],after['bone']['parts']):
        z0,z1=p0['standardized'],p1['standardized'];mult=p0['delta_multiplier'];term=(z1-z0)*p0['standardized_coefficients']*mult
        block='coarse_global' if p0['bank']=='area' else 'coarse_local_and_flags';parts[block]+=float(term.sum())
        pos=p0['raw_positions'];ids=p0['ids'];raw0b,raw1b=p0['raw'],p1['raw']
        for q in np.flatnonzero(np.asarray(z1!=z0).ravel()):
            j=int(pos[q]);bank=p0['bank'];nf=len(ids)
            name='family_'+str(ids[j]) if bank=='area' else ('coverage_family_'+str(ids[j]) if j<nf else 'concentration_family_'+str(ids[j-nf]) if j<2*nf else 'valid_root_'+str(j-2*nf) if j<2*nf+ds.ng else 'empty_root_'+str(j-2*nf-ds.ng))
            rows.append(dict(block=block,coordinate=bank+':'+name,raw_index=j,raw_before=float(raw0b[j]),raw_after=float(raw1b[j]),standardized_before=float(z0[q]),standardized_after=float(z1[q]),raw_coefficient=float(p0['standardized_coefficients'][q]*mult/p0['scale'][q]),delta_eta=float(term[q])))
    delta=after['eta']-before['eta'];err=abs(delta-sum(parts.values()));assert err<=1e-10,(operation,rep,err)
    return parts,rows,err
