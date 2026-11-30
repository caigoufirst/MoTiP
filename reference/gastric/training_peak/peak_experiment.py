"""Registered adapters around immutable tissue peak algorithms, no upstream changes."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,time,hashlib,ctypes,traceback,multiprocessing as mp,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SRC=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_targeted_three_v2_20260923/source')
sys.path.insert(0,str(SRC))
sys.path.append('/data/yixuandai/tissue_density_extension_20261003')
import experiment as original
import area_experiment as area
import coarse_experiment as coarse
import new_features as nf
import density_experiment as density
import metrics
from methods import np,pd,LogBreslow,RidgeCox,CoxObjective,survival,offset_values,minimize
from sksurv.metrics import concordance_index_ipcw
from threadpoolctl import threadpool_info
import psutil
read,sha,dump,undump=original.read,original.sha,original.dump,original.undump
AREA=nf.ROOT
DENSITY=Path('/data/yixuandai/tissue_density_extension_20261003')
PEAK={'T':'M0_REG_ON','CT':'M1_AREA_LOCAL_ON'}
REF={'T':'M0_COARSE_ONLY','CT':'M1_AREA_ON'}
FAMILIES={'T':area.FAMILIES['A'][PEAK['T']],'CT':area.FAMILIES['B'][PEAK['CT']]}
WEIGHTS=[1.,.9,.75,.5]
BAG_N=20
LOCAL_ABS=[1.6,.4,.16,.04]
WEAK_CONFIGS=[area.fusion(4,.003,lam,'area_local',rho=lp/.003) for lam in [10.,1.,.1,.01] for lp in LOCAL_ABS]
WEAK_IDS=[area.cfg_id(c) for c in WEAK_CONFIGS]
BASE_NAMES=['P0','M0_COARSE_ONLY','M0_AREA_ON','M1_AREA_ON','M1_OFFSET',*PEAK.values()]

def clean(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    return v

def write(path,v):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.pending')
    tmp.write_text(json.dumps(clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)

def load_data():
    d=original.Data(assets=True)
    comp=pd.read_parquet(density.STAGE/'inputs/patient_composition.parquet').loc[d.patients.index]
    d.area_mm2=comp.effective_D_area_um2.to_numpy(float)/1e6
    assert len(d.y)==345 and d.y['event'].sum()==134 and (d.area_mm2>0).all()
    assert d.splits==read(DENSITY/'protocol/registration.json')['splits']
    return d

class DiskContext(area.Context):
    """Reuses the original numerical implementation, adding verified disk caches."""
    def bank(self,name,scope='M0'):
        p=self.output/'transforms'/(name+'.pkl')
        if name not in self.banks and p.exists():
            st=undump(p);assert np.array_equal(st['training_rows'],self.tr)
            self.banks[name]=(st,nf.transform(self.data,st,np.arange(len(self.data.y))))
        return super().bank(name,scope)
    def ensure_clinical(self):
        p=self.output/'clinical.pkl'
        if self.base is None and p.exists():
            v=undump(p);self.base=v['base'];assert np.array_equal(self.base['training_rows'],self.tr)
            assert v['seed']==self.seed
            self.offset=v['offset'];self.cross=v['cross']
            self.base_all=offset_values(self.base,coarse.clinical_eta(self.data,self.base,np.arange(len(self.data.y))),self.data.tau)
        return super().ensure_clinical()
    def child_contexts(self):
        self.ensure_clinical()
        for i,q in enumerate(self.cross):
            if i not in self.children:self.children[i]=DiskContext(self.data,q['train'],q['validation'],self.seed+100003+1009*i,
                output=self.output/'cross'/str(i),clinical=False)
        return [self.children[i] for i in range(len(self.cross))]
    def gen(self,c):
        key=area.cfg_id(c);p=self.output/'generators'/(key+'.pkl')
        if key not in self.generators and p.exists():
            g=undump(p);assert np.array_equal(undump(g['full_model_path'])['training_rows'],self.tr)
            self.generators[key]=g
        return super().gen(c)
    def fit(self,c):
        key=area.cfg_id(c);p=self.output/'models'/(key+'.pkl')
        if key not in self.fits and p.exists():
            b=undump(p);assert np.array_equal(b['training_rows'],self.tr)
            s,eta=original.predict_bundle(self.data,b,np.arange(len(self.data.y)))
            self.fits[key]=(s[self.rows],b,eta)
        return super().fit(c)

class BootstrapContext(DiskContext):
    """Original estimator on repeated rows, with all copies of a patient kept together."""
    def ensure_clinical(self):
        if self.base is not None:return
        p=self.output/'clinical.pkl'
        if p.exists():return super().ensure_clinical()
        d=self.data;self.base=coarse.p0_fit(d,self.tr);self.offset=np.full(len(self.tr),np.nan);self.cross=[]
        for q in coarse.cv_splits(d,np.unique(self.tr),self.seed+7001,False):
            t=self.tr[np.isin(self.tr,q['train'])];vp=np.flatnonzero(np.isin(self.tr,q['validation']));v=self.tr[vp]
            assert set(t).isdisjoint(v) and sorted(np.r_[t,v])==sorted(self.tr)
            b=coarse.p0_fit(d,t);self.offset[vp]=offset_values(b,coarse.clinical_eta(d,b,v),d.tau)
            self.cross.append(dict(train=t,validation=v,validation_positions=vp,model=b))
        assert np.isfinite(self.offset).all()
        self.base_all=offset_values(self.base,coarse.clinical_eta(d,self.base,np.arange(len(d.y))),d.tau)
        dump(p,dict(base=self.base,offset=self.offset,cross=self.cross,prepared=None,seed=self.seed,
            risk_crossfit='unique patient stratified 3; all bootstrap copies in same fold'))
    def child_contexts(self):
        self.ensure_clinical()
        for i,q in enumerate(self.cross):
            if i not in self.children:self.children[i]=BootstrapContext(self.data,q['train'],q['validation'],self.seed+100003+1009*i,
                output=self.output/'cross'/str(i),clinical=False)
        return [self.children[i] for i in range(len(self.cross))]
    def gen(self,c):
        key=area.cfg_id(c);p=self.output/'generators'/(key+'.pkl')
        if key not in self.generators:
            if p.exists():self.generators[key]=undump(p)
            else:
                self.ensure_clinical();z=np.full(len(self.tr),np.nan);cross=[]
                for child,q in zip(self.child_contexts(),self.cross):
                    _,b,eta=child.fit(c);z[q['validation_positions']]=offset_values(b,eta[q['validation']],self.data.tau)
                    cross.append(dict(training_rows=child.tr,validation_rows=child.rows,validation_positions=q['validation_positions'],
                        model_path=str(child.output/'models'/(key+'.pkl'))))
                assert np.isfinite(z).all();_,b,eta=self.fit(c)
                g=dict(configuration=c,train=z,all=offset_values(b,eta,self.data.tau),mean=float(z.mean()),scale=float(z.std()),
                    cross=cross,full_model_path=str(self.output/'models'/(key+'.pkl')))
                assert g['scale']>1e-12;self.generators[key]=g;dump(p,g)
        return key,self.generators[key]

class PeakNode:
    def __init__(self,d,tr,rows,seed,out,kind,grouped=False,prepared=None,children=None,old=None):
        self.ctx=DiskContext(d,tr,rows,seed,prepared=prepared,output=out,grouped=grouped,clinical=False)
        self.kind=kind;self.children=children;self.old=old;self.selected=None
        write(out/'node.json',dict(training_rows=tr,validation_rows=rows,seed=seed,kind=kind,grouped=grouped,old=old))
    def get_children(self):
        c=self.ctx
        if self.children is None:self.children=[PeakNode(c.data,q['train'],q['validation'],c.seed+200003+1009*i,c.output/'tuning'/str(i),self.kind)
            for i,q in enumerate(coarse.cv_splits(c.data,c.tr,c.seed+30001,False))]
        return self.children
    def selection_path(self):return self.old/'selected_candidates.json' if self.old else self.ctx.output/'peak_selection.json'
    def select(self):
        if self.selected is None:
            if self.old:self.selected=read(self.selection_path())[PEAK[self.kind]]
            elif self.selection_path().exists():self.selected=read(self.selection_path())['selected']
            else:
                scores=[]
                for i,node in enumerate(self.get_children()):
                    for key in FAMILIES[self.kind]:
                        s,b,_=node.ctx.fit(area.CONFIGS[key]);scores.append(score(node.ctx.data,node.ctx.tr,node.ctx.rows,s,key,i))
                self.selected=coarse.prior.candidate_summary(scores,FAMILIES[self.kind])
                write(self.selection_path(),dict(training_rows=self.ctx.tr,validation_rows=self.ctx.rows,seed=self.ctx.seed,
                    candidate_order=FAMILIES[self.kind],scores=scores,selected=self.selected,
                    children=[str(n.ctx.output/'node.json') for n in self.children]))
        return self.selected['candidate']
    def model_path(self):return (self.old or self.ctx.output)/'models'/(self.select()+'.pkl')
    def fit(self):
        if self.old:
            b=undump(self.model_path());assert np.array_equal(b['training_rows'],self.ctx.tr)
            s,eta=original.predict_bundle(self.ctx.data,b,np.arange(len(self.ctx.data.y)))
            return s[self.ctx.rows],b,eta
        return self.ctx.fit(area.CONFIGS[self.select()])
    def all_survival(self):
        _,b,eta=self.fit();return survival(b['baseline'],eta,self.ctx.data.grid)
    def crossfit(self):
        c=self.ctx;p=c.output/'frozen_peak.pkl'
        if p.exists():return undump(p)
        z=np.full(len(c.tr),np.nan);pos={int(r):i for i,r in enumerate(c.tr)};cross=[]
        for node in self.get_children():
            _,b,eta=node.fit();z[[pos[int(r)] for r in node.ctx.rows]]=offset_values(b,eta[node.ctx.rows],c.data.tau)
            cross.append(dict(training_rows=node.ctx.tr,validation_rows=node.ctx.rows,model_path=str(node.model_path()),
                selection_path=str(node.selection_path())))
        _,b,eta=self.fit();assert np.isfinite(z).all()
        g=dict(training_rows=c.tr,train=z,all=offset_values(b,eta,c.data.tau),cross=cross,full_model_path=str(self.model_path()),
            selection_path=str(self.selection_path()),coefficient=1.,procedure='original peak algorithm; child selects own parameters')
        dump(p,g);return g
    def bag(self):
        c=self.ctx;p=c.output/'ensemble/average.pkl'
        if p.exists():return undump(p)['survival']
        cfg=area.CONFIGS[self.select()];key=area.cfg_id(cfg)
        seed=(int(hashlib.sha256(c.tr.tobytes()).hexdigest()[:8],16)+c.seed+20261004)%(2**32)
        rng=np.random.default_rng(seed);ss=[];records=[]
        for j in range(BAG_N):
            tr=rng.choice(c.tr,size=len(c.tr),replace=True);out=c.output/'ensemble'/f'rep{j:02d}'
            ctx=BootstrapContext(c.data,tr,c.rows,c.seed+400003+j*1009,output=out,clinical=False)
            _,b,eta=ctx.fit(cfg);s=survival(b['baseline'],eta,c.data.grid);ss.append(s)
            records.append(dict(replicate=j,training_rows=tr,unique_patients=len(set(tr)),seed=ctx.seed,model_path=out/'models'/(key+'.pkl')))
            write(c.output/'ensemble/progress.json',dict(completed=j+1,total=BAG_N))
        mean=np.mean(ss,axis=0)
        dump(p,dict(survival=mean,training_rows=c.tr,validation_rows=c.rows,chosen_configuration=cfg,bootstrap_seed=seed,
            replicates=records,n=BAG_N,algorithm='select hyperparameters in current training set, then 20 bootstrap refits'))
        return mean

def roots(d,slot):
    s=d.splits[slot];source=s['evaluation']=='source';name=original.folder(s)
    seed=20260924+(slot-25)*31 if source else 20260923+slot*31
    out=ROOT/'folds'/name
    result={}
    for kind,mode in [('T','A'),('CT','B')]:
        kids=[PeakNode(d,q['train'],q['validation'],seed+i,out/'peaks'/kind/'tuning'/str(i),kind,grouped=source,
            prepared=None if source else coarse.COND/'prepared'/name/('inner'+str(i))) for i,q in enumerate(s['inner'])]
        result[kind]=PeakNode(d,s['train'],s['test'],seed+9,out/'peaks'/kind,kind,grouped=source,
            prepared=None if source else coarse.COND/'prepared'/name/'outer',children=kids,old=AREA/'folds'/mode/name)
    return result

def reference_path(spec,kind,i=None):
    name=original.folder(spec)
    p=DENSITY/'folds'/name/'backbones/T' if kind=='T' else original.ROOT/'folds/B'/name
    if i is not None:p=p/'tuning'/str(i)
    return p/'frozen_backbone.pkl'

def reference_survival(d,spec,kind,i=None):
    g=undump(reference_path(spec,kind,i));b=undump(g['full_model_path'])
    return original.predict_bundle(d,b,np.arange(len(d.y)))[0]

def old_outputs(d,spec):
    te=spec['test'];out={};cols=[f'survival_{j}' for j in range(12)]
    for path in [AREA/'folds'/mode/original.folder(spec)/'predictions.parquet' for mode in ['B','A']]+[original.ROOT/'folds/B'/original.folder(spec)/'predictions.parquet']:
        f=pd.read_parquet(path)
        for name in BASE_NAMES:
            if name not in out and name in set(f.model):out[name]=f[f.model==name].set_index('row_index').loc[te,cols].to_numpy()
    expected=set(BASE_NAMES)-({'M1_OFFSET'} if spec['evaluation']=='source' else set())
    assert set(out)==expected,(spec['evaluation'],set(out),expected)
    return out

def score(d,tr,rows,s,key,i):
    secondary=coarse.prior.base.secondary_rows(d.y[tr],d.y[rows],s,d.grid)
    bs=np.array([np.mean(q[2]) for q in secondary])
    return dict(candidate=key,inner=i,status='success',C=float(concordance_index_ipcw(d.y[tr],d.y[rows],1-s[:,-1],tau=d.tau)[0]),
        Brier730=float(bs[-1]),IBS=float(np.trapezoid(bs,d.grid)/(d.grid[-1]-d.grid[0])))

def calibrated(d,tr,g,kind,path):
    if path.exists():return undump(path)['survival']
    z=g['train'];allz=g['all'];mu=float(z.mean());sd=float(z.std());assert sd>1e-12
    beta=0.;gradient=0.;bound=-.99*sd;solver='intercept_only';fallback=False;initial_message=None
    if kind=='slope':
        obj=CoxObjective(((z-mu)/sd)[:,None],d.y[tr],np.ones(1),1.,z)
        sol=minimize(obj,np.zeros(1),jac=True,method='L-BFGS-B',bounds=[(bound,None)],options={'gtol':1e-8,'ftol':1e-12,'maxiter':2000})
        beta=float(sol.x[0]);gr=float(obj(sol.x)[1][0]);gradient=abs(min(gr,0.) if beta<=bound+1e-8 else gr)
        solver='L-BFGS-B';initial_message=str(sol.message)
        if not sol.success or gradient>=2e-5:
            # One-dimensional strictly convex objective (ridge lambda 1): solve
            # the identical KKT equation, without changing bounds or penalty.
            from scipy.optimize import brentq
            derivative=lambda v:float(obj(np.array([v]))[1][0])
            upper=max(1.,sd)
            while derivative(upper)<0:
                upper*=2;assert upper<1e6
            beta=bound if derivative(bound)>=0 else float(brentq(derivative,bound,upper,xtol=1e-12,rtol=1e-12))
            gr=derivative(beta);gradient=abs(min(gr,0.) if beta<=bound+1e-8 else gr)
            solver='same-objective bounded derivative root';fallback=True
        assert gradient<2e-5
    slope=1+beta/sd;assert slope>=.01-1e-10
    train_eta=z+beta*(z-mu)/sd;eta=allz+beta*(allz-mu)/sd;bl=LogBreslow(train_eta,d.y[tr]);s=survival(bl,eta,d.grid)
    dump(path,dict(training_rows=np.asarray(tr),kind=kind,beta=beta,slope=slope,mean=mu,scale=sd,
        gradient=gradient,baseline=bl,training_eta=train_eta,eta=eta,survival=s,lambda_value=1. if kind=='slope' else None,
        solver=solver,numerical_fallback=fallback,initial_message=initial_message))
    return s

def save_batch(d,spec,batch,outputs,scores,choices,started,extra=None):
    out=ROOT/'folds'/original.folder(spec)/batch;out.mkdir(parents=True,exist_ok=True)
    pred=coarse.prior.predictions_frame(d,spec,outputs);pred['evaluation']=spec['evaluation'];pred['source_id']=d.sites[pred.row_index]
    pred.to_parquet(out/'predictions.parquet',index=False);pd.DataFrame(scores).to_parquet(out/'inner_scores.parquet',index=False)
    write(out/'selected_candidates.json',choices)
    import resource
    receipt=dict(UTC=original.now(),status='complete',batch=batch,models=list(outputs),seconds=time.monotonic()-started,
        CPU=sorted(os.sched_getaffinity(0)),pid=os.getpid(),library_threads=threadpool_info(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        registration_sha256=sha(ROOT/'protocol/registration.json'),extra=extra)
    write(out/'complete.json',receipt);return receipt

def batch_a(d,slot):
    started=time.monotonic();spec=d.splits[slot];out=ROOT/'folds'/original.folder(spec);target=out/'A'
    if (target/'complete.json').exists():return read(target/'complete.json')
    nodes=roots(d,slot);outputs=old_outputs(d,spec);scores=[];choices={};maxerr=0.
    te=np.asarray(spec['test']);tr=np.asarray(spec['train'])
    for kind,node in nodes.items():
        fullpeak=node.all_survival();err=float(np.max(abs(fullpeak[te]-outputs[PEAK[kind]])));assert err<1e-9;maxerr=max(maxerr,err)
        # Legal tuned crossfit for root AND each first-level training set; reused by density batch.
        gs=[n.crossfit() for n in node.get_children()]+[node.crossfit()]
        for i,(n,g) in enumerate(zip(node.get_children()+[node],gs)):
            density.frozen_check(d,g,n.ctx.tr,n.ctx.rows,te)
        bag=node.bag();ref=reference_survival(d,spec,kind);assert np.max(abs(ref[te]-outputs[REF[kind]]))<1e-9
        outputs[kind+'_BAG']=bag[te]
        blends={'BLEND':[],'BAG_BLEND':[]};cal_scores=[]
        for i,child in enumerate(node.get_children()):
            iv=child.ctx.rows;it=child.ctx.tr;ps=child.all_survival();bs=child.bag();rs=reference_survival(d,spec,kind,i)
            for label,ss in [('BLEND',ps),('BAG_BLEND',bs)]:
                for w in WEIGHTS:
                    q=score(d,it,iv,(w*ss+(1-w)*rs)[iv],str(w),i);blends[label].append(q);scores.append(dict(q,procedure=kind+'_'+label))
            if kind=='T':
                for ck in ['off','intercept','slope']:
                    cs=ps if ck=='off' else calibrated(d,it,gs[i],ck,target/'calibration'/('inner'+str(i))/(ck+'.pkl'))
                    q=score(d,it,iv,cs[iv],ck,i);cal_scores.append(q);scores.append(dict(q,procedure='T_CAL_SELECT'))
        for label,ss in [('BLEND',fullpeak),('BAG_BLEND',bag)]:
            ch=coarse.prior.candidate_summary(blends[label],[str(w) for w in WEIGHTS]);w=float(ch['candidate'])
            name=kind+'_'+label;choices[name]=ch;outputs[name]=(w*ss+(1-w)*ref)[te]
        if kind=='T':
            full={'off':fullpeak}
            for ck in ['intercept','slope']:
                full[ck]=calibrated(d,tr,gs[-1],ck,target/'calibration/outer'/(ck+'.pkl'))
                outputs['T_CAL_'+ck.upper()]=full[ck][te]
            means={ck:float(np.mean([q['IBS'] for q in cal_scores if q['candidate']==ck])) for ck in full}
            best=min(means.values());choice=next(k for k in full if means[k]<=best+1e-10)
            choices['T_CAL_SELECT']=dict(candidate=choice,mean_IBS=means[choice],all_mean_IBS=means);outputs['T_CAL_SELECT']=full[choice][te]
        write(out/'progress.json',dict(batch='A',completed_kind=kind,UTC=original.now()))
    return save_batch(d,spec,'A',outputs,scores,choices,started,dict(maximum_peak_replay_error=maxerr))

def batch_b(d,slot):
    started=time.monotonic();spec=d.splits[slot];out=ROOT/'folds'/original.folder(spec);target=out/'B'
    if (target/'complete.json').exists():return read(target/'complete.json')
    nodes=roots(d,slot);outputs=old_outputs(d,spec);scores=[];choices={};te=np.asarray(spec['test']);tr=np.asarray(spec['train'])
    node=nodes['CT'];wscores=[]
    for i,child in enumerate(node.get_children()):
        ss=child.all_survival();q=score(d,child.ctx.tr,child.ctx.rows,ss[child.ctx.rows],'off',i);wscores.append(q)
        for key,c in zip(WEAK_IDS,WEAK_CONFIGS):
            ss,_,_=child.ctx.fit(c);wscores.append(score(d,child.ctx.tr,child.ctx.rows,ss,key,i))
    scores.extend(dict(q,procedure='CT_WEAK_LOCAL') for q in wscores);wf={'off':outputs[PEAK['CT']]}
    for suffix,ids in [('', ['off']+WEAK_IDS),('_ON',WEAK_IDS)]:
        ch=coarse.prior.candidate_summary(wscores,ids);key=ch['candidate'];name='CT_WEAK_LOCAL'+suffix;choices[name]=ch
        if key not in wf:wf[key]=node.ctx.fit(WEAK_CONFIGS[WEAK_IDS.index(key)])[0]
        outputs[name]=wf[key]
    for kind,node in nodes.items():
        for dk in ['GROUP','FAMILY']:
            dscores=[]
            for i,child in enumerate(node.get_children()):
                it=child.ctx.tr;iv=child.ctx.rows;g=child.crossfit();_,x=density.density_bank(d,it,dk,out/'density_transforms'/('inner'+str(i)))
                for key,lam in zip(density.CANDIDATES,[None]+density.LAMBDAS):
                    s=child.all_survival()[iv] if lam is None else density.fit_addition(d,it,iv,g,x,lam,target/'density'/kind/dk/('inner'+str(i))/(key+'.pkl'))
                    dscores.append(score(d,it,iv,s,key,i))
            scores.extend(dict(q,procedure=kind+'_PEAK_'+dk) for q in dscores)
            g=node.crossfit();_,x=density.density_bank(d,tr,dk,out/'density_transforms/outer');fits={'off':outputs[PEAK[kind]]}
            for key,lam in zip(density.CANDIDATES[1:],density.LAMBDAS):
                fits[key]=density.fit_addition(d,tr,te,g,x,lam,target/'density'/kind/dk/'outer'/(key+'.pkl'))
            for suffix,ids in [('',density.CANDIDATES),('_ON',density.CANDIDATES[1:])]:
                ch=coarse.prior.candidate_summary(dscores,ids);name=kind+'_PEAK_'+dk+suffix;choices[name]=ch;outputs[name]=fits[ch['candidate']]
    return save_batch(d,spec,'B',outputs,scores,choices,started)

def comparisons():
    pairs=[]
    for k in ['T','CT']:
        ns=[k+'_BAG',k+'_BLEND',k+'_BAG_BLEND']+[k+'_PEAK_'+x+y for x in ['GROUP','FAMILY'] for y in ['','_ON']]
        if k=='T':ns+=['T_CAL_INTERCEPT','T_CAL_SLOPE','T_CAL_SELECT']
        else:ns+=['CT_WEAK_LOCAL','CT_WEAK_LOCAL_ON']
        for n in ns:
            pairs.extend((n,b) for b in [REF[k],PEAK[k]]+(['P0','M1_OFFSET'] if k=='CT' else []))
    return pairs

def aggregate(d,batch):
    dest=ROOT/'results'/batch;dest.mkdir(parents=True,exist_ok=True)
    pred=pd.concat([pd.read_parquet(ROOT/'folds'/original.folder(s)/batch/'predictions.parquet') for s in d.splits],ignore_index=True)
    pred.to_parquet(dest/'OOF_predictions.parquet',index=False);metrics.comparisons=comparisons
    for ev in ['development','source']:metrics.aggregate(d,pred[pred.evaluation==ev],dest/ev,grouped=ev=='source')
    print((dest/'development/performance.tsv').read_text(),flush=True)

def register():
    assert not (ROOT/'protocol/registration.json').exists();d=load_data();inputs={}
    for root in [AREA,DENSITY,original.ROOT,density.COARSE]:
        p=root/'protocol/registration.json';inputs[str(p)]=sha(p)
    for p in [density.STAGE/'inputs/patient_composition.parquet',density.STAGE/'inputs/patients.parquet',density.AREA/'inputs/asset_manifest.json',AREA/'inputs/asset_manifest.json',AREA/'protocol/candidate_order.json']:
        inputs[str(p)]=sha(p)
    for p in [density.STAGE/'inputs'/n for n in ['motif_dictionary.parquet','splits.json']]+[density.RATIO/'inputs'/n for n in ['counts.npy','totals.npy','group_index.npy']]+[density.AREA/'inputs'/n for n in ['area_counts.npy','root_empty.npy']]:
        inputs[str(p)]=sha(p)
    for name in nf.NAMES:inputs[str(AREA/'inputs'/(name+'.npy'))]=sha(AREA/'inputs'/(name+'.npy'))
    for s in d.splits:
        name=original.folder(s)
        pp=original.ROOT/'folds/B'/name/'predictions.parquet';inputs[str(pp)]=sha(pp)
        for kind,mode in [('T','A'),('CT','B')]:
            here=AREA/'folds'/mode/name
            for f in ['predictions.parquet','selected_candidates.json','inner_scores.parquet']:inputs[str(here/f)]=sha(here/f)
            ch=read(here/'selected_candidates.json')[PEAK[kind]]['candidate'];density.model_dependencies(here/'models'/(ch+'.pkl'),inputs)
            for i in [None,0,1,2]:
                p=reference_path(s,kind,i);inputs[str(p)]=sha(p);g=undump(p);density.model_dependencies(g['full_model_path'],inputs)
    write(ROOT/'protocol/registration.json',dict(UTC=original.now(),authorization='先说明有用motif及比例，然后按四步推进',
        plan_sha256=sha(ROOT/'PLAN.md'),source_files={str(p):sha(p) for p in sorted(ROOT.glob('*.py'))},
        inherited_source_files={str(p):sha(p) for p in sorted(SRC.glob('*.py'))},density_source_sha256=sha(Path(density.__file__)),
        input_files=inputs,splits=d.splits,peak_candidates=FAMILIES,weak_configs=WEAK_CONFIGS,blend_weights=WEIGHTS,
        bag_n=BAG_N,local_absolute_penalties=LOCAL_ABS,calibration=['off','intercept','slope'],
        density_lambdas=density.LAMBDAS,worker_CPUs=list(range(48,56)),coordinator_CPU=56,
        formal_adoption=False,strict_validation=False))
    print(json.dumps(dict(status='registered',input_files=len(inputs))),flush=True)

def verify_registration():
    r=read(ROOT/'protocol/registration.json');assert sha(ROOT/'PLAN.md')==r['plan_sha256']
    current_sources=dict(r['source_files'])
    for ap in sorted((ROOT/'protocol').glob('amendment_*.json')):
        amendment=read(ap)
        assert amendment['registration_sha256']==sha(ROOT/'protocol/registration.json')
        for p,record in amendment['source_changes'].items():
            assert current_sources[p]==record['old_sha256'] and sha(record['archived_old_source'])==record['old_sha256']
            current_sources[p]=record['new_sha256']
    for group in ['source_files','inherited_source_files','input_files']:
        for p,h in (current_sources if group=='source_files' else r[group]).items():assert sha(p)==h,p
    assert sha(Path(density.__file__))==r['density_source_sha256']

def worker(d,batch,queue,result,core):
    os.sched_setaffinity(0,{core});ctypes.CDLL(None).prctl(41,1,0,0,0)
    assert all(v['num_threads']==1 for v in threadpool_info())
    for slot in iter(queue.get,None):
        try:result.put(dict(ok=True,slot=slot,result=(batch_a if batch=='A' else batch_b)(d,slot)))
        except Exception:
            failure=dict(slot=slot,batch=batch,UTC=original.now(),traceback=traceback.format_exc())
            write(ROOT/'logs'/f'failure_{batch}_{slot}_{time.time_ns()}.json',failure);result.put(dict(ok=False,slot=slot,result=failure))

def run():
    os.sched_setaffinity(0,{56});ctypes.CDLL(None).prctl(41,1,0,0,0)
    assert read(ROOT/'results/preflight.json')['status']=='passed'
    verify_registration();d=load_data();ctx=mp.get_context('fork')
    for batch in ['A','B']:
        assert shutil.disk_usage(ROOT).free>50*1024**3 and psutil.virtual_memory().available>24*1024**3
        queue=ctx.Queue();result=ctx.Queue();jobs=[i for i,s in enumerate(d.splits) if not (ROOT/'folds'/original.folder(s)/batch/'complete.json').exists()]
        workers=[]
        for core in range(48,56):
            p=ctx.Process(target=worker,args=(d,batch,queue,result,core));p.start();workers.append(p)
        write(ROOT/'provenance'/('runtime_'+batch+'.json'),dict(UTC=original.now(),pid=os.getpid(),create_time=psutil.Process().create_time(),
            workers=[dict(pid=p.pid,create_time=psutil.Process(p.pid).create_time(),CPU=48+i) for i,p in enumerate(workers)]))
        for i in jobs:queue.put(i)
        for p in workers:queue.put(None)
        failed=[];done=30-len(jobs)
        for _ in jobs:
            v=result.get()
            if v['ok']:done+=1
            else:failed.append(v['result'])
            write(ROOT/'results'/('progress_'+batch+'.json'),dict(UTC=original.now(),completed=done,total=30,failures=failed))
            print(json.dumps(dict(batch=batch,completed=done,slot=v['slot'],ok=v['ok'])),flush=True)
        for p in workers:p.join();assert p.exitcode==0
        if failed:raise RuntimeError(json.dumps(failed))
        aggregate(d,batch)
    verify_registration();write(ROOT/'results/execution_complete.json',dict(UTC=original.now(),status='complete',batches=['A','B'],outer_folds_per_batch=30))

if __name__=='__main__':
    action=sys.argv[1] if len(sys.argv)>1 else 'run'
    if action=='register':register()
    elif action=='run':run()
    else:raise ValueError(action)
