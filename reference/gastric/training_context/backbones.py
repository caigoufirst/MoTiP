"""Whole-procedure crossfits of the two current peaks, preserving ancestor exclusions."""
from common import *

class ReadContext(e.DiskContext):
    def __init__(self,*args,previous=None,**kwargs):
        self.previous=Path(previous) if previous else None
        super().__init__(*args,**kwargs)
    def bank(self,name,scope='M0'):
        p=self.previous/'transforms'/(name+'.pkl') if self.previous else None
        if name not in self.banks and p and p.exists():
            st=undump(p);assert np.array_equal(st['training_rows'],self.tr)
            self.banks[name]=(st,e.nf.transform(self.data,st,np.arange(len(self.data.y))))
            dump(self.output/'transforms'/(name+'.pkl'),st)
        return super().bank(name,scope)
    def ensure_clinical(self):
        p=self.previous/'clinical.pkl' if self.previous else None
        if self.base is None and p and p.exists():
            v=undump(p);assert v['seed']==self.seed and np.array_equal(v['base']['training_rows'],self.tr)
            self.base=v['base'];self.offset=v['offset'];self.cross=v['cross']
            self.base_all=e.offset_values(self.base,e.coarse.clinical_eta(self.data,self.base,np.arange(len(self.data.y))),self.data.tau)
            dump(self.output/'clinical.pkl',v)
        return super().ensure_clinical()
    def child_contexts(self):
        self.ensure_clinical()
        for i,q in enumerate(self.cross):
            if i not in self.children:
                self.children[i]=ReadContext(self.data,q['train'],q['validation'],self.seed+100003+1009*i,
                    output=self.output/'cross'/str(i),clinical=False,
                    previous=self.previous/'cross'/str(i) if self.previous else None)
        return [self.children[i] for i in range(len(self.cross))]
    def gen(self,c):
        key=e.area.cfg_id(c);p=self.previous/'generators'/(key+'.pkl') if self.previous else None
        if key not in self.generators and p and p.exists():
            g=undump(p);assert np.array_equal(undump(g['full_model_path'])['training_rows'],self.tr)
            self.generators[key]=g;dump(self.output/'generators'/(key+'.pkl'),g)
        return super().gen(c)
    def fit(self,c):
        key=e.area.cfg_id(c);p=self.previous/'models'/(key+'.pkl') if self.previous else None
        if key not in self.fits and p and p.exists():
            b=undump(p);assert np.array_equal(b['training_rows'],self.tr)
            s,eta=e.original.predict_bundle(self.data,b,np.arange(len(self.data.y)))
            self.fits[key]=(s[self.rows],b,eta)
        return super().fit(c)


class Node:
    def __init__(self,d,tr,rows,seed,out,kind,previous=None,children=None,prepared=None,grouped=False,historical=None):
        self.d=d;self.tr=np.asarray(tr);self.rows=np.asarray(rows);self.seed=seed;self.out=out;self.kind=kind
        self.previous=previous;self.children=children;self.historical=historical;self.grouped=grouped
        self.ctx=ReadContext(d,tr,rows,seed,output=out/'raw',previous=previous,prepared=prepared,grouped=grouped,clinical=False)
        write(out/'node.json',dict(training_rows=tr,validation_rows=rows,seed=seed,kind=kind,previous=previous,grouped=grouped))
    def kids(self):
        if self.children is None:
            self.children=[Node(self.d,q['train'],q['validation'],self.seed+200003+1009*i,self.out/'tuning'/str(i),self.kind,
                previous=self.previous/'tuning'/str(i) if self.previous else None)
                for i,q in enumerate(e.coarse.cv_splits(self.d,self.tr,self.seed+30001,False))]
        return self.children
    def raw_choice(self):
        p=self.out/'raw_selection.json'
        if p.exists():return read(p)['selected']['candidate']
        old=self.previous/'peak_selection.json' if self.previous else None
        source=None;scores=[]
        if self.historical:
            source=e.AREA/'folds/A'/self.historical/'selected_candidates.json';choice=read(source)['M0_REG_ON']
        elif old and old.exists():source=old;choice=read(old)['selected']
        else:
            for i,ch in enumerate(self.kids()):
                for key in e.FAMILIES['T']:
                    s,_,_=ch.ctx.fit(e.area.CONFIGS[key]);scores.append(e.score(self.d,ch.tr,ch.rows,s,key,i))
            choice=e.coarse.prior.candidate_summary(scores,e.FAMILIES['T'])
        write(p,dict(selected=choice,candidate_order=e.FAMILIES['T'],scores=scores,source=source,training_rows=self.tr))
        return choice['candidate']
    def raw_fit(self):
        key=self.raw_choice()
        if self.historical:
            p=e.AREA/'folds/A'/self.historical/'models'/(key+'.pkl');b=undump(p)
            s,eta=e.original.predict_bundle(self.d,b,np.arange(len(self.d.y)))
        else:
            _,b,eta=self.ctx.fit(e.area.CONFIGS[key]);s=e.survival(b['baseline'],eta,self.d.grid)
            p=Path(b['context'])/'models'/(key+'.pkl')
        assert np.array_equal(b['training_rows'],self.tr)
        return dict(survival=s,z=e.offset_values(b,eta,self.d.tau),model_path=str(p),training_rows=self.tr)
    def raw_frozen(self):
        p=self.out/'raw_frozen.pkl';old=self.previous/'frozen_peak.pkl' if self.previous else None
        if p.exists():g=undump(p)
        elif old and old.exists():g=undump(old);dump(p,g)
        else:
            f=self.raw_fit();pos={int(r):i for i,r in enumerate(self.tr)};z=np.full(len(self.tr),np.nan);cross=[]
            for ch in self.kids():
                q=ch.raw_fit();z[[pos[int(r)] for r in ch.rows]]=q['z'][ch.rows]
                cross.append(dict(training_rows=ch.tr,validation_rows=ch.rows,model_path=q['model_path'],selection_path=str(ch.out/'raw_selection.json')))
            assert np.isfinite(z).all()
            g=dict(train=z,all=f['z'],training_rows=self.tr,cross=cross,full_model_path=f['model_path']);dump(p,g)
        assert np.array_equal(g['training_rows'],self.tr)
        return g
    def t_candidate(self,key):
        if key=='off':return self.raw_fit()
        lam=float(key.split('_')[1]);p=self.out/'group_models'/(key+'.pkl');g=self.raw_frozen()
        st,x=e.density.density_bank(self.d,self.tr,'GROUP',self.out/'density_transform')
        if not p.exists():e.density.fit_addition(self.d,self.tr,self.rows,g,x,lam,p)
        b=undump(p);eta=b['model'].predict(x)+g['all']
        return dict(survival=e.survival(b['baseline'],eta,self.d.grid),z=e.offset_values(b,eta,self.d.tau),
            model_path=str(p),density_state=str(self.out/'density_transform/GROUP.pkl'),offset_path=str(self.out/'raw_frozen.pkl'),training_rows=self.tr)
    def select(self):
        p=self.out/'selection.json'
        if p.exists():return read(p)['selected']['candidate']
        ids=e.density.CANDIDATES if self.kind=='T' else e.WEAK_IDS
        scores=[];source=None
        if self.historical:
            source=OLD/'folds'/self.historical/'B/selected_candidates.json';choice=read(source)[PEAK[self.kind]]
        else:
            for i,ch in enumerate(self.kids()):
                for key in ids:
                    if self.kind=='T':s=ch.t_candidate(key)['survival'][ch.rows]
                    else:s=ch.ctx.fit(e.WEAK_CONFIGS[e.WEAK_IDS.index(key)])[0]
                    scores.append(e.score(self.d,ch.tr,ch.rows,s,key,i))
            choice=e.coarse.prior.candidate_summary(scores,ids)
        write(p,dict(selected=choice,candidate_order=ids,scores=scores,source=source,training_rows=self.tr,
            children=[str(ch.out/'node.json') for ch in self.kids()] if not self.historical else []))
        return choice['candidate']
    def fit(self):
        p=self.out/'current_fit.pkl'
        if p.exists():f=undump(p);assert np.array_equal(f['training_rows'],self.tr);return f
        key=self.select()
        if self.kind=='T':f=self.t_candidate(key)
        else:
            _,b,eta=self.ctx.fit(e.WEAK_CONFIGS[e.WEAK_IDS.index(key)])
            f=dict(survival=e.survival(b['baseline'],eta,self.d.grid),z=e.offset_values(b,eta,self.d.tau),
                model_path=str(Path(b['context'])/'models'/(key+'.pkl')),training_rows=self.tr)
        f.update(candidate=key,kind=self.kind);dump(p,f);return f
    def frozen(self):
        p=self.out/'current_frozen.pkl'
        if p.exists():g=undump(p);assert np.array_equal(g['training_rows'],self.tr);return g
        pos={int(r):i for i,r in enumerate(self.tr)};z=np.full(len(self.tr),np.nan);cross=[]
        for ch in self.kids():
            f=ch.fit();z[[pos[int(r)] for r in ch.rows]]=f['z'][ch.rows]
            cross.append(dict(training_rows=ch.tr,validation_rows=ch.rows,fit_path=str(ch.out/'current_fit.pkl'),selection_path=str(ch.out/'selection.json')))
        assert np.isfinite(z).all();f=self.fit()
        g=dict(training_rows=self.tr,validation_rows=self.rows,train=z,all=f['z'],full_fit_path=str(self.out/'current_fit.pkl'),cross=cross,
            coefficient=1.,algorithm=PEAK[self.kind]);dump(p,g);return g


def root(d,slot,kind):
    spec=d.splits[slot];source=spec['evaluation']=='source';name=e.original.folder(spec)
    seed=20260924+(slot-25)*31 if source else 20260923+slot*31
    out=ROOT/'folds'/name/'backbones'/kind;previous=OLD/'folds'/name/'peaks'/kind
    kids=[Node(d,q['train'],q['validation'],seed+i,out/'tuning'/str(i),kind,previous=previous/'tuning'/str(i),
        grouped=source,prepared=None if source else e.coarse.COND/'prepared'/name/('inner'+str(i))) for i,q in enumerate(spec['inner'])]
    return Node(d,spec['train'],spec['test'],seed+9,out,kind,previous=previous,children=kids,historical=name,
        prepared=None if source else e.coarse.COND/'prepared'/name/'outer',grouped=source)


def verify_frozen(g,heldout):
    tr=set(g['training_rows']);assert tr.isdisjoint(heldout);seen=[]
    for q in g['cross']:
        t=set(q['training_rows']);v=set(q['validation_rows']);assert t.isdisjoint(v) and t|v==tr and (t|v).isdisjoint(heldout)
        seen.extend(q['validation_rows'])
        f=undump(q['fit_path']);assert np.array_equal(f['training_rows'],q['training_rows'])
        pos={int(r):i for i,r in enumerate(g['training_rows'])}
        assert np.array_equal(f['z'][q['validation_rows']],g['train'][[pos[int(r)] for r in q['validation_rows']]])
    assert sorted(seen)==sorted(tr)
    assert np.array_equal(g['all'],undump(g['full_fit_path'])['z'])
