"""Only necessary inner offsets, using preregistered existing backbone configurations."""
from common import *
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
_DATA=None;_E=None
def engine():
    global _E,_DATA
    if _E is None:
        sys.path.insert(0,'/data/yixuandai/tissue_peak_optimization_20261004')
        import peak_experiment as e
        _E=e;_DATA=e.load_data()
        assert len(_DATA.y)==345 and int(_DATA.y['event'].sum())==134
        p=pd.read_csv(track(BASE/'inputs/cohort.tsv'),sep='\t').sort_values('row_index')
        assert np.array_equal(_DATA.patients.index,p.patient_id) and np.array_equal(_DATA.sites,p.source_id)
        assert np.array_equal(_DATA.y['time'],p.time) and np.array_equal(_DATA.y['event'],p.event.astype(bool))
    return _E,_DATA
def split(d,tr,seed,grouped):
    tr=np.asarray(tr,int);src=np.asarray(d['patients'].source_id)
    cv=StratifiedGroupKFold(3,shuffle=True,random_state=seed) if grouped else StratifiedKFold(3,shuffle=True,random_state=seed)
    iterator=cv.split(tr,d['y']['event'][tr],src[tr]) if grouped else cv.split(tr,d['y']['event'][tr])
    out=[]
    for a,b in iterator:
        ta,va=tr[a],tr[b];assert set(ta).isdisjoint(va)
        if grouped:assert set(src[ta]).isdisjoint(src[va])
        out.append(dict(train=ta.tolist(),validation=va.tolist()))
    assert sorted(i for x in out for i in x['validation'])==sorted(tr)
    return out
def config(bg):
    e,_=engine()
    return e.area.motif_config(4,.003,'area') if bg=='T' else dict(e.WEAK_CONFIGS[0])
def inner_fixed(d,tr,rows,seed,bg,grouped,outer_test,inner_validation):
    e,ed=engine();tr=np.asarray(tr);rows=np.asarray(rows);forbidden=set(outer_test)|set(inner_validation)
    assert set(tr).isdisjoint(forbidden)
    c=config(bg);identifier=hashlib.sha256(json.dumps(h.clean([tr.tolist(),seed,c,grouped]),sort_keys=True).encode()).hexdigest()[:24]
    out=RUN/'models/inner_backbones'/identifier;path=out/'receipt.pkl'
    if path.exists():
        result=load(path);assert np.array_equal(result['training_rows'],tr) and np.array_equal(result['validation_rows'],rows);return result
    class Context(e.DiskContext):
        # Original clinical crossfit method remains patient-stratified within its
        # allowed training scope. Every AP inner-validation patient/source is excluded.
        def child_contexts(self):
            self.ensure_clinical()
            for i,q in enumerate(self.cross):
                if i not in self.children:
                    self.children[i]=Context(self.data,q['train'],q['validation'],self.seed+100003+1009*i,output=self.output/'cross'/str(i),clinical=False)
            return [self.children[i] for i in range(len(self.cross))]
    ctx=Context(ed,tr,rows,seed,output=out/'full',grouped=grouped,clinical=False)
    sv,b,eta=ctx.fit(c);model_path=Path(b['context'])/'models'/f'{e.area.cfg_id(c)}.pkl'
    assert np.array_equal(b['training_rows'],tr)
    fullz=e.offset_values(b,eta,730.)
    cross=split(d,tr,seed+30001,grouped);pos={int(v):j for j,v in enumerate(tr)};off=np.full(len(tr),np.nan);prov=[]
    for j,q in enumerate(cross):
        ta=np.array(q['train']);va=np.array(q['validation']);assert (set(ta)|set(va)).isdisjoint(forbidden)
        child=Context(ed,ta,va,seed+200003+1009*j,output=out/'crossfit'/str(j),grouped=grouped,clinical=False)
        s,cb,ce=child.fit(c);z=e.offset_values(cb,ce,730.);off[[pos[int(v)] for v in va]]=z[va]
        prov.append(dict(role='AP_inner_training_crossfit',training_rows=ta.tolist(),validation_rows=va.tolist(),model_path=str(Path(cb['context'])/'models'/f'{e.area.cfg_id(c)}.pkl'),excludes_outer_test=True,excludes_AP_inner_validation=True,source_disjoint=bool(set(ed.sites[ta]).isdisjoint(ed.sites[va])),configuration=c,selection='fixed_before_any_new_inner_score'))
    assert np.isfinite(off).all()
    prov.append(dict(role='AP_inner_validation_backbone',training_rows=tr.tolist(),validation_rows=rows.tolist(),model_path=str(model_path),excludes_outer_test=True,excludes_AP_inner_validation=True,source_disjoint=bool(set(ed.sites[tr]).isdisjoint(ed.sites[rows])),configuration=c,selection='fixed_before_any_new_inner_score'))
    result=dict(training_rows=tr,validation_rows=rows,train_offset=off,validation_offset=fullz[rows],base_survival=sv,model_path=str(model_path),configuration=c,provenance=prov,crossfit_splits=cross,seed=seed,bg=bg)
    dump(path,result);return result
def audit_model(p,allowed,forbidden,seen=None):
    """Recursively check every transform, clinical fit and generator dependency."""
    seen=set() if seen is None else seen;p=str(p)
    if p in seen:return []
    seen.add(p);b=load(p);tr=set(map(int,b['training_rows']));assert tr<=set(allowed) and tr.isdisjoint(forbidden),p
    rows=[dict(path=p,training_rows=json.dumps(sorted(tr)),training_n=len(tr),training_within_allowed=True,forbidden_patients_seen=0)]
    here=Path(b['context']);f=b['features']
    for bank in f.get('banks',[]):
        st=load(here/'transforms'/f'{bank}.pkl');assert set(map(int,st['training_rows']))==tr
        rows.append(dict(path=str(here/'transforms'/f'{bank}.pkl'),training_rows=json.dumps(sorted(tr)),training_n=len(tr),training_within_allowed=True,forbidden_patients_seen=0))
    if b['configuration']['scope']=='P0':
        cl=load(here/'clinical.pkl');assert set(map(int,cl['base']['training_rows']))==tr
        for cross in cl['cross']:
            a=set(map(int,cross['train']));v=set(map(int,cross['validation']));assert a|v==tr and a.isdisjoint(v) and a.isdisjoint(forbidden)
            if 'model' in cross:assert set(map(int,cross['model']['training_rows']))==a
    for key in f.get('generators',[]):
        g=load(here/'generators'/f'{key}.pkl');rows+=audit_model(g['full_model_path'],tr,forbidden,seen)
        for cross in g['cross']:
            a=set(map(int,cross['training_rows']));v=set(map(int,cross['validation_rows']));assert a|v==tr and a.isdisjoint(v)
            rows+=audit_model(cross['model_path'],a,set(forbidden)|v,seen)
    return rows
def audit_outer(d,slot,bg,b):
    s=d['scopes'][slot];tr=set(s['train']);te=set(s['test']);proc=b['bone_procedure'];rows=audit_model(b['bone_path'],tr,te)
    if bg=='CT':
        for q in proc['cross']:
            a=set(map(int,q['training_rows']));v=set(map(int,q['validation_rows']));assert a.isdisjoint(v) and a|v==tr
            f=load(q['fit_path']);sel=h.read(q['selection_path']);assert set(sel['training_rows'])==a
            for childpath in sel['children']:
                node=h.read(childpath);assert (set(node['training_rows'])|set(node['validation_rows']))==a
            rows+=audit_model(f['model_path'],a,te|v)
    else:
        cache=load(b['AP_path'])
        for ref in cache['backbone_crossfit_scopes']:
            q=load(BASE/f'models/backbones/{ref}/fitted_procedure.pkl');a=set(map(int,q['training_rows']));v=set(map(int,q['validation_rows']));assert a|v==tr and a.isdisjoint(v)
            for sub in q['tuning_splits']:assert (set(sub['train'])|set(sub['validation']))==a
            rows+=audit_model(q['model_path'],a,te|v)
    return rows
