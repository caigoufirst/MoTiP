from common import *
from itertools import combinations,permutations
def canonical(states,rel):
    n=len(states);pairs=list(combinations(range(n),2));eb=n*(n-1);best=None
    for order in permutations(range(n)):
        co=ed=0
        for j in order:co=(co<<5)|states[j]
        for a,b in pairs:ed=(ed<<2)|rel[tuple(sorted((order[a],order[b])))]
        key=(n<<60)|(co<<eb)|ed;best=key if best is None else min(best,key)
    return best
def decode(key):
    n=key>>60;eb=n*(n-1);color=(key&((1<<60)-1))>>eb;edge=key&((1<<eb)-1)
    states=[(color>>(5*(n-i-1)))&31 for i in range(n)];rel={}
    for uv in reversed(list(combinations(range(n),2))):rel[uv]=edge&3;edge>>=2
    return states,rel
def shape(v):
    diff=np.diff(np.asarray(v));pos=np.any(diff>1e-10);neg=np.any(diff< -1e-10)
    return 'nonmonotone_sampled' if pos and neg else 'increasing_sampled' if pos else 'decreasing_sampled' if neg else 'flat_sampled'
def main():
    js(RUN/'inputs/execution_scope.json',dict(version='1.6',started_at=now(),phases=['C0','C1','C2','C3','C4','C5'],authorized_new_final_AP_fits=120,allowed=CFG['allowed_experiments'],deferred=CFG['deferred_experiments'],old_results_read_only=True))
    d=data();ops=pd.read_csv(RUN/'protocol/C02_C03_OPERATIONS.tsv',sep='\t');catalog=[]
    for j,key in enumerate(d['keys16']):
        st,rel=decode(int(key));assert canonical(st,rel)==int(key);pres=d['counts'][:,j]>0
        catalog.append(dict(type=TYPES[j],exact_key=str(key),order=int(key>>np.uint64(60)),states=json.dumps(st),edges=json.dumps({str(k):v for k,v in rel.items()}),patients=int(pres.sum()),sources=d['patients'].loc[pres,'source_id'].nunique(),canonical_exact=True,full_bank_filter_applied=False))
    base={(0,1):1,(1,2):1,(2,3):1,(0,2):2,(1,3):2,(0,3):0};roles='abcd';codes={'none':0,'C':1,'P':2}
    for row in ops.itertuples():
        rel=base.copy();rel[(0,3)]=0 if row.source=='C02' else 2;assert canonical([1,15,1,15],rel)==int(row.source_exact_key)
        uv=tuple(sorted(roles.index(k) for k in row.edge));assert rel[uv]==codes[row.before];rel[uv]=codes[row.after];assert canonical([1,15,1,15],rel)==int(row.target_exact_key)
        j=TYPES.index(row.target);assert catalog[j]['patients']==row.target_support_patients and catalog[j]['sources']==row.target_support_sources
    assert int(((d['counts'][:,1]>0)&(d['counts'][:,2]>0)).sum())==76
    save('type_catalog.tsv',catalog)
    tab=d['patients'][['row_index','patient_id','source_id']].copy();tab['D']=d['m']['areas'];tab['O4']=d['m']['opportunities'][:,0];tab['O5']=d['m']['opportunities'][:,1]
    for j,name in enumerate(TYPES):tab[name]=d['counts'][:,j].astype(int)
    save('counts_by_patient.parquet',tab);np.save(RUN/'inputs/raw16.npy',d['raw16'])
    # Fresh numerical replay of OLD9, directed only at the new cache directory.
    replaydir=RUN/'cache/old_replay';replaydir.mkdir();A.OUT=replaydir
    A.replay(d);A.OUT=OUT
    replay=pd.read_csv(replaydir/'prediction_replay.tsv',sep='\t');save('C0_prediction_replay.tsv',replay)
    old=pd.read_csv(track(PRIOR/'results/patient_responses_AP.tsv'),sep='\t');rows=[]
    for (model,ev,target,pi),g in old[old.target.isin(['C02','C03','C02_to_C03','C03_to_C02'])&old.target_present].groupby(['model','evaluation','target','row_index']):
        g=g.sort_values('actual_removed_count').drop_duplicates('actual_removed_count');k=g.actual_removed_count.to_numpy();eta=g.delta_eta.to_numpy();before=json.loads(g.count_before_json.iloc[0]);
        rows.append(dict(model=model,evaluation=ev,representation='OLD9',operation=target,row_index=pi,patient_id=g.patient_id.iloc[0],source_id=g.source_id.iloc[0],sampled_integer_k=json.dumps(k.tolist()),sampled_delta_eta=json.dumps(eta.tolist()),shape=shape(eta),positive_steps=int((np.diff(eta)>1e-10).sum()),negative_steps=int((np.diff(eta)<-1e-10).sum()),original_counts=json.dumps(before),evidence_origin='read_only_V1.5_response_reanalysis_not_new_intervention'))
    diag=save('C0_old_dose_shape_diagnostics.tsv',rows);sums=diag.groupby(['model','evaluation','operation','shape']).size().rename('patients').reset_index();save('C0_old_shape_counts.tsv',sums)
    expected={'C02':91,'C03':97,'C02_to_C03':10,'C03_to_C02':51};actual={}
    for op,n in expected.items():
        z=diag[(diag.model=='CT_PEAK_PLUS_AP_ON')&(diag.evaluation=='source')&(diag.operation==op)]
        target='increasing_sampled' if op in ['C02','C03'] else 'nonmonotone_sampled';actual[op]=int((z['shape']==target).sum());assert actual[op]==n,(op,actual[op],n)
    js(OUT/'C0_COMPLETE.json',dict(status='passed',completed_at=now(),old_fits_replayed=60,max_probability_error=float(replay[['curve_error','full_replay_error']].max().max()),count_identity_exact=True,operation_identities=13,new_types=7,C02_C03_overlap=76,old_curve_summary=actual))
    js(RUN/'inputs/inputs_manifest.json',dict(started_at=now(),files=h.INPUTS,protocol={str(p):dict(sha256=sha(p),bytes=p.stat().st_size) for p in (RUN/'protocol').glob('*')},code_sources={str(p):sha(p) for p in [Path(A.__file__),Path(ia.__file__),Path(h.__file__)]}))
    say('C0_COMPLETE',replay_error=float(replay[['curve_error','full_replay_error']].max().max()),shape_counts=actual)
if __name__=='__main__':main()
