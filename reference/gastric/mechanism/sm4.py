"""Close the untriggered measurement gate; test addition/enumeration/restoration synthetically."""
from common import *
from original_numeric import iter_numeric_window
from source_independent_measure import independent_locus_enumeration,canonical_AP
def synthetic():
    states={0:2,1:2,2:2,3:2,4:19};rel={(0,1):2,(2,3):2,(0,4):1,(1,4):1,(2,4):1};base=np.zeros((5,5),np.uint8)
    for (a,b),v in rel.items():base[a,b]=base[b,a]=v
    edited=base.copy()
    for a,b in [(0,1),(2,3)]:edited[a,b]=edited[b,a]=0
    for a,b in [(0,2),(1,3)]:edited[a,b]=edited[b,a]=2
    restored=edited.copy()
    for a,b in [(0,1),(2,3),(0,2),(1,3)]:restored[a,b]=restored[b,a]=base[a,b]
    assert np.array_equal(restored,base)
    import ctypes,shutil
    kernel=Path(read(RUN/'protocol/UPSTREAM_GRAPH_CONFIG.json')['sources']['AP_kernel']);dest=RUN/'code/graph_kernel.so';shutil.copyfile(track(kernel),dest)
    lib=ctypes.CDLL(str(dest));ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS');up=np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS');hp=np.ctypeslib.ndpointer(dtype=np.uint16,flags='C_CONTIGUOUS');lib.enumerate_graph.argtypes=[ctypes.c_int,ip,bp,bp,up,up,hp,hp];lib.enumerate_graph.restype=ctypes.c_int
    results=[];signatures=[]
    for label,m in [('baseline',base),('rewired',edited),('restored',restored)]:
        rr={(a,b):'0CP'[int(m[a,b])] for a,b in itertools.combinations(range(5),2) if m[a,b]};arr=np.concatenate(list(iter_numeric_window(states,rr,0)))
        loc=pd.DataFrame(arr[:,:6],columns=['a','b','c','view','relation_code','type_numeric']);loc['windows']=[[0] for _ in range(len(loc))]
        pairs=pd.DataFrame([dict(window_ordinal=0,a=a,b=b,relation_code=int(m[a,b])) for a,b in itertools.combinations(range(5),2)]);win=pd.DataFrame([dict(window_ordinal=0,i=0,j=0,is_coarse=True)])
        independent_locus_enumeration(loc,{0:list(range(5))},pairs,win,states)
        keys=np.zeros(6,np.uint64);masks=np.zeros(6,np.uint64);areas=np.zeros(6,np.uint16);meta=np.zeros(6,np.uint16)
        n=lib.enumerate_graph(5,np.array(list(states.values()),np.int32),m,np.zeros(5,np.uint8),keys,masks,areas,meta);expected=[]
        for order in [4,5]:
            for ns in itertools.combinations(range(5),order):
                mat=m[np.ix_(ns,ns)];seen={0};changed=True
                while changed:
                    old=set(seen)
                    for i in list(seen):seen.update(np.flatnonzero(mat[i]))
                    changed=seen!=old
                if len(seen)==order:expected.append((canonical_AP([states[i] for i in ns],mat),sum(1<<i for i in ns)))
        assert sorted(zip(map(int,keys[:n]),map(int,masks[:n])))==sorted(expected)
        signatures.append(sorted(map(tuple,arr.tolist())));results.append(dict(state=label,coarse_observations=len(arr),AP_instances=n,independent_coarse=True,independent_AP=True,synthetic_only=True))
    assert signatures[0]==signatures[2] and signatures[0]!=signatures[1]
    save(RUN/'audit/SYNTHETIC_ADDITION_ENUMERATION_RESTORE.tsv',results)
def main():
    lock=read(RUN/'locks/REWIRE_QUERY_LOCK.json');assert not lock['selected'],'This saved run has no selected states; do not invent measurement states.'
    synthetic()
    first=frame(RUN/'protocol/PATIENTS_OPT4.tsv').iloc[0].patient_id;lineage=frame(RUN/'datasets/M1'/first/'FEATURE_LINEAGE.parquet');dy=lineage[lineage.order.eq('dyad')].copy();assert dy.mapping_complete.all();dy['gate_fields']='area,den,coverage,concentration,valid,empty; pre-PCA transformed and standardized coordinates';save(RUN/'locks/G2_DYAD_INPUT_MAPPING.parquet',dy)
    search=frame(OUT/'M3_SEARCH_SUMMARY.tsv');assert len(search)==20 and search.selected_states.sum()==0
    search['materialized_states']=0;search['G2_tested_states']=0;search['G2_pass_states']=0;search['scientific_forward_calls']=0;search['delta_eta']=np.nan;search['delta_risk730_pp']=np.nan;search['response_status']='not_run_by_gate';search['scientific_status']='not_feasible_within_registered_search'
    save(RUN/'tables/T4_REWIRE_FEASIBILITY.tsv',search)
    save(RUN/'ledgers/M3_MEASUREMENT_ATTEMPTS.tsv',pd.DataFrame(columns=['patient_id','candidate_id','category','attempt','status']))
    save(RUN/'ledgers/M3_FORWARD_ATTEMPTS.tsv',pd.DataFrame(columns=['patient_id','candidate_id','model_identity','category','attempt','status']))
    save(RUN/'results/M3_RANGE_REPORT.tsv',pd.DataFrame([dict(patient_id=p,model_identity=m,baseline_reference='M1 saved 00 range audit',edited_range_status='NA_no_new_state',both_in_range=np.nan) for p in search.patient_id for m in CFG['M1']['models']]))
    js(OUT/'SM4_COMPLETE.json',dict(status='not_run_by_gate',reason='zero discrete-eligible candidates',new_relation_states=0,full_measurements=0,scientific_forwards=0,baseline_forwards=0,independent_forwards=0,restore_forwards=0,G2_mapping_coordinates=len(dy),G2_measured=False,actual_state_restore='not_applicable_no_materialized_state',synthetic_addition_enumeration_restore='passed'))
    say('SM4_CLOSED',status='not_run_by_gate',new_states=0,new_forwards=0)
if __name__=='__main__':main()
