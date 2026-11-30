"""Independent G5 audit of actual saved transitions, supports and denominators."""
from measurement import *
def canonical_ap_python(states,rr):
    n=len(states);sorder=sorted(states);best=None
    for order in itertools.permutations(range(n)):
        if [states[j] for j in order]!=sorder:continue
        bits=0
        for i,j in itertools.combinations(range(n),2):bits=(bits<<2)|int(rr[order[i],order[j]])
        best=bits if best is None else min(best,bits)
    color=0
    for s in sorder:color=(color<<5)|int(s)
    return (n<<60)|(color<<(n*(n-1)))|best
def connected_python(rr):
    seen={0};old=set()
    while seen!=old:
        old=set(seen)
        for i in old:seen.update(j for j in range(len(rr)) if rr[i,j])
    return len(seen)==len(rr)
def main():
    assert read(OUT/'G3_COMPLETE.json')['passed']
    ds=Repository();lock=load(RUN/'inputs/locked_masks.pkl');tr=frame(OUT/'G3_motif_transition_ledger.parquet');lc=frame(OUT/'G3_locus_reorganization_ledger.parquet');receipts=[]
    for r in ds.cases.itertuples():
        g=load_graph(ds,r)
        for mask in [m for m in lock['masks'] if m['patient_id']==r.patient_id]:
            mid=mask['mask_id'];feat=load(RUN/'cache/states'/mid/'features.pkl');q=tr[tr.mask_id==mid];ll=lc[lc.mask_id==mid]
            # Support union via independent atom-table membership predicates;
            # no lookup cache or incremental locus support is reused.
            for row in ll.itertuples():
                ns={row.a,row.b}|({row.c} if row.c>=0 else set())
                cells={(g.windows[int(w)]['i']+di,g.windows[int(w)]['j']+dj) for w in row.window_ordinals for di,dj in [(0,0),(1,0),(0,1),(1,1)]}
                take=np.array([int(p) in ns and (int(i),int(j)) in cells for p,i,j in g.atoms[['region_id','cell_i','cell_j']].to_numpy()])
                a=g.atoms[take]
                assert np.array_equal(np.sort(a.atom_id.to_numpy()),np.sort(row.atom_ids))
                assert int(a.area_px.sum())==row.footprint_area_px and int(a.x_moment2.sum())==row.x_moment2 and int(a.y_moment2.sum())==row.y_moment2
            counts=Counter(g.base_features['type_counts'])
            for row in ll.itertuples():counts[int(row.type_numeric)]+=1 if row.change=='formed_edited_locus' else -1
            assert +counts==Counter(feat['type_counts'])
            # AP opportunities and all exact types reconstructed from the saved
            # actual instance ledger, separately from unique spatial loci.
            ap=Counter(g.base_features['AP_all_counts']);op=g.base_features['opportunities'].copy();python_keys=0
            before,after=(1,2) if mask['operator']=='C_to_P' else (2,0);over,_=g.overrides(mask['edges'],before,after)
            for row in q[q.unit=='AP_window_induced_4_6'].itertuples():
                ns=json.loads(row.nodes);w=int(row.window_ordinal);pos=[g.pos[w][p] for p in ns]
                for which,key in [('before',row.before_key),('after',row.after_key)]:
                    rr=(g.matrices[w] if which=='before' else g.matrix(w,over))[np.ix_(pos,pos)]
                    is_connected=connected_python(rr);missing=key is None or pd.isna(key)
                    assert is_connected != missing,(mid,which,ns,'connected AP identity')
                    if is_connected:
                        expected=canonical_ap_python([int(g.states[p]) for p in ns],rr);assert expected==int(key),(mid,which,expected,key)
                        python_keys+=1
                if row.before_key is not None and not pd.isna(row.before_key):
                    key=int(row.before_key);ap[key]-=1;op[(key>>60)-4]-=1
                if row.after_key is not None and not pd.isna(row.after_key):
                    key=int(row.after_key);ap[key]+=1;op[(key>>60)-4]+=1
            assert +ap==Counter(feat['AP_all_counts'])
            assert np.array_equal(op,feat['opportunities'])
            assert np.array_equal([ap[int(k)] for k in ds.keys16],feat['AP_counts'])
            # Root counts/areas change according to every actual formed/removed
            # locus, including out-of-dictionary families in their root totals.
            area=g.base_features['area'].copy();den=g.base_features['den'].copy()
            for row in ll.itertuples():
                sign=1 if row.change=='formed_edited_locus' else -1;ns=[row.a,row.b]+([row.c] if row.c>=0 else []);ee=[row.relation_code%3,(row.relation_code//3)%3,(row.relation_code//9)%3]
                degree=[int(ee[0]>0)+int(ee[1]>0),int(ee[0]>0)+int(ee[2]>0),int(ee[1]>0)+int(ee[2]>0)];nedges=sum(v>0 for v in ee);block=row.view*3+(0 if len(ns)==2 else 2 if nedges==3 else 1)
                for j,p in enumerate(ns):
                    if len(ns)==3 and nedges==2 and degree[j]!=2:continue
                    root=int(g.states[p]);others=sorted(int(g.states[x]) for jj,x in enumerate(ns) if jj!=j);family=ds.lut.get((block,root,*others));group=ds.rootmap[(block,root)];delta=sign*row.footprint_area_px*.25
                    den[group]+=delta
                    if family is not None:area[family]+=delta
            assert np.array_equal(area,feat['area']) and np.array_equal(den,feat['den'])
            receipts.append(dict(mask_id=mid,patient_id=g.patient,independent_support_records=len(ll),python_AP_keys_verified=python_keys,all_AP_counts_and_opportunities_exact=True,all_locus_type_counts_exact=True,coarse_family_areas_and_root_denominators_exact=True,passed=True))
        say('INDEPENDENT_STATE_AUDIT_PATIENT_PASS',patient=r.patient_id,masks=sum(x['patient_id']==r.patient_id for x in receipts))
        del g
    assert len(receipts)==len(lock['masks'])
    save('independent_state_validation.tsv',receipts);js(OUT/'INDEPENDENT_STATE_AUDIT_COMPLETE.json',dict(passed=True,completed_at=now(),masks=len(receipts),python_AP_keys=sum(x['python_AP_keys_verified'] for x in receipts),support_records=sum(x['independent_support_records'] for x in receipts)))
if __name__=='__main__':main()
