"""Training sentinels, actual multiedge states, full independent reference gate."""
from incremental import *
from frozen_forward import *
from matching import *
from execute_masks import transitions, feature_changes, locus_changes
from synthetic_checks import run_checks
from independent_state_audit import canonical_ap_python, connected_python

ENGINE_FILES=['common.py','repository.py','original_numeric.py','original_geometry_functions.py',
    'measurement.py','frozen_forward.py','incremental.py','matching.py','g1_lock.py','execute_masks.py']
def engine_identity():return {n:sha(RUN/'code'/n) for n in ENGINE_FILES}
def canon(ls):return sorted((tuple(v[:6]),tuple(v[6]),*v[7:10]) for v in ls)

def independent(g,mask,feat,obs,aps,removed,added,edits,tc):
    counts=Counter(g.base_features['type_counts'])
    for s,ls in [(-1,removed),(1,added)]:
        for r in ls:counts[r[5]]+=s
    assert +counts==Counter(feat['type_counts'])
    ap=Counter(g.base_features['AP_all_counts']);opp=g.base_features['opportunities'].copy();python_keys=0
    for row in tc:
        if row['unit']!='AP_window_induced_4_6':continue
        ns=json.loads(row['nodes']);w=int(row['window_ordinal']);pos=[g.pos[w][p] for p in ns]
        for which,key in [('before',row['before_key']),('after',row['after_key'])]:
            rr=(g.matrices[w] if which=='before' else g.matrix(w,edits))[np.ix_(pos,pos)]
            assert connected_python(rr)==(key is not None)
            if key is not None:
                assert canonical_ap_python([int(g.states[p]) for p in ns],rr)==int(key)
                python_keys+=1
        if row['before_key'] is not None:
            k=int(row['before_key']);ap[k]-=1;opp[(k>>60)-4]-=1
        if row['after_key'] is not None:
            k=int(row['after_key']);ap[k]+=1;opp[(k>>60)-4]+=1
    assert +ap==Counter(feat['AP_all_counts']) and np.array_equal(opp,feat['opportunities'])
    for r in removed+added:
        ns=set(x for x in r[:3] if x>=0)
        cells={(g.windows[w]['i']+di,g.windows[w]['j']+dj) for w in r[6] for di,dj in [(0,0),(1,0),(0,1),(1,1)]}
        # Independent spatial predicate against the atom table, never support_cache.
        selected=[i for i,p,ci,cj in g.atoms[['atom_id','region_id','cell_i','cell_j']].itertuples(index=False,name=None) if p in ns and (ci,cj) in cells]
        assert tuple(sorted(map(int,selected)))==tuple(r[10])
        vals=g.atoms[g.atoms.atom_id.isin(selected)][['area_px','x_moment2','y_moment2']].sum().to_numpy()
        assert tuple(map(int,vals))==tuple(r[7:10])
    return dict(all_locus_counts_exact=True,all_AP_counts_and_opportunities_exact=True,
        independent_python_AP_keys=python_keys,independent_support_records=len(removed)+len(added))

def main():
    assert read(OUT/'H1_COMPLETE.json')['passed'];assert not (OUT/'ENGINE_FREEZE.json').exists()
    ds=Repository();ff=fast_forward_install(FrozenForward(ds));run_checks()
    lock=load(RUN/'inputs/training_matching.pkl');cs=lock['candidates'];pairs=lock['pairs'];ordered=list(ds.training_cases.patient_id)
    masks={};selection=[]
    def add(patient,op,edges,label):
        edges=tuple(sorted(set(tuple(map(int,e)) for e in edges)));operator='C_to_P' if op==OPS[0] else 'P_to_none'
        key=(patient,operator,edges);mid='train_'+hashlib.sha256(json.dumps(clean(key)).encode()).hexdigest()[:24]
        masks.setdefault(mid,dict(mask_id=mid,patient_id=patient,operator=operator,operation_id=op,edges=edges))
        selection.append(dict(mask_id=mid,patient_id=patient,operation_id=op,k=len(edges),selection=label))
    for op in [OPS[0],OPS[1]]:
        flag=FLAGS[op]
        patient=next(p for p in ordered if sum(c[flag] for c in cs if c['patient_id']==p)>=2)
        es=sorted((c['a'],c['b']) for c in cs if c['patient_id']==patient and c[flag])
        add(patient,op,es[:1],'first_fixed_order_target_k1');add(patient,op,es[:min(4,len(es))],'first_fixed_order_target_max_k')
        patient=next(p for p in ordered if sum(c['tier']=='R1_context' and c['operation_id']==op and c['patient_id']==p for c in pairs)>=2)
        pp=sorted([p for p in pairs if p['patient_id']==patient and p['operation_id']==op and p['tier']=='R1_context'],key=lambda p:(p['M_a'],p['M_b'],p['L_a'],p['L_b']))
        for arm in ['M','L']:add(patient,op,[(p[arm+'_a'],p[arm+'_b']) for p in pp[:min(4,len(pp))]],'first_fixed_order_R1_'+arm+'_max_k')
    assert len(selection)<=8 and len({m['patient_id'] for m in masks.values()})<=4
    save('training_sentinel_selection.tsv',selection)
    js(OUT/'TRAINING_SENTINEL_LOCK.json',dict(locked_at=now(),selection=selection,
        criterion='first original case order with actual target or R1 multiedge capacity; no response selection',masks=list(masks.values())))
    fullrows=[];zerorows=[];predrows=[];indrows=[]
    for patient in ordered:
        mm=[m for m in masks.values() if m['patient_id']==patient]
        if not mm:continue
        record=next(r for r in ds.training_cases.itertuples() if r.patient_id==patient)
        g=load(Path(CFG['sources']['graph_pilot'])/'cache'/patient/'graph.pkl.gz')
        g.ds=ds;g.kernel=APKernal();g.cache=RUN/'cache'/patient;g.cache.mkdir(exist_ok=True)
        g.record=SimpleNamespace(**record._asdict());g.baseline();agg=DeltaAggregator(g)
        reference={key:ff.model(b,g.base_features,g.pi) for key,b in ds.bundles.items()}
        zero=g.measure({},mode='reference');zeroerr=compare_features(g.base_features,zero[0])
        assert canon(zero[1])==canon(g.base_loci)
        for key,b in ds.bundles.items():
            raw0=reference[key]['raw']
            if 'original_raw' in b:assert np.allclose(raw0,b['original_raw'][g.pi],rtol=1e-12,atol=1e-10)
        zerorows.append(dict(patient_id=patient,mask_id='zero',test='zero_full_scope',raw_max_error=max(zeroerr.values(),default=0),prediction_max_error=0.,passed=True))
        for mask in mm:
            start=time.monotonic();mid=mask['mask_id'];before,after=(1,2) if mask['operator']=='C_to_P' else (2,0)
            edits,manifest=g.overrides(mask['edges'],before,after)
            feat,loci,obs,aps,removed,added=agg.measure(edits,True)
            full=g.measure(edits,mode='reference');oldinc=g.measure(edits,mode='incremental')
            errs=compare_features(feat,full[0]);compare_features(oldinc[0],full[0]);assert canon(loci)==canon(full[1])==canon(oldinc[1])
            for w in sorted({w for w,a,b in edits}):
                rr=g.matrix(w,edits);expected=g.matrices[w].copy()
                for a,b in mask['edges']:
                    if (w,a,b) in edits:
                        i,j=g.pos[w][a],g.pos[w][b];expected[i,j]=expected[j,i]=after if expected[i,j]==before else expected[i,j]
                assert np.array_equal(rr,expected)
            restored=g.restore(edits,manifest);compare_features(g.base_features,restored[0]);assert canon(restored[1])==canon(g.base_loci)
            sham,_=g.overrides(mask['edges'],before,after,sham=True);shamfeat=agg.measure(sham)[0];compare_features(g.base_features,shamfeat)
            op=mask['operation_id'];active=[(key,b) for key,b in ds.bundles.items() if key[2] in (['EXT16','OLD9'] if op==OPS[0] else ['CLOSURE_FULL111','OLD9'])]
            maxpred=maxeta=maxrestore=maxledger=0.
            for key,b in active:
                p0=reference[key];p1=ff.model(b,feat,g.pi);pf=ff.model(b,full[0],g.pi);pr=ff.model(b,restored[0],g.pi);ps=ff.model(b,shamfeat,g.pi)
                maxpred=max(maxpred,float(abs(p1['survival']-pf['survival']).max(initial=0)));maxeta=max(maxeta,abs(p1['eta']-pf['eta']))
                maxrestore=max(maxrestore,float(abs(pr['survival']-p0['survival']).max(initial=0)),float(abs(ps['survival']-p0['survival']).max(initial=0)))
                parts,rows,err=attribution(ds,b,p0,p1,op);maxledger=max(maxledger,err)
                predrows.append(dict(mask_id=mid,patient_id=patient,operation_id=op,k=len(mask['edges']),slot=key[0],background=key[1],representation=key[2],delta_eta=p1['eta']-p0['eta'],delta_risk730_pp=100*(p1['risk730']-p0['risk730']),ledger_error=err,engineering_training_only=True))
            assert max(maxpred,maxeta,maxrestore,maxledger)<=1e-10
            tc=transitions(g,mask,edits,obs,aps);ia=independent(g,mask,feat,obs,aps,removed,added,edits,tc)
            indrows.append(dict(mask_id=mid,patient_id=patient,**ia,passed=True))
            fullrows.append(dict(mask_id=mid,patient_id=patient,operator=mask['operator'],k=len(mask['edges']),
                integer_counts_exact=True,relation_identity_exact=True,locus_identity_exact=True,
                raw_max_error=max(errs.values(),default=0),prediction_max_error=maxpred,eta_max_error=maxeta,ledger_max_error=maxledger,passed=True))
            zerorows.append(dict(patient_id=patient,mask_id=mid,test='same_relation_sham_and_exact_original_restore',raw_max_error=0.,prediction_max_error=maxrestore,passed=True))
            save('full_vs_incremental_validation.tsv',fullrows);save('zero_sham_restore_validation.tsv',zerorows)
            save('training_sentinel_responses.tsv',predrows);save('training_independent_state_validation.tsv',indrows)
            say('H2_ACTUAL_MULTIEDGE_PASS',patient=patient,mask_id=mid,operator=mask['operator'],k=len(mask['edges']),seconds=time.monotonic()-start)
        del g,agg
    assert len(fullrows)==len(masks)
    for operator in ['C_to_P','P_to_none']:assert any(r['operator']==operator and r['k']>=2 for r in fullrows)
    freeze=dict(frozen_at=now(),phase='H2',passed=True,code_hashes=engine_identity(),
        design_lock_sha256=sha(OUT/'STAGE_DESIGN_LOCK.json'),actual_nonzero_training_masks=len(masks),
        training_patients=len({m['patient_id'] for m in masks.values()}),
        tests=['zero','same_relation_sham','exact_restore','real_multiedge','full_scope_reference','original_incremental','independent_counts_support_AP_keys','full_input_ledger'],
        full_validation_sha256=sha(OUT/'full_vs_incremental_validation.tsv'),new_fits=0,
        heldout_nonzero_predictions_so_far=0,AP448_and_coarse224_preserved=True)
    js(OUT/'ENGINE_FREEZE.json',freeze);js(RUN/'locks/ENGINE_FREEZE.json',freeze)
    js(OUT/'H2_COMPLETE.json',dict(passed=True,completed_at=now(),unique_training_masks=len(masks),heldout_nonzero_predictions_so_far=0))
    say('H2_ENGINE_FROZEN',masks=len(masks),max_prediction_error=max(r['prediction_max_error'] for r in fullrows))

if __name__=='__main__':main()
