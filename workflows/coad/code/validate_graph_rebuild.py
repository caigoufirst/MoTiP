#!/usr/bin/env python3
"""Whole synthetic graph state replay, context square and complete feature ledger."""
from local_method.runtime import *
single_threads()
from collections import Counter
import itertools
import numpy as np
from local_method.motif_core import iter_numeric_window,decode_type


def counts(states,matrix):
    relations={(a,b):'0CP'[matrix[a,b]] for a,b in itertools.combinations(range(len(states)),2) if matrix[a,b]}
    rows=list(iter_numeric_window(dict(enumerate(states)),relations))
    return Counter(int(r[5]) for block in rows for r in block)


def independent_counts(states,matrix):
    out=Counter()
    for view in range(3):
        rel=matrix.copy()
        if view<2:rel[rel!=view+1]=0
        for k in [2,3]:
            for members in itertools.combinations(range(len(states)),k):
                edges=[int(rel[a,b]) for a,b in itertools.combinations(members,2)]
                if sum(e>0 for e in edges)<k-1:continue
                forms=[]
                for order in itertools.permutations(members):
                    colors=tuple(states[i] for i in order);ee=tuple(int(rel[a,b]) for a,b in itertools.combinations(order,2))
                    forms.append((colors,ee))
                ss,ee=min(forms)
                if k==2:key=view*1000000+(ss[0]*20+ss[1])*27+ee[0]
                else:key=view*1000000+300000+(ss[0]*400+ss[1]*20+ss[2])*27+ee[0]*9+ee[1]*3+ee[2]
                out[key]+=1
    return out


def main():
    checks=[]
    def check(name,passed,**detail):
        checks.append(dict(name=name,passed=bool(passed),**clean(detail)))
        if not passed:raise AssertionError(name)
    try:
        states=[3,3,7];pairs=[(0,1),(0,2),(1,2)];catalogue=set();records=[]
        for code in itertools.product(range(3),repeat=3):
            rr=np.zeros((3,3),np.int8)
            for (a,b),v in zip(pairs,code):rr[a,b]=rr[b,a]=v
            actual=counts(states,rr);expected=independent_counts(states,rr)
            if actual!=expected:raise AssertionError(('independent canonical counts',code))
            catalogue.update(actual);records.append((code,rr,actual))
        check('every_relation_state_full_C_P_U_canonical_counts',True,graphs=len(records))
        keys=sorted(catalogue);lookup={k:i for i,k in enumerate(keys)}
        def features(rr):
            c=counts(states,rr);return np.array([c.get(k,0) for k in keys],float)
        # Coordinates include the full legal closure before any toy coefficient is set.
        beta=np.random.RandomState(20261030).normal(0,.02,len(keys))
        matrices={}
        for name,code in [('PCC',[2,1,1]),('PCP',[2,1,2]),('0CC',[0,1,1]),('0CP',[0,1,2])]:
            rr=np.zeros((3,3),np.int8)
            for (a,b),v in zip(pairs,code):rr[a,b]=rr[b,a]=v
            matrices[name]=rr
        vectors={name:features(rr) for name,rr in matrices.items()};eta={name:float(x@beta) for name,x in vectors.items()}
        lhs=(eta['0CC']-eta['PCC'])-(eta['0CP']-eta['PCP'])
        rhs=(eta['0CC']-eta['0CP'])-(eta['PCC']-eta['PCP'])
        check('same_instance_context_square_eta_identity',abs(lhs-rhs)<1e-14,interaction=lhs)
        ledger=[]
        for before,after in [('PCC','PCP'),('PCC','0CC'),('PCP','0CP'),('0CC','0CP')]:
            contribution=(vectors[after]-vectors[before])*beta
            delta=eta[after]-eta[before]
            if abs(contribution.sum()-delta)>1e-14:raise AssertionError('Full ledger mismatch')
            ledger.extend(dict(before=before,after=after,type_numeric=k,before_count=vectors[before][i],after_count=vectors[after][i],
                coefficient=beta[i],eta_contribution=contribution[i]) for i,k in enumerate(keys))
        check('complete_target_and_companion_coordinate_ledger',True,coordinates=len(keys),comparisons=4)
        original=matrices['PCC'];edited=original.copy();saved=int(edited[0,1]);edited[0,1]=edited[1,0]=0
        check('physical_edge_override_produces_registered_open_state',np.array_equal(features(edited),vectors['0CC']))
        restored=edited.copy();restored[0,1]=restored[1,0]=saved
        check('real_restore_replays_original_all_inputs',np.array_equal(features(restored),vectors['PCC']) and np.array_equal(restored,original))
        sham=original.copy();sham[0,1]=sham[1,0]=saved
        check('zero_and_same_relation_sham_replay',np.array_equal(features(sham),vectors['PCC']) and np.array_equal(features(original.copy()),vectors['PCC']))
        import pandas as pd
        p=WORK/'audit/graph_fixture_full_ledger.tsv';pd.DataFrame(ledger).to_csv(p,sep='\t',index=False)
        result=dict(passed=True,checks=checks,at=now(),scope='synthetic known graph and toy coefficients; no real COAD model predictions',
            cohort_models_fitted=0,all_inputs_reenumerated=True,artifacts=[artifact(p)],code_sha256=sha(__file__))
    except Exception as ex:
        atomic_json(WORK/'audit/GRAPH_REBUILD_VALIDATION.json',dict(passed=False,checks=checks,error=repr(ex)));raise
    atomic_json(WORK/'audit/GRAPH_REBUILD_VALIDATION.json',result);log('synthetic_graph_rebuild_checks_passed',checks=len(checks))


if __name__=='__main__':main()
