#!/usr/bin/env python3
"""Variable-size closure and complete eta ledger checks, before any test data."""
from local_method.runtime import *
single_threads()
import numpy as np
from local_method import motif_fit as mf
from local_method.closure_core import effective,ledger_group
from local_method.selection_core import anchor


def main():
    checks=[]
    def check(name,passed,**kw):
        checks.append(dict(name=name,passed=bool(passed),**clean(kw)))
        if not passed:raise AssertionError(name)
    try:
        rng=np.random.default_rng(2026103002);n=72;tr=np.arange(54);te=np.arange(54,n)
        keys=np.array([(4<<60)+i for i in range(12)],np.uint64)
        area=rng.uniform(20,100,n);counts=rng.poisson(20,(n,len(keys)));opp=np.full((n,3),2000,np.int64)
        y=np.empty(n,dtype=[('event',bool),('time',float)]);y['event']=np.arange(n)%3!=0;y['time']=rng.uniform(30,1300,n)
        offset=rng.normal(-1,.4,len(tr));ids=[f'SYNTHETIC_{i}' for i in tr]
        panel=mf.select_AP_panel(counts[tr],area[tr],opp[tr],keys,y[tr],offset,ids)
        check('AP_panel_bounded_and_training_supported',len(panel['selected_keys'])==9 and all(r['support']>=panel['support_threshold'] for r in panel['ranking']))
        # Stable type order under shuffled input columns, including tied scores.
        perm=rng.permutation(len(keys));p2=mf.select_AP_panel(counts[tr][:,perm],area[tr],opp[tr],keys[perm],y[tr],offset,ids)
        check('AP_column_order_invariance',panel['selected_keys']==p2['selected_keys'])
        same=np.repeat(counts[:,:1],len(keys),axis=1)
        tie=mf.select_AP_panel(same[tr],area[tr],opp[tr],keys[::-1],y[tr],offset,ids)
        check('AP_ties_use_canonical_numeric_keys',tie['selected_keys']==list(map(int,keys[:9])))
        try:mf.select_AP_panel(counts[tr],area[tr],opp[tr],keys,y[tr],np.full(len(tr),np.nan),ids)
        except ValueError:rejected=True
        else:rejected=False
        check('AP_nonfinite_offset_rejected',rejected)
        selected=np.array(panel['selected_keys'],np.uint64);positions=np.array([int(np.flatnonzero(keys==k)[0]) for k in selected])
        comp=[(3,3,7),(2,5,9)];tc={c:rng.poisson(4,(n,len(mf.closure_keys(c)))).astype(float) for c in comp}
        # Some new legal coordinates are unobserved during training and appear
        # only after an edit. They stay registered with zero fitted design.
        tc[comp[0]][tr,0]=0
        raw,st=mf.fit_state(counts[:,positions],selected,opp,area,tc,comp,tr)
        fit,inc=mf.fit_increment(raw,st,y[tr],offset,.1)
        base=np.exp(-np.exp(rng.normal(-1,.3,n)))[:,None]
        prediction=mf.predict_increment(fit,counts[:,positions],opp,area,tc,base)
        check('closure_saved_forward_exact_replay',np.array_equal(inc,prediction['increment']) and np.array_equal(prediction['survival'],anchor(base,inc)))
        effective_beta,groups=effective(st,fit['model'].coef_)
        constant=-float(np.dot(st['mean']/st['scale'],fit['model'].coef_))
        check('all_raw_coordinate_contributions_sum_to_eta',np.allclose(raw@effective_beta+constant,inc,rtol=1e-12,atol=1e-12))
        modified={c:a.copy() for c,a in tc.items()};modified[comp[0]][te,0]+=3;modified[comp[1]][te,1]+=4
        p1=mf.predict_increment(fit,counts[:,positions],opp,area,modified,base)
        a=raw;ap=p1['raw'];ledger=(ap-a)*effective_beta
        check('complete_edited_response_ledger',np.allclose(ledger.sum(1),p1['increment']-inc,rtol=1e-12,atol=1e-12))
        total=np.zeros(n)
        for g,eff in zip(st['groups'],groups):
            c=tuple(g['states']);v=ledger_group(tc[c],modified[c],area,g,eff);total+=v['total']
        check('quantity_allocation_exact_sum_under_full_state_change',np.allclose(total,p1['increment']-inc,rtol=1e-12,atol=1e-12))
        # Closure preprocessing depends only on permitted training count rows.
        alt={c:a.copy() for c,a in tc.items()}
        for c in comp:alt[c][te]*=100
        _,other=mf.fit_state(counts[:,positions],selected,opp,area,alt,comp,tr)
        check('heldout_counts_cannot_change_closure_transform',all(np.array_equal(st[k],other[k]) for k in ['keep','mean','scale','zero_design_positions']) and all(np.array_equal(a['pi'],b['pi']) for a,b in zip(st['groups'],other['groups'])))
        check('all_closed_open_members_registered_before_fitting',all('0' in ''.join(key.split('|')[1] for key in g['keys']) and len(g['x_cols'])==len(g['keys'])-1 for g in st['groups']))
        restored=mf.predict_increment(fit,counts[:,positions],opp,area,tc,base)
        check('zero_edit_and_real_input_restore',np.array_equal(restored['raw'],raw) and np.array_equal(restored['increment'],inc))
        result=dict(passed=True,at=now(),checks=checks,real_patient_fits=0,full_experiment_passed=False,
                    scope='synthetic motif increment and full contribution algebra; real state rebuild tested separately',
                    implementation=artifact(WORK/'code/local_method/motif_fit.py'),validator=artifact(__file__))
    except Exception as ex:
        atomic_json(WORK/'audit/MOTIF_FIT_VALIDATION.json',dict(passed=False,at=now(),checks=checks,error=repr(ex)));raise
    atomic_json(WORK/'audit/MOTIF_FIT_VALIDATION.json',result);log('motif_fit_checks_passed',checks=len(checks))


if __name__=='__main__':main()
