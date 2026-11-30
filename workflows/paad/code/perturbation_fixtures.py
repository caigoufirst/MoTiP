"""Independent numerical checks of editing, matching, noise and input probes."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from common import write,now,sha,log
from graphs import Support,native
from algorithms.graph_primitives import compare_features,feature_hash
from algorithms.decoder_primitives import recover
from algorithms.noise_decoder import prepare,apply
from algorithms.noise_primitives import generate
from operators import auxiliary,plan,execute,same_instance,global_platforms,motif_memberships,context_type
from matching import covariates,scale_fit,extend
from identification import teachers,factor_scale,factors,designs
from modeling import triangle_family,ap_state,ap_raw
from probes import plan as probe_plan,apply as probe_apply
from endpoints import path_endpoint

def run(c):
    native(c);checks=[];xy=np.array([(r,col) for r in range(3) for col in range(3)])
    masks=np.ones((9,224,224),bool);frame=pd.DataFrame(dict(patch_id=[f'p{i:03d}' for i in range(9)],global_grid_row=xy[:,0],global_grid_column=xy[:,1],effective_support_pixels=masks.sum((1,2))))
    src=Support('fixture',frame,lambda i:masks[i]);src.primitives();labels=np.array([0,1,0,1,0,1,0,1,0],np.int32)
    base=src.rebuild(labels,'operator_fixture');base.base_features.update(**auxiliary(base));base.input_hash=feature_hash(base.base_features)
    primary=dict(source_state=0,recipient_state=1,composition=(0,0,1));members,edges,coverage=motif_memberships(base,0,1)
    assert edges['PCC']
    d2=np.full((9,20),100.);d2[np.arange(9),labels]=0;runner=1-labels;d2[np.arange(9),runner]=2
    p=plan(base,runner,d2,primary,c['protocol'],'fixture_wsi');target=same_instance(p,base,primary,'fixture_wsi');assert target['status']=='available'
    measured={}
    for corner,sid in target['states'].items():
        g,receipt=execute(base,p['states'][sid]);measured[corner]=g
        assert receipt['passed'] and g.np==base.np and np.array_equal(g.patch_parent,base.patch_parent)
        w=target['witness_window'];a,b,z=target['nodes'];pos={int(v):i for i,v in enumerate(g.nodes[w])};rr=g.matrices[w]
        actual=('P' if rr[pos[a],pos[b]]==2 else '0')+''.join('0CP'[v] for v in sorted([rr[pos[a],pos[z]],rr[pos[b],pos[z]]]))
        assert actual==target['expected_contexts'][corner]
        # Independent sparse connected-component recomputation after overrides.
        assert sorted(g.reference_loci(g.base_obs.values()))==sorted(g.base_loci)
    checks.append('four_states_same_original_instance_all_window_edits_and_real_restore')
    from independent import check_counts
    apkeys=[]
    for n in [4,5,6]:apkeys+=sorted(k for k in base.base_features['AP_all_counts'] if int(k)>>60==n)[:3]
    for graph in measured.values():check_counts(graph,primary,apkeys)
    checks.append('independent_color_preserving_isomorphism_AP_counts_and_six_context_loci')
    pool=covariates(base,0,'fixture_wsi');sc=scale_fit({'fixture':pool},['fixture']);control=extend(p,base,pool,sc)
    if p.get('eligible'):
        for arm in control['arms']:
            assert len(arm['queries'])==5
            if arm['method']=='R-edge':
                e=[q['edge_id'] for q in arm['queries'][2:] if q.get('edge_id')];assert len(e)==len(set(e))
        checks.append('same_permission_control_budget_without_replacement_and_missingness')
    # Whole-platform budgets; two source patches are one plateau and must stay together.
    lab=np.zeros(200,np.int32);run=np.ones(200,np.int32);distance=np.full((200,20),1000.);distance[:,0]=0.;distance[:,1]=np.r_[np.ones(2),np.arange(2,200)]
    choices,platforms=global_platforms(lab,run,distance,np.ones(200,int),0,[.001,.005,.01,.025])
    assert choices[0]['indices']==choices[1]['indices']==[] and choices[2]['indices']==[0,1]
    assert all(len(r['indices'])!=1 for r in choices);checks.append('global_complete_platform_vs_independent_all20_argmin')
    # Exact equality wins only when the runner index is lower than source.
    lab=np.full(2,2,np.int32);run=np.array([1,3]);distance=np.full((2,20),100.);distance[:,2]=0.;distance[0,1]=distance[1,3]=1.
    choices,_=global_platforms(lab,run,distance,np.ones(2,int),2,[.5,1.]);assert choices[0]['indices']==[0] and choices[1]['indices']==[0,1]
    checks.append('global_tie_and_nextafter_threshold_boundary')
    coeff=np.array([r['coefficients'] for r in teachers()]);X=np.diag([2.,3.,4.]);old=recover(X,X@coeff.T)
    assert np.allclose(old['beta'],coeff.T,atol=1e-14) and np.array_equal(old['answers'],np.sign(coeff).T)
    pgls=prepare(X,np.eye(3)+np.ones((3,3)));b,ans,lo,hi=apply(pgls,X@coeff.T,0.)
    assert np.array_equal(ans,old['answers']) and np.allclose(b,coeff.T,atol=1e-14)
    absent=recover(X[:2],(X@coeff.T)[:2]);assert absent['identifiable'].tolist()==[True,True,False]
    checks.append('blind_SVD_GLS_exact_truth_and_coordinate_nonidentifiability')
    z=generate('fixture',['A_POS'],['baseline','physical_a','physical_b'],512);reuse=generate('fixture',['A_POS'],['physical_b','baseline'],512)
    assert np.array_equal(z[2],reuse[0]) and np.array_equal(z[0],reuse[1])
    eps=z[1:]-z[:1];cov=np.cov(eps[:,0],ddof=0);assert np.allclose(cov,np.eye(2)+np.ones((2,2)),atol=.3)
    checks.append('canonical_noise_reuse_and_shared_baseline_covariance')
    values=[]
    for i in range(25):
        m=dict(base.base_features);m['type_counts']=dict(m['type_counts'])
        for j,(_,key) in enumerate(triangle_family((0,0,1),True)):m['type_counts'][key]=i+j+1
        values.append(m)
    st,x=ap_state(values,np.arange(25),[],[(0,0,1)],[str(i) for i in range(25)],primary=(0,0,1));pr=probe_plan(values[12],st['groups'])
    for state in pr['states'].values():
        changed=probe_apply(values[12],state);assert changed['D_area_mm2']==values[12]['D_area_mm2']
        assert np.array_equal(changed['area'],values[12]['area']) and np.isfinite(ap_raw([changed],[],st['groups'])).all()
    for row in pr['aliases']:
        if row.get('state_id') and row['operation'] in ['transfer','matched_bidirectional_transfer']:
            assert sum(pr['states'][row['state_id']]['counts'])==sum(values[12]['type_counts'][k] for k in pr['states'][row['state_id']]['keys'])
    checks.append('registered_conditional_probes_fixed_total_and_non_target_inputs')
    null=path_endpoint([dict(status='original_target_absent')]*5,'risk_delta',.001);assert null['status']=='NA_not_operable'
    points=[dict(q=q,actual_fraction=q,state_id=str(q),risk_delta=0.,status='legal_nonzero') for q in [.001,.0025,.005,.01,.025]]
    assert path_endpoint(points,'risk_delta',.001)['efficiency']==0
    points[2]['risk_delta']=.001;assert path_endpoint(points,'risk_delta',.001)['efficiency']==.8
    points[4]['technical_failure']=True;assert path_endpoint(points,'risk_delta',.001)['efficiency'] is None
    checks.append('nonattainment_not_operable_and_technical_incomplete_are_distinct')
    write(Path(c['work_root'])/'audit/PERTURBATION_FIXTURES.json',dict(at=now(),passed=True,checks=checks,number=len(checks),source_sha256=sha(Path(__file__))))
    log('PERTURBATION_FIXTURES',passed=True,checks=len(checks))
