#!/usr/bin/env python3
"""Independent synthetic checks before real COAD encoding or fitting."""
from local_method.runtime import *
single_threads()
import ctypes
import itertools
import math
import subprocess
import time
import numpy as np
from local_method import image_core as im, geometry as geo, query_design as qd
from local_method.cox_core import CoxObjective, RidgeCox, survival
from local_method.baseline import LogBreslow
from local_method.recover_only import recover
from local_method.oracle_interface import responses,score_answers
from local_method.closure_core import helmert,encode_group,ledger_group
from local_method.parent_core import parent_components
from local_method.motif_core import iter_numeric_window,decode_type,_window_locus_components
from local_method.statistics import bootstrap_indices,paired_interval,summarize,ARMS,ENDPOINTS
from local_method import noise_decoder,noise


def main():
    start=time.monotonic();checks=[]
    def check(name,passed,**detail):
        checks.append(dict(name=name,passed=bool(passed),**clean(detail)))
        if not passed:raise AssertionError(name)
    try:
        for mpp in (.2325,.2468,.252,.5,1.):
            box=im.physical_read_box(center_x_um=168,center_y_um=280,edge_um=112,mpp_x=mpp,mpp_y=mpp,dimensions=(10000,10000))
            check('physical_scale_'+str(mpp),box.width==round(112/mpp) and box.in_bounds and abs(box.realized_center_x_um-168)<=mpp/2+1e-12,
                  width_px=box.width,width_um=box.width*mpp)
        rng=np.random.RandomState(11)
        rgb=rng.randint(30,235,(224,224,3),dtype=np.uint8)
        m,mask=im.measure_image_qc(rgb)
        check('support_pack_roundtrip',np.array_equal(mask,im.unpack_support(im.pack_support(mask))))
        check('blank_background_rejected','core_low_tissue' in im.core_qc_reasons(im.measure_image_qc(np.full((224,224,3),255,np.uint8))[0]))
        check('QC_inclusive_boundaries',im.core_qc_reasons(im.QcMetrics(.65,100,30,.05,.05))==())
        check('QC_nonfinite_rejected',bool(im.core_qc_reasons(im.QcMetrics(np.nan,100,30,0,0))))
        # Pixel-square geometry: shared edge, corner touch, threshold and above threshold.
        for name,x,y,expected in [('contact',2,0,'C'),('corner',2,2,'P'),('threshold',226,0,'P'),('beyond',227,0,None)]:
            a=np.full((max(4,y+2),max(4,x+2)),-1,np.int32);a[:2,:2]=0;a[y:y+2,x:x+2]=1
            graph=geo.build_window(a,{0:3,1:7},(0,0,a.shape[1],a.shape[0]))
            actual=graph['edges'][0]['relation'] if graph['edges'] else None
            check('geometry_'+name,actual==expected,expected=expected,observed=actual)
        graph=dict(nodes={0:4,1:4,2:4},states={0:3,1:3,2:7},edges=[dict(a=0,b=1,relation='P'),dict(a=0,b=2,relation='C'),dict(a=1,b=2,relation='P')],completeness=dict(status='complete',unknown_pairs=0))
        table=geo.enumerate_window(graph)
        # Independent enumeration by vertex-set connectivity, across all three views.
        expected=0
        for allowed in ({'C'},{'P'},{'C','P'}):
            for k in (2,3):
                for ids in itertools.combinations(range(3),k):
                    edges=[e for e in graph['edges'] if e['a'] in ids and e['b'] in ids and e['relation'] in allowed]
                    if len(edges)>=k-1:expected+=1
        check('induced_all_views_enumeration',len(table)==expected,observations=len(table))
        native=WORK/'code/local_method/native';so=native/'graph_kernel.so';cpp=native/'graph_kernel.cpp'
        build=['g++','-O3','-std=c++17','-shared','-fPIC',str(cpp),'-o',str(so)]
        subprocess.run(build,check=True,capture_output=True,text=True)
        lib=ctypes.CDLL(str(so));ptri=ctypes.POINTER(ctypes.c_int);ptrb=ctypes.POINTER(ctypes.c_uint8)
        lib.canonical_graph.argtypes=[ctypes.c_int,ptri,ptrb,ptrb,ctypes.POINTER(ctypes.c_uint16)];lib.canonical_graph.restype=ctypes.c_uint64
        errors=[]
        for n in range(2,7):
            for repeat in range(12):
                states=rng.randint(0,4,n).astype(np.int32);rel=np.zeros((n,n),np.uint8);bins=rng.randint(0,3,n).astype(np.uint8)
                for a,b in itertools.combinations(range(n),2):rel[a,b]=rel[b,a]=rng.randint(0,3)
                candidates=[]
                for perm in itertools.permutations(range(n)):
                    colors=0;edges=0;area=0
                    for i in perm:colors=(colors<<5)|int(states[i]);area=area*3+int(bins[i])
                    for a,b in itertools.combinations(perm,2):edges=(edges<<2)|int(rel[a,b])
                    candidates.append(((n<<60)|(colors<<(n*(n-1)))|edges,area))
                expected_key,expected_area=min(candidates)
                out=ctypes.c_uint16();key=lib.canonical_graph(n,states.ctypes.data_as(ptri),rel.ctypes.data_as(ptrb),bins.ctypes.data_as(ptrb),ctypes.byref(out))
                errors.append(key!=expected_key or out.value!=expected_area)
        check('locally_compiled_canonical_kernel_vs_all_permutations',not any(errors),cases=len(errors),source_sha256=sha(cpp),binary_sha256=sha(so),compile_command=build)
        from local_method.ap_kernel import APKernal
        kernel=APKernal();apcases=0
        for n in (4,5,6):
            for repeat in range(4):
                colors=rng.randint(0,20,n);rr=np.zeros((n,n),np.uint8)
                for a,b in itertools.combinations(range(n),2):rr[a,b]=rr[b,a]=rng.randint(0,3)
                keys,masks=kernel.enumerate(colors,rr);actual=dict(zip(map(int,masks),map(int,keys)));expected={}
                for k in range(4,n+1):
                    for ids in itertools.combinations(range(n),k):
                        visited={ids[0]};todo=[ids[0]]
                        while todo:
                            a=todo.pop()
                            for b in ids:
                                if rr[a,b] and b not in visited:visited.add(b);todo.append(b)
                        if len(visited)!=k:continue
                        candidates=[]
                        for perm in itertools.permutations(ids):
                            color=0;edge=0
                            for p in perm:color=(color<<5)|int(colors[p])
                            for a,b in itertools.combinations(perm,2):edge=(edge<<2)|int(rr[a,b])
                            candidates.append((k<<60)|(color<<(k*(k-1)))|edge)
                        expected[sum(1<<i for i in ids)]=min(candidates)
                if actual!=expected:raise AssertionError(('AP complete integer enumeration',n,repeat))
                apcases+=1
        check('native_AP_4_5_6_all_connected_induced_sets_vs_Python',True,cases=apcases)
        x=rng.normal(size=(24,4));y=np.array([(bool(i%3),float(i//2+1)) for i in range(24)],dtype=[('event',bool),('time',float)])
        beta=rng.normal(size=4);obj=CoxObjective(x,y,np.ones(4),.1);value,grad=obj(beta)
        eta=x@beta;independent=0.
        for i in np.flatnonzero(y['event']):independent+=math.log(sum(math.exp(v) for v in eta[y['time']>=y['time'][i]]))-eta[i]
        independent=independent/y['event'].sum()+.05*sum(beta**2)
        fd=np.array([(obj(beta+np.eye(4)[j]*1e-5)[0]-obj(beta-np.eye(4)[j]*1e-5)[0])/2e-5 for j in range(4)])
        check('Cox_objective_and_gradient_independent',abs(value-independent)<1e-12 and max(abs(fd-grad))<1e-8,objective_error=abs(value-independent),gradient_error=float(max(abs(fd-grad))))
        fit=RidgeCox(.1).fit(x,y,np.ones(4));eta=fit.predict(x);bl=LogBreslow(eta,y)
        explicit=[];total=0.
        for t in bl.unique_times_:
            total+=int(np.sum(y['event']&(y['time']==t)))/sum(np.exp(eta[y['time']>=t]));explicit.append(total)
        check('Breslow_against_independent_risk_sets',np.allclose(np.exp(bl.log_cumulative_hazard_),explicit,rtol=1e-12,atol=1e-12))
        before=x[0];after=x[1];ledger=(after-before)*fit.coef_
        check('full_eta_ledger',abs((after@fit.coef_-before@fit.coef_)-sum(ledger))<1e-12)
        check('zero_sham_restore_forward',np.array_equal(survival(bl,eta,[5,10]),survival(bl,x.copy()@fit.coef_,[5,10])))
        teacher=qd.teachers();coef=np.array([r['coefficients'] for r in teacher]);families=np.array([r['family'] for r in teacher])
        check('fifteen_teacher_definition',len(teacher)==15 and len(set(r['teacher_id'] for r in teacher))==15)
        for name,X,rank in [('full',np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,1],[2,0,1.]]),3),('AL',np.array([[1,0,0],[0,1,0],[1,1,0],[2,-1,0],[0,0,0.]]),2),('zero',np.zeros((5,3)),0)]:
            Y=responses(X,coef);out=recover(X,Y)
            check('decoder_'+name,out['rank']==rank and max(out['residual_norm'])<1e-12)
            if rank==3:check('decoder_all_rules',np.array_equal(out['answers'],coef.T) and score_answers(out['answers'],coef,families)['false_structure_claim_rate']==0.)
            else:check('decoder_abstention_'+name,np.isnan(out['answers'][2]).all())
        pixels=np.array([1,1,998,1,1]);labels=np.array([2,2,2,3,3]);parents=np.array([0,0,1,2,2]);ids=np.array(list('abcde'))
        mm,sequence=qd.motif_masks(labels,pixels,parents,ids,[0,1,2],2,'synthetic',qd.SEEDS[0])
        check('motif_one_patch_per_parent',all(len({parents[i] for i in r['indices']})==len(r['indices']) for r in mm))
        runner=np.array([1,1,1,2,2]);gap=np.array([1.,1.,2.,1.,1.]);wm,plateau=qd.global_masks(labels,pixels,runner,gap,2)
        check('global_complete_plateau_no_parent_cap',wm[0]['pixels']==0 and wm[1]['indices']==[0,1] and len(set(parents[wm[1]['indices']]))==1)
        path=[dict(q=.005,actual_fraction=.004,delta_risk730=.001,state_id='a'),dict(q=.01,actual_fraction=.003,delta_risk730=.002,state_id='b')]
        ep=qd.endpoint(path,.001)
        check('minimum_observed_actual_area_inclusive_threshold',ep['a_star']==.003 and abs(ep['E']-.88)<1e-15)
        path[1]['technical_failure']=True;check('technical_missing_is_not_nonattainment',qd.endpoint(path,.001)['E'] is None)
        check('absent_structure_not_labeled_technical_failure',qd.endpoint([dict(status='not_applicable_original_target_absent')],.001)['status']=='not_applicable_original_target_absent')
        check('unsupported_risk_endpoint_separate_from_eta',qd.endpoint([dict(risk730_supported=False,delta_eta=.01,actual_fraction=.005,q=.005,state_id='a')],.001)['status']=='endpoint_not_estimable_730_day_support')
        check('valid_no_action_is_observed_nonattainment',qd.endpoint([dict(delta_risk730=0.,actual_fraction=0.,q=.005,state_id='original')],.001)['E']==0.)
        H=helmert(6);g=dict(pi=np.ones(6)/6,H=H);n0=np.array([[1,2,3,4,5,6.]]);n1=n0.copy();n1[0,0]-=1;n1[0,1]+=1
        eff=dict(beta_A=.3,pi=g['pi'],u=H@np.arange(1,6)*.01)
        ll=ledger_group(n0,n1,np.array([10.]),g,eff)
        A,p,X=encode_group(n0,[10.],g);B,pp,XX=encode_group(n1,[10.],g)
        expected=(B-A)*eff['beta_A']+((B[:,None]*(pp-g['pi'])-A[:,None]*(p-g['pi']))@eff['u'])
        check('closure_amount_allocation_exact_ledger',np.allclose(ll['total'],expected,atol=1e-12,rtol=1e-12))
        patch_ids=np.array(['a','b','c','d']);states=np.array([2,2,19,2]);edges=np.array([[0,1],[1,2],[2,3]])
        original,_=parent_components(patch_ids,states,edges)
        edited=states.copy();edited[1]=19;new,_=parent_components(patch_ids,edited,edges)
        restored,_=parent_components(patch_ids,states.copy(),edges)
        check('label_replacement_rebuilds_complete_parent_partition',original.tolist()==[0,0,1,2] and new.tolist()==[0,1,1,2])
        check('actual_parent_restoration',np.array_equal(original,restored))
        # All labeled 3-node relation maps: independently count induced connected subsets.
        enumerations=0
        for rr in itertools.product(('none','C','P'),repeat=3):
            relations=dict(zip(((0,1),(0,2),(1,2)),rr));nodes={0:2,1:2,2:19}
            actual=list(iter_numeric_window(nodes,relations));actual=np.concatenate(actual) if actual else np.empty((0,8),int)
            expected=0
            for allowed in ({'C'},{'P'},{'C','P'}):
                bits=[v in allowed for v in rr];expected+=sum(bits)+int(sum(bits)>=2)
            if len(actual)!=expected:raise AssertionError(('induced exact enumeration',rr,len(actual),expected))
            enumerations+=1
        check('all_three_node_relation_maps_vs_independent_enumeration',True,cases=enumerations)
        # Same physical relation group is merged only across four-neighbor windows.
        obs=np.array([[0,1,-1,0,1,1,w,w] for w in range(4)])
        ww=[dict(i=0,j=0),dict(i=1,j=0),dict(i=2,j=1),dict(i=2,j=2)]
        _,_,_,ct=_window_locus_components(obs,ww)
        check('locus_four_neighbor_not_diagonal_connectivity',sorted(ct.tolist())==[2,2])
        from local_method.global_core import training_weights,scaler_and_within_residual,project
        import pandas as pd
        rows=pd.DataFrame([dict(patient_id=p,wsi_id=p,local_dictionary_version='synthetic',local_id=k,
            role='training' if p!='heldout' else 'old_reference',effective_area_um2=a)
            for p in ['a','b','heldout'] for k,a in enumerate([1.,3.])])
        xx=rng.normal(size=(6,40));ix,w=training_weights(rows,{'a':1,'b':1},['a','b'])
        m,s,res,constant,error=scaler_and_within_residual(rows.iloc[ix].reset_index(drop=True),xx[ix],w)
        altered=xx.copy();altered[4:]=1e8
        mm,ss,rr,_,_=scaler_and_within_residual(rows.iloc[ix].reset_index(drop=True),altered[ix],w)
        check('training_scope_dictionary_scaler_invariant_to_heldout_values',np.array_equal(m,mm) and np.array_equal(s,ss) and np.array_equal(res,rr))
        check('patient_equal_area_weights',np.allclose(w,[.125,.375,.125,.375],rtol=0,atol=0) and error<1e-12)
        from local_method.clinical_preparation import clinical_matrix
        from types import SimpleNamespace
        clinical=pd.DataFrame(dict(age=[40.,60.,np.nan,200.],male=[1.,0.,1.,0.],stage=['I','III','unknown','IV']))
        data=SimpleNamespace(patients=clinical)
        raw,median=clinical_matrix(data,[0,1,2],[2,3])
        check('clinical_age_imputation_training_only_and_stage_categorical',median==50. and raw[0,0]==50. and raw.shape==(2,7))
        # Independently solve GLS normal equations in arbitrary precision.
        import mpmath as mp
        X=np.array([[1.,0,0],[0,1,0],[0,0,1],[1,2,3],[-1,1,2]])
        C=np.eye(5)+np.ones((5,5));prep=noise_decoder.prepare(X,C)
        with mp.workdps(80):
            Xm=mp.matrix(X.tolist());Cm=mp.matrix(C.tolist());H=(Xm.T*Cm**-1*Xm)**-1*Xm.T*Cm**-1
            hp=np.array(H.tolist(),float)
        check('GLS_vs_80_digit_reference',np.allclose(prep['H'],hp,atol=1e-12,rtol=1e-12),max_error=float(abs(prep['H']-hp).max()))
        aa=noise.generate('synthetic',['A+','NULL'],['original','one','one'],repeats=4)
        check('duplicate_physical_state_reuses_identical_noise',np.array_equal(aa[1],aa[2]) and not np.array_equal(aa[0],aa[1]))
        # Patient/fold strata and missing-data behavior independent of model results.
        ids=['p0','p1','p2','p3'];folds=np.array([0,0,1,1]);draws=bootstrap_indices(ids,folds,repeats=10000)
        check('bootstrap_preserves_fold_sizes',np.all((folds[draws]==0).sum(1)==2) and np.all((folds[draws]==1).sum(1)==2))
        values=np.array([1.,2.,np.nan,4.]);ci,boot=paired_interval(values,draws,.975)
        independent=np.array([np.mean([values[i] for i in d if np.isfinite(values[i])]) for d in draws])
        check('bootstrap_independent_patient_loop',np.array_equal(boot,independent) and ci['n_patients']==3)
        rows=[]
        for pi,pid in enumerate(ids):
            for arm in ARMS:
                for seed in qd.SEEDS if arm.startswith('motif') else [-1]:
                    for qi,q in enumerate(qd.Q):
                        delta=(.0011 if arm.startswith('motif') else .0001) if qi>=2 else 0.
                        rows.append(dict(patient_id=pid,arm=arm,seed=seed,q=q,state_id=f'{pid}_{arm}_{seed}_{q}',
                            actual_fraction=q*.8,delta_risk730=delta,delta_eta=delta*10))
        result=summarize(pd.DataFrame(rows),pd.DataFrame(dict(patient_id=ids,fold=folds)),draws)
        prim=result['intervals'].query('role=="co_primary"')
        check('four_arm_patient_aggregation_and_prespecified_intervals',len(prim)==2 and np.allclose(prim.estimate,.84) and
            set(prim.confidence)=={.975} and set(result['intervals'].query('role!="co_primary"').confidence)=={.95})
    except Exception as ex:
        result=dict(passed=False,checks=checks,error=repr(ex),elapsed_seconds=time.monotonic()-start)
        atomic_json(WORK/'audit/NUMERIC_VALIDATION.json',result)
        raise
    result=dict(passed=True,checks=checks,scope='synthetic_reference_core_checks_not_full_C6',
        code_sha256=sha(__file__),reference_manifest_sha256=sha(WORK/'locks/REFERENCE_PORT_MANIFEST.json'),
        implementation_hashes={p.name:sha(p) for p in sorted((WORK/'code/local_method').glob('*.py'))},
        elapsed_seconds=time.monotonic()-start,encoder_numeric_validation_complete=False,
        all_patient_graph_prediction_acceptance_complete=False)
    atomic_json(WORK/'audit/NUMERIC_VALIDATION.json',result);log('numeric_checks_passed',checks=len(checks))


if __name__=='__main__':main()
