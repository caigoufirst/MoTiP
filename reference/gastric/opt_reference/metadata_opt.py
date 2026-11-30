"""OPT0/OPT2: original metadata only; never import a response/forward module."""
from common import *
from fractions import Fraction
import platform, shutil, resource

OLD=Path('/data1/yixuandai/baseline_motif_identification_efficiency_v1_21_20261019_004333')
LROOT=Path('/data/yixuandai/baseline_motif_same_permission_v1_23_20261019_170231')
QS=['0.001','0.0025','0.005','0.01','0.025']; SEEDS=[20261015,20261016,20261017]
def stable(*v):return hashlib.sha256('|'.join(map(str,v)).encode()).hexdigest()
def lock(name,obj):
    p=RUN/'locks'/name
    if p.exists():
        prior=read(p);a={k:clean(v) for k,v in obj.items() if k!='code_hashes'}
        assert all(prior.get(k)==v for k,v in a.items()),('locked design changed',name)
        if prior.get('code_hashes')!=obj.get('code_hashes'):
            with (RUN/'logs/LOCK_CODE_AMENDMENTS.jsonl').open('a') as f:f.write(json.dumps(clean(dict(at=now(),lock=name,prior_code=prior.get('code_hashes'),current_code=obj.get('code_hashes'),reason='implementation/artifact repair; exact cases, operations, models and analysis retained; see failure logs')))+'\n')
        return
    js(p,dict(at=now(),new_responses_read=False,**obj))
    p.chmod(0o444)

def opt0():
    assert all(a['match'] for a in read(OUT/'ASSET_AUDIT.json'))
    cases=frame(OUT/'actual_cases.tsv');dev=cases[cases.cohort.eq('development48')]
    ids=read(OLD/'results/EVALUATION_LOCK.json')['eligible_original_patients'];assert len(dev)==48 and len(ids)==30
    rows=[]
    for r in cases[cases.cohort.eq('development48')|cases.patient_id.isin(ids)].itertuples():
        t=read(r.task_path);d=dict(patient_id=r.patient_id,wsi_id=r.wsi_id,source_id=r.source_id,cohort=r.cohort,row_index=int(r.row_index),anchor=bool(r.anchor_v119))
        for k,p in dict(graph=r.graph_path,assignment=r.assignment_path,feature=t['feature_path'],support=Path(t['prepared_dir'])/'valid_patch_support.parquet',contacts=Path(t['prepared_dir'])/'actual_patch_contacts.parquet',raw_image=r.wsi_path).items():
            d[k+'_path']=str(p);d[k+'_exists']=Path(p).is_file();d[k+'_bytes']=Path(p).stat().st_size if Path(p).is_file() else 0
        d['assignment_hash_matches']=sha(r.assignment_path)==r.assignment_sha256
        con=connect(r.graph_path)
        d['parents']=con.execute('SELECT COUNT(*) FROM regions').fetchone()[0];d['coarse_windows']=con.execute('SELECT COUNT(*) FROM windows').fetchone()[0];con.close()
        d['historical_training']=r.cohort=='development48';d['historical_evaluation_repeatedly_exposed']=r.patient_id in ids
        d['prior_exposure']='historical development and prior motif/perturbation exposure; not independent external'
        rows.append(d)
    save('CANDIDATE_INVENTORY.tsv',rows);save('EXPOSURE_AUDIT.tsv',rows)
    free=shutil.disk_usage(RUN).free;assert free>=20*10**9
    js(OUT/'RESOURCE_GATE_INITIAL.json',dict(at=now(),free_bytes=free,reserve_bytes=20*10**9,workers=1,max_initial_workers=2,numeric_threads=1,estimate_pending_OPT1=True))
    js(OUT/'ENVIRONMENT.json',dict(python=sys.executable,version=sys.version,platform=platform.platform(),cpu=platform.processor(),cpu_count=os.cpu_count(),numpy=np.__version__,pandas=pd.__version__,workers=1,numeric_threads=1))
    lock('OPT0_RULES_LOCK.json',dict(config_sha256=sha(RUN/'protocol/OPT1_CONFIG.json'),models_sha256=sha(RUN/'protocol/MODELS.tsv'),inventory_sha256=sha(OUT/'CANDIDATE_INVENTORY.tsv'),namespaces=['OPT1_anchor','OPT3_C02','OPT3_PCP','OPT4_PCC','OPT5_Mpack'],sorting='SHA256(namespace|patient_id|wsi_id|canonical_support_identity)',post_lock_replace=False,forbidden_fits=0,stop_after='OPT6'))
    js(OUT/'OPT0_COMPLETE.json',dict(status='completed',development=48,optimization=30,new_model_calls=0,asset_hashes_match=True))
    say('OPT0_COMPLETE',development=48,optimization=30)

def opt2a():
    lock('OPT2a_LOCK.json',dict(code_sha256=sha(__file__),algorithm='M_pack_v1: carry low dose selections, scan full original sequence and skip nonfitting',q=QS,seeds=SEEDS,source_lock_sha256=sha(OLD/'results/EVALUATION_LOCK.json'),uses_risk=False))
    ids=read(OLD/'results/EVALUATION_LOCK.json')['eligible_original_patients'];rows=[];plans=[];oldmissing=0;afterfits=0;noaction_with_later=0
    utilization_old=[];utilization_new=[];cases=frame(OUT/'actual_cases.tsv').set_index('patient_id')
    for patient in ids:
        plan=read(OLD/'datasets/design'/(patient+'.json'))
        with np.load(track(OLD/'cache'/patient/'source_array_identity.npz')) as z:src={n:z[n].copy() for n in z.files}
        px=src['pixels'];labels=src['labels'];total=int(px[labels==2].sum());assert total==plan['original_S02_pixels']
        exposure=frame(OLD/'cache'/patient/'memberships.parquet');exposure=exposure[exposure.role_id.eq('PCP_C_S02')]
        for seq in plan['parent_orders']:
            seed=int(seq['seed']);sequence=[(int(p),int(i)) for p,i in seq['parent_patch_sequence']]
            assert len({p for p,i in sequence})==len(sequence)
            selected=[];area=0;prev=set()
            for q in QS:
                budget=Fraction(q)*total;old=[];oldarea=0;stop=len(sequence)
                for j,(p,i) in enumerate(sequence):
                    if oldarea+int(px[i])>budget:stop=j;break
                    old.append(i);oldarea+=int(px[i])
                historical=next(a for a in plan['aliases'] if a['arm']=='M19' and a['seed']==seed and Fraction(str(a['q']))==Fraction(q))
                assert old==historical['selected_patch_indices'] and oldarea==historical['changed_pixels']
                mask=next(m for m in plan['masks'] if m['mask_id']==historical['mask_id'])
                with np.load(track(mask['labels_path'])) as z:
                    expected=labels.copy();expected[old]=19;assert np.array_equal(z['edited'],expected) and np.array_equal(z['original'],labels)
                assert sha(mask['labels_path'])==mask['labels_sha256']
                later=any(oldarea+int(px[i])<=budget for p,i in sequence[stop+1:]);afterfits+=later;noaction_with_later+=bool(later and not old)
                for p,i in sequence:
                    if i not in selected and area+int(px[i])<=budget:selected.append(i);area+=int(px[i])
                assert prev<=set(selected) and area<=budget
                assert len({int(src['old_parents'][i]) for i in selected})==len(selected)
                assert all(labels[i]==2 for i in selected);prev=set(selected)
                # Repeat independently to check deterministic scan and inheritance.
                check=[];checkarea=0
                for qq in QS[:QS.index(q)+1]:
                    for p,i in sequence:
                        if i not in check and checkarea+int(px[i])<=Fraction(qq)*total:check.append(i);checkarea+=int(px[i])
                assert check==selected and checkarea==area
                u0=Fraction(oldarea,1)/budget;u1=Fraction(area,1)/budget
                utilization_old.append(u0);utilization_new.append(u1)
                covered=exposure[exposure.patch_index.isin(selected)];oldcovered=exposure[exposure.patch_index.isin(old)]
                d=dict(patient_id=patient,source_id=cases.loc[patient,'source_id'],seed=seed,q=q,total_S02_pixels=total,budget_num=budget.numerator,budget_den=budget.denominator,old_pixels=oldarea,new_pixels=area,old_utilization=float(u0),new_utilization=float(u1),old_no_action=not old,new_no_action=not selected,old_parents=len(old),new_parents=len(selected),old_target_footprints=oldcovered.footprint_id.nunique(),new_target_footprints=covered.footprint_id.nunique(),old_patch_indices=json.dumps(old),new_patch_indices=json.dumps(selected),old_mask_id=historical['mask_id'],physical_selection_changed=set(old)!=set(selected),old_replay_exact=True,all_constraints_passed=True,later_fits=later)
                rows.append(d);plans.append(dict(**d,sequence=sequence,old_labels_sha256=mask['labels_sha256']))
    assert len(rows)==450
    d=save('OPT2a_450_SETTINGS.tsv',rows);js(RUN/'locks/OPT2a_SELECTIONS_LOCK.json',dict(at=now(),responses_read=False,settings=plans));(RUN/'locks/OPT2a_SELECTIONS_LOCK.json').chmod(0o444)
    u0=sum(utilization_old)/450;u1=sum(utilization_new)/450;no0=int(d.old_no_action.sum());no1=int(d.new_no_action.sum());changed=d[d.q.eq('0.005')&d.seed.eq(20261015)&d.physical_selection_changed].patient_id.tolist()
    gate=u1>=u0 and no1<=no0 and (u1>u0 or no1<no0) and bool(changed)
    summary=dict(status='completed',settings=450,patients=30,old_prefix_replay_exact=True,all_constraints_passed=True,mean_utilization_old=float(u0),mean_utilization_new=float(u1),mean_utilization_old_exact=str(u0),mean_utilization_new_exact=str(u1),old_no_action=no0,new_no_action=no1,later_fitting_settings=afterfits,old_no_action_with_later_fit=noaction_with_later,changed_at_main_setting=changed,OPT5_gate_passed=gate,strict_improvement_exact=u1>u0 or no1<no0,new_model_calls=0)
    js(OUT/'OPT2a_COMPLETE.json',summary)
    save('OPT2a_PATIENT_SUMMARY.tsv',d.groupby('patient_id')[['old_utilization','new_utilization','old_no_action','new_no_action']].mean().reset_index())
    save('OPT2a_DOSE_SUMMARY.tsv',d.groupby('q').agg(old_utilization=('old_utilization','mean'),new_utilization=('new_utilization','mean'),old_no_action=('old_no_action','mean'),new_no_action=('new_no_action','mean'),improved=('new_pixels',lambda a:0)).reset_index().drop(columns='improved'))
    say('OPT2a_COMPLETE',**summary)

def opt2b():
    from scipy.optimize import milp, Bounds, LinearConstraint
    import scipy
    from scipy.sparse import lil_matrix,save_npz
    scale=read(LROOT/'results/MATCH_SCALE_LOCK.json');cov=scale['covariates'];sd=np.array(scale['sd']);pool=frame(LROOT/'results/CANDIDATE_EDGE_POOL.parquet');support=frame(LROOT/'results/L_SUPPORT_LOCK.tsv');ids=support[support.L_supported_all_five_seeds].patient_id.tolist();assert len(ids)==25
    queries=read(LROOT/'results/QUERY_LOCK.json')['cases'];seeds=read(RUN/'protocol/OPT1_CONFIG.json')['matching_feasibility']['seeds']
    lock('OPT2b_LOCK.json',dict(code_sha256=sha(__file__),patients=ids,seeds=seeds,covariates=cov,scale_sha256=sha(LROOT/'results/MATCH_SCALE_LOCK.json'),query_sha256=sha(LROOT/'results/QUERY_LOCK.json'),caliper='abs original geometry standardized difference <=1; exact missingness and zero-SD equality',objective='minimax absolute patient equal, five-seed averaged balance; t<=0.2 explicit',tie_break='distance then SHA256(OPT2b|patient|seed|slot|edge_id)',stages_max=2,total_seconds_cap=1200,solver='scipy.optimize.milp/HiGHS',scipy_version=scipy.__version__,options=dict(time_limit=1200,mip_rel_gap=0.0,presolve=True),response_reads=False))
    variables=[];slots=defaultdict(list);edgegroups=defaultdict(list);coverage=[];oldrows=[]
    for q in queries:
        pat=q['patient_id']
        if pat not in ids:continue
        records=pool[pool.patient_id.eq(pat)].sort_values('edge_id').to_dict('records');byid={r['edge_id']:r for r in records}
        for arm in q['arms']:
            if arm['method']!='L-edge':continue
            active=[a for a in arm['queries'][2:] if a.get('mask_id')];n=len(active);assert n
            for a in active:
                assert a['status']=='available';target=byid[a['target_edge_id']];tv=np.array([target[c] for c in cov]);opts=[]
                for r in records:
                    rv=np.array([r[c] for c in cov]);finite=np.isfinite(tv)&np.isfinite(rv)
                    if r['edge_id']==target['edge_id'] or r['wsi_id']!=target['wsi_id'] or not np.array_equal(np.isnan(tv),np.isnan(rv)):continue
                    if not np.isfinite(tv[:9]).all() or np.any(tv[(sd==0)&finite]!=rv[(sd==0)&finite]):continue
                    delta=np.zeros(len(sd));nz=(sd>0)&finite;delta[nz]=(tv[nz]-rv[nz])/sd[nz]
                    if np.any(abs(delta[:9])>1):continue
                    distance=float(np.mean(delta[:9]**2)+np.mean(delta[9:]**2));opts.append((r,delta,distance))
                assert opts
                key=(pat,arm['seed'],a['slot']);weight=1/(25*5*n)
                coverage.append(dict(patient_id=pat,source_id=q['source_id'],seed=arm['seed'],slot=a['slot'],candidates=len(opts),target_edge_id=target['edge_id'],weight=weight))
                old=np.array([byid[a['edge_id']][c] for c in cov]);diff=np.zeros(len(sd));nz=(sd>0)&np.isfinite(tv)&np.isfinite(old);diff[nz]=(tv[nz]-old[nz])/sd[nz]
                oldrows.append(dict(patient_id=pat,source_id=q['source_id'],seed=arm['seed'],slot=a['slot'],weight=weight,edge_id=a['edge_id'],target_edge_id=target['edge_id'],**dict(zip(cov,diff))))
                for rank,(r,delta,distance) in enumerate(sorted(opts,key=lambda t:(t[2],stable('OPT2b',pat,arm['seed'],a['slot'],t[0]['edge_id'])))):
                    j=len(variables);slots[key].append(j);edgegroups[(pat,arm['seed'],r['edge_id'])].append(j)
                    variables.append(dict(patient_id=pat,source_id=q['source_id'],seed=arm['seed'],slot=a['slot'],edge_id=r['edge_id'],target_edge_id=target['edge_id'],a=r['a'],b=r['b'],weight=weight,distance=distance,tie_rank=rank,**dict(zip(cov,delta))))
    v=pd.DataFrame(variables);save('OPT2b_ALL_VARIABLES.parquet',v);save('OPT2b_CANDIDATE_COVERAGE.tsv',coverage);save('OPT2b_OLD_MATCHES.tsv',oldrows)
    N=len(v);K=len(slots)+len(edgegroups)+2*len(cov);A=lil_matrix((K,N+1));lo=np.full(K,-np.inf);hi=np.full(K,np.inf);rr=0
    for ix in slots.values():A[rr,ix]=1;lo[rr]=hi[rr]=1;rr+=1
    for ix in edgegroups.values():A[rr,ix]=1;hi[rr]=1;rr+=1
    D=v[cov].to_numpy().T*v.weight.to_numpy()
    for z in D:
        A[rr,:N]=z;A[rr,N]=-1;hi[rr]=0;rr+=1
        A[rr,:N]=-z;A[rr,N]=-1;hi[rr]=0;rr+=1
    A=A.tocsc();save_npz(RUN/'datasets/OPT2b_constraints.npz',A);np.savez_compressed(RUN/'datasets/OPT2b_bounds.npz',lower=lo,upper=hi)
    lower=np.zeros(N+1);upper=np.ones(N+1);upper[-1]=.2;c=np.zeros(N+1);c[-1]=1
    started=time.monotonic();result=milp(c,integrality=np.r_[np.ones(N),0],bounds=Bounds(lower,upper),constraints=LinearConstraint(A,lo,hi),options=dict(time_limit=1200,mip_rel_gap=0.0,presolve=True));elapsed=time.monotonic()-started
    certificate=dict(status=int(result.status),message=result.message,seconds=elapsed,variables=N,constraints=K,objective=result.fun,mip_gap=getattr(result,'mip_gap',None),mip_dual_bound=getattr(result,'mip_dual_bound',None),mip_node_count=getattr(result,'mip_node_count',None),solver_calls=1,numeric_library_threads_environment=1,HiGHS_threads_option=0,HiGHS_parallel_option='choose',actual_HiGHS_thread_count='not independently instrumented',time_limit_total=1200,solver='HiGHS through scipy.optimize.milp',scipy=scipy.__version__)
    selected=None
    if result.x is not None:
        selected=result.x[:N]>.5
        assert all(selected[ix].sum()==1 for ix in slots.values()) and all(selected[ix].sum()<=1 for ix in edgegroups.values())
        balance=D@selected.astype(float);assert abs(balance).max()<=.2+1e-9
        remain=1200-(time.monotonic()-started)
        if result.status==0 and remain>1:
            upper[-1]=min(.2,float(result.fun)+1e-9);cost=np.r_[v.distance.to_numpy()+1e-10*v.tie_rank.to_numpy()/max(1,N),0]
            r2=milp(cost,integrality=np.r_[np.ones(N),0],bounds=Bounds(lower,upper),constraints=LinearConstraint(A,lo,hi),options=dict(time_limit=remain,mip_rel_gap=0.0,presolve=True));certificate['second_stage']=dict(status=int(r2.status),message=r2.message,objective=r2.fun,seconds=time.monotonic()-started-elapsed);certificate['solver_calls']=2
            if r2.x is not None:selected=r2.x[:N]>.5
        save('OPT2b_SELECTED_MATCHES.tsv',v[selected]);status='completed'
    else:
        status='not_feasible' if result.status==2 else 'completed_negative'
        save('OPT2b_SELECTED_MATCHES.tsv',v.iloc[:0])
    # Coordinate-wise exact finite-candidate envelope: a valid infeasibility lower bound even without edge conflicts.
    minimum=np.zeros(len(cov));maximum=np.zeros(len(cov))
    for ix in slots.values():minimum+=D[:,ix].min(1);maximum+=D[:,ix].max(1)
    olddf=pd.DataFrame(oldrows);oldbalance=(olddf[cov].to_numpy()*olddf.weight.to_numpy()[:,None]).sum(0)
    newbalance=D@selected.astype(float) if selected is not None else np.full(len(cov),np.nan)
    save('OPT2b_BALANCE.tsv',[dict(covariate=c,old_standardized_difference=float(oldbalance[j]),new_standardized_difference=float(newbalance[j]),attainable_relaxed_min=float(minimum[j]),attainable_relaxed_max=float(maximum[j]),bound_proves_infeasible=minimum[j]>.2 or maximum[j]<-.2) for j,c in enumerate(cov)])
    if selected is not None:
        ss=v[selected].copy()
        for unit in ['patient_id','source_id']:
            out=[]
            for value,dd in ss.groupby(unit):
                w=dd.weight.to_numpy();bal=(dd[cov].to_numpy()*w[:,None]).sum(0)/w.sum()
                out.extend(dict(unit=value,covariate=c,standardized_difference=float(bal[j])) for j,c in enumerate(cov))
            save('OPT2b_BALANCE_BY_'+unit+'.tsv',out)
    js(OUT/'OPT2b_SOLVER_CERTIFICATE.json',certificate)
    js(OUT/'OPT2b_COMPLETE.json',dict(status=status,patients=25,slots=len(slots),legal_candidate_variables=N,balance_feasible=selected is not None,mathematical_infeasible=result.status==2,unknown_timeout=result.status==1 and selected is None,new_edits=0,new_risk_forwards=0,new_rule_decoding=0,certificate=certificate))
    say('OPT2b_COMPLETE',status=status,seconds=time.monotonic()-started)

if __name__=='__main__':globals()[sys.argv[1]]()
