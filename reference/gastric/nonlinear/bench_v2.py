#!/usr/bin/env python3
"""Bounded V1.25: two KNOWN nonlinear feature maps, old physical queries/noise."""
from pathlib import Path
import sys,json,csv,hashlib,shutil,datetime,time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OLD=Path('/data/yixuandai/fixed_query_gaussian_noise_v1_24_20261019_191027')
METHODS=['M-ID','W-ID','R-edge','L-edge']
MAPS=['SAT','INT']
SIGMAS=np.array([0,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3])
def now(): return datetime.datetime.now().astimezone().isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def rows(p):
    with Path(p).open() as f: return list(csv.DictReader(f,delimiter='\t'))
def table(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if not data: p.write_text('');return
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),delimiter='\t');w.writeheader();w.writerows(data)
def prepare():
    assert not (ROOT/'protocol/LOCK.json').exists(),'Already locked; no overwrite'
    config={
      'at':now(),'run':'V1.25-mini','purpose':'Two bounded known nonlinear basis checks, not discovery of unknown nonlinear laws',
      'maps':{'SAT':'Phi(z)=(tanh(z_A),tanh(z_L),tanh(z_T))',
              'INT':'Phi(z)=(z_A,z_L,z_T*(1+0.5*tanh(z_A)))'},
      'response':'Delta g=(Phi(z_after)-Phi(z_baseline)) dot beta; z=absolute raw factors / old IQR; beta=0.01 * old signed coefficients',
      'truth':'beta_T sign; both maps have strictly positive partial derivative of Phi_T with respect to T at finite A,T',
      'decoder_information':'Same known basis and covariance for all methods; numeric arrays only; no method/rule/true coefficient labels',
      'patients':30,'sources':4,'L_patients':25,'physical_query_designs':335,'logical_query_prefix':5,
      'maps_count':2,'maximum_GLS_preparations':670,'query_seeds':'Original 5 R/L seeds; M/W original design',
      'sigma_levels':SIGMAS.tolist(),'noise_replicates':512,'noise':'Read original common state and teacher draws; include shared baseline subtraction',
      'primary':'Mean of the two maps, five teacher families equal, seeds and repeats averaged within patient, normalized log-sigma trapezoid over positive levels',
      'co_primary':['M-W','M-R'],'per_map':'Descriptive only; cannot choose successful map after seeing outcomes',
      'CI':{'level':0.975,'replicates':10000,'scheme':'Reuse original paired patient/source-cluster index weights'},
      'gain_gate':'n>=20 and sources>=3; both combined interval lower>0; each map and each positive sigma both FPR difference interval upper<=0.05',
      'L_scope':'Descriptive; historical spatial imbalance remains',
      'classification':'Original GLS 1e-8 relative singular cutoff; 1e-8 coordinate tolerance; 95% normal interval, +/-0.001 near-zero band; uncertainty and nonidentifiability count as incorrect',
      'numerical_audit':{'atol':1e-10,'rtol':1e-12,'ill_condition_threshold':1e4,
            'roundoff_bound':'100*eps*retained_condition*max(1,max_abs(reference)); log every use; integer answers must match exactly'},
      'no_new':['patients','physical masks','tissue edits','graph reconstruction','OS model forward','survival/representation fit','response predictor training','B','C','external experiments','clinician contact'],
      'new_computation':'Known nonlinear synthetic response arithmetic and at most 670 GLS coefficient decoders; these are explicitly counted',
      'budget':{'maximum_new_disk_bytes':1000000000,'new_supplement_figure_groups':2},
      'stop':'One fixed run, regardless of positive or negative results; no automatic rule/sigma/case changes',
      'authorization':'Current user permits a small reasonable experiment while external data pending',
      'new_nonlinear_responses_seen':0}
    save(ROOT/'protocol/CONFIG.json',config)
    files=['results/'+x for x in ['OBSERVATION_LOCK.json','PATIENT_LOCK.json','NOISE_LOCK.json','ANALYSIS_LOCK.json','SHARED_STATE_ALIAS_LOCK.json']]
    files+=['datasets/BOOTSTRAP_'+x+'.npz' for x in ['M-W','M-R','M-L']]
    files+=['inputs/historical/'+x for x in ['TEACHERS.tsv','REUSED_FACTORS.tsv','NEW_FACTORS.tsv','REUSED_FACTOR_SCALE_LOCK.json']]
    patients=read(OLD/'results/PATIENT_LOCK.json')['full30']
    files+=['datasets/'+p+'/STATE_NOISE.npz' for p in patients]
    manifest=[]
    for rel in files:
        a=OLD/rel;b=ROOT/'inputs'/rel;b.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a,b)
        manifest.append(dict(source=str(a),local=str(b.relative_to(ROOT)),bytes=a.stat().st_size,sha256=sha(a)))
    for name in ['decoder.py','independent.py']:
        a=OLD/'code'/name;b=ROOT/'code'/name;shutil.copy2(a,b)
        manifest.append(dict(source=str(a),local=str(b.relative_to(ROOT)),bytes=a.stat().st_size,sha256=sha(a)))
    table(ROOT/'protocol/SOURCE_MANIFEST.tsv',manifest)
    plan='''<!doctype html><meta charset="utf-8"><title>V1.25 小范围预登记</title>
    <style>body{max-width:960px;margin:40px auto;font:18px/1.7 sans-serif;color:#17314b}code{background:#eef4f7}</style>
    <h1>两种已知非线性规则：固定查询的补充验证</h1>
    <p>只复用原30人、335个完整查询设计、15条系数规则与512次共享噪声。没有新组织编辑、生存模型推理或训练。</p>
    <p>先按旧开发IQR缩放绝对A/L/T水平，再计算两种映射：SAT=(tanh A,tanh L,tanh T)；
    INT=(A,L,T·(1+0.5 tanh A))。响应是映射前后差与原系数的内积，不能直接对差值取tanh。</p>
    <p>非线性函数形式对所有解码器公开且相同，只估计三个未知系数；不宣称学习未知非线性机制。</p>
    <p>主终点等权合并两种映射。M–W与M–R用原配对患者/来源簇97.5%区间，且每映射每正噪声层的误报差上界均≤0.05。
    单独映射只描述；L仍有匹配不平衡，只描述。</p>
    <p>最多670次GLS矩阵准备、两组补充图、1GB新目录；无论正负到此停止，不追加规则或改阈值。
    全部物理操作权限沿用原任务，因此M/W整体比较不等于同权限纯选址比较。</p>
    <p>医生组织学核验另保留方案；本轮不联系医生、不启动外部实验。</p>'''
    (ROOT/'protocol/PLAN.html').write_text(plan)
    targets=['protocol/CONFIG.json','protocol/SOURCE_MANIFEST.tsv','protocol/PLAN.html','code/bench.py','code/decoder.py','code/independent.py']
    save(ROOT/'protocol/LOCK.json',{'at':now(),'new_nonlinear_responses_seen':0,'files':{p:sha(ROOT/p) for p in targets}})
    print('PREPARED_LOCKED',len(manifest),'sources',flush=True)
def check_sources():
    for rel,digest in read(ROOT/'protocol/LOCK.json')['files'].items(): assert sha(ROOT/rel)==digest,rel
    for r in rows(ROOT/'protocol/SOURCE_MANIFEST.tsv'):
        assert sha(ROOT/r['local'])==r['sha256'],r['local']
        if Path(r['source']).exists(): assert sha(r['source'])==r['sha256'],r['source']
def phi(z,name):
    if name=='SAT':return np.tanh(z)
    out=z.copy();out[...,2]=z[...,2]*(1+.5*np.tanh(z[...,0]));return out
def run():
    from decoder import prepare as gls,apply
    from independent import independent_prepare,independent_classify,independent_trapezoid
    check_sources()
    assert not (ROOT/'results/SCIENTIFIC_COMPLETE.json').exists(),'No rerun over scientific results'
    assert not (ROOT/'results/START.json').exists(),'Interrupted run must be audited before resuming'
    save(ROOT/'results/START.json',{'at':now(),'lock_sha256':sha(ROOT/'protocol/LOCK.json')})
    start=time.time()
    amend=read(ROOT/'protocol/ENGINEERING_LOCK.json')
    for rel,h in amend['files'].items(): assert sha(ROOT/rel)==h
    from high_precision import high_precision_pair
    pl=read(ROOT/'inputs/results/PATIENT_LOCK.json');patients=pl['full30'];source=pl['patient_sources']
    obs=[d for d in read(ROOT/'inputs/results/OBSERVATION_LOCK.json')['designs'] if d['prefix']==5]
    assert len(obs)==335 and len(patients)==30
    teachers=rows(ROOT/'inputs/inputs/historical/TEACHERS.tsv')
    beta=np.array([[float(t['bA']),float(t['bL']),float(t['bT'])] for t in teachers])*np.array([float(t['amplitude']) for t in teachers])[:,None]
    truth=np.sign(beta[:,2]).astype(np.int8)
    families=[t['family'] for t in teachers];uni=sorted(set(families));assert len(uni)==5
    weights=np.array([1/5/families.count(f) for f in families])
    fprweights=np.array([1/3/families.count(f) if f in ['abundance','low_order','null'] else 0 for f in families])
    scales=np.array([x['scale'] for x in read(ROOT/'inputs/inputs/historical/REUSED_FACTOR_SCALE_LOCK.json')['factors']])
    bases={}
    for name in ['REUSED_FACTORS.tsv','NEW_FACTORS.tsv']:
        for r in rows(ROOT/'inputs/inputs/historical'/name):
            if r['mask_id']=='baseline':
                v=np.array([float(r[x]) for x in ['A','L','T']])
                if r['patient_id'] in bases:assert np.array_equal(bases[r['patient_id']],v)
                bases[r['patient_id']]=v
    vals=np.full((30,2,4,8,5,512),np.nan)
    design_rows=[];audit=[];signals=[];exceptions=[];ledger=[]
    numerical_max=0.;answer_calls=0
    for pi,p in enumerate(patients):
        with np.load(ROOT/'inputs/datasets'/p/'STATE_NOISE.npz') as data:
            ids=data['state_ids'].astype(str);dx=data['delta_X'].copy();znoise=data['standard_normal'].copy()
            assert list(data['teacher_ids'])==[t['teacher_id'] for t in teachers]
        assert ids[0].startswith('baseline_') and np.array_equal(dx[0],np.zeros(3))
        lookup={s:i for i,s in enumerate(ids)};z0=bases[p]/scales;z=dx+z0
        pd=[d for d in obs if d['patient_id']==p];records=[]
        recH=[];recV=[];recX=[];recMean=[];recNoise=[];recAnswers=[];recIdent=[]
        for fi,name in enumerate(MAPS):
            dp=phi(z,name)-phi(z0,name);mu=dp@beta.T
            assert np.array_equal(mu[0],np.zeros(15))
            signals.append(dict(patient_id=p,map=name,unique_nonbaseline_states=len(ids)-1,
              median_abs_response=float(np.median(np.abs(mu[1:]))),max_abs_response=float(np.max(np.abs(mu))),
              min_abs_nonzero_response=float(np.min(np.abs(mu[np.abs(mu)>0]))) if np.any(mu) else 0.))
            methodvals={m:[] for m in METHODS}
            for d in pd:
                ix=[lookup[s] for s in d['state_ids']];X=dp[ix].reshape(-1,3);m=len(ix);C=np.eye(m)+np.ones((m,m))
                assert np.allclose(dx[ix].reshape(-1,3),np.array(d['X']).reshape(-1,3),atol=1e-14,rtol=0)
                prep=gls(X,C);ref=independent_prepare(X)
                assert prep['rank']==ref['rank'] and np.array_equal(prep['identifiable'],ref['identifiable'])
                rid=name+'__'+d['design_id'];cond=prep['retained_condition']
                if prep['rank']==3:
                    h1,h2=high_precision_pair(X)
                    prep['H']=h1;ref['H']=h2
                    prep['V']=h1@C@h1.T;ref['V']=h2@C@h2.T
                eps=(znoise[ix]-znoise[0]).reshape(m,15*512)
                bmean=prep['H']@mu[ix];bnoise=prep['H']@eps
                am=np.empty((8,5,512));ansstore=[]
                maxerr=0.;all_equal=True
                for si,sigma in enumerate(SIGMAS):
                    y=(mu[ix,:,None]+sigma*(znoise[ix]-znoise[0])).reshape(m,15*512)
                    b,ans,_,_=apply(prep,y,float(sigma))
                    br=ref['H']@y;se=sigma*np.sqrt(np.maximum(np.diag(ref['V']),0))[:,None]
                    ar=independent_classify(br,se,ref['identifiable'])
                    err=float(np.max(np.abs(b-br)));maxerr=max(maxerr,err);numerical_max=max(numerical_max,err)
                    if not np.allclose(b,br,atol=1e-10,rtol=1e-12):
                        bound=100*np.finfo(float).eps*cond*max(1.,float(np.max(np.abs(br))))
                        assert cond>1e4 and err<=bound,(rid,sigma,err,bound)
                        exceptions.append(dict(record=rid,sigma=float(sigma),error=err,bound=bound))
                    assert np.array_equal(ans,ar),(rid,sigma,'integer disagreement')
                    a=ans[2].reshape(15,512);ansstore.append(a)
                    am[si,0]=weights@(a==truth[:,None]);am[si,1]=weights@(np.abs(a)<=1)
                    am[si,2]=fprweights@((a==-1)|(a==1));am[si,3]=weights@(a==2);am[si,4]=weights@(a==3)
                    answer_calls+=1
                methodvals[d['method']].append(am)
                design_rows.append(dict(record_id=rid,patient_id=p,source_id=source[p],map=name,method=d['method'],
                  seed=d['seed'],logical_queries=5,unique_physical_observations=m,rank=prep['rank'],
                  T_identifiable=bool(prep['identifiable'][2]),T_rowspace_residual=float(prep['coordinate_residual'][2]),
                  retained_condition=cond,state_ids=json.dumps(d['state_ids']),transformed_X=json.dumps(X.tolist())))
                audit.append(dict(record_id=rid,all_integer_answers_equal=True,max_beta_error=maxerr,GLS_preparations=1))
                H=np.zeros((3,5));H[:,:m]=prep['H'];XX=np.zeros((5,3));XX[:m]=X
                records.append(rid);recH.append(H);recV.append(prep['V']);recX.append(XX);recMean.append(bmean)
                recNoise.append(bnoise.reshape(3,15,512));recAnswers.append(np.array(ansstore));recIdent.append(prep['identifiable'])
            for mi,method in enumerate(METHODS):
                if methodvals[method]: vals[pi,fi,mi]=np.mean(methodvals[method],axis=0)
        out=ROOT/'datasets'/p;out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/'RECOVERY.npz',record_ids=np.array(records),H=recH,V=recV,transformed_X=recX,
           beta_mean=recMean,beta_noise_unit=recNoise,T_answers=recAnswers,identifiable=recIdent,baseline_raw=bases[p],scales=scales)
        ledger.append(dict(patient_id=p,physical_states_reused=len(ids),nonlinear_GLS_preparations=len(records),
           new_physical_masks=0,OS_forwards=0,new_patients=0))
        print('PATIENT',pi+1,'/30',p,'preparations',len(records),flush=True)
    assert len(design_rows)==670 and answer_calls==670*8
    assert np.isfinite(vals[:,:,:3]).all()
    np.savez_compressed(ROOT/'datasets/REPLICATE_METRICS.npz',values=vals,patient_ids=patients,maps=MAPS,methods=METHODS,
         sigmas=SIGMAS,metrics=['accuracy','determined','FPR','uncertain','nonidentifiable'])
    table(ROOT/'results/DESIGNS.tsv',design_rows);table(ROOT/'results/SIGNAL_DIAGNOSTICS.tsv',signals)
    table(ROOT/'results/INDEPENDENT_DECODER_AUDIT.tsv',audit);table(ROOT/'results/RESOURCE_LEDGER.tsv',ledger)
    save(ROOT/'results/NUMERICAL_ROUNDOFF_EXCEPTIONS.json',exceptions)
    curves=[]
    for fi,name in enumerate(MAPS):
        for mi,method in enumerate(METHODS):
            valid=np.isfinite(vals[:,fi,mi,0,0,0])
            for si,sigma in enumerate(SIGMAS):
                a=np.mean(vals[valid,fi,mi,si],axis=(0,2))
                curves.append(dict(map=name,method=method,n_patients=int(valid.sum()),sigma=float(sigma),
                    **dict(zip(['accuracy','determined','FPR','uncertain','nonidentifiable'],map(float,a))),
                    conditional_accuracy=float(a[0]/a[1]) if a[1]>0 else 'NA'))
    table(ROOT/'results/NOISE_CURVES.tsv',curves)
    x=np.log10(SIGMAS[1:])
    integrated=np.trapezoid(vals[:,:,:,1:,0,:],x,axis=3)/(x[-1]-x[0])
    independent_int=independent_trapezoid(vals[:,:,:,1:,0,:].transpose(0,1,2,4,3),SIGMAS[1:])
    assert np.allclose(integrated,independent_int,atol=1e-14,equal_nan=True)
    pats=[]
    for pi,p in enumerate(patients):
        for fi,name in enumerate(MAPS):
            for mi,method in enumerate(METHODS):
                v=integrated[pi,fi,mi]
                if np.isfinite(v).all(): pats.append(dict(patient_id=p,source_id=source[p],map=name,method=method,integrated_score=float(np.mean(v))))
    table(ROOT/'results/PATIENT_INTEGRATED_SCORES.tsv',pats)
    estimates=[];fprrows=[];gates=[];source_rows=[]
    for comp,mi in [('M-W',1),('M-R',2),('M-L',3)]:
        with np.load(ROOT/'inputs/datasets'/('BOOTSTRAP_'+comp+'.npz')) as b:
            pop=list(b['patient_ids']);wp=b['patient_weights'].astype(float);ws=b['cluster_patient_weights'].astype(float)
        wp/=wp.sum(axis=1,keepdims=True);ws/=ws.sum(axis=1,keepdims=True)
        pix=[patients.index(p) for p in pop]
        def intervals(d):
            return np.quantile(wp@d,[.0125,.9875]),np.quantile(ws@d,[.0125,.9875])
        fprpass=True
        for fi,name in enumerate(MAPS):
            for si,sigma in enumerate(SIGMAS[1:],1):
                d=np.mean(vals[pix,fi,0,si,2]-vals[pix,fi,mi,si,2],axis=1);ci,sc=intervals(d)
                passed=bool(ci[1]<=.05 and sc[1]<=.05);fprpass &= passed
                fprrows.append(dict(comparison=comp,map=name,sigma=float(sigma),FPR_diff=float(np.mean(d)),
                    patient_lo=float(ci[0]),patient_hi=float(ci[1]),source_lo=float(sc[0]),source_hi=float(sc[1]),passed=passed))
        for scope,fi in [('combined',None),('SAT',0),('INT',1)]:
            vv=integrated[pix].mean(axis=1) if fi is None else integrated[pix,fi]
            reps=vv[:,0]-vv[:,mi];d=reps.mean(axis=1);ci,sc=intervals(d)
            estimates.append(dict(comparison=comp,scope=scope,n_patients=len(pop),n_sources=len(set(source[p] for p in pop)),
              M_score=float(vv[:,0].mean()),comparator_score=float(vv[:,mi].mean()),difference=float(d.mean()),
              patient_lo=float(ci[0]),patient_hi=float(ci[1]),source_lo=float(sc[0]),source_hi=float(sc[1]),
              MC_SE=float(np.std(reps.mean(axis=0),ddof=1)/np.sqrt(512)),
              inferential_status='co_primary' if scope=='combined' and comp!='M-L' else 'descriptive'))
            if scope=='combined':
                support=len(pop)>=20 and len(set(source[p] for p in pop))>=3
                gain=support and ci[0]>0 and sc[0]>0 and fprpass and comp!='M-L'
                gates.append(dict(comparison=comp,minimum_support=bool(support),both_combined_CI_lower_positive=bool(ci[0]>0 and sc[0]>0),
                   all_map_sigma_FPR_gates=bool(fprpass),registered_gain_supported=bool(gain),L_descriptive_only=comp=='M-L'))
                for s in sorted(set(source[p] for p in pop)):
                    mask=np.array([source[p]==s for p in pop])
                    source_rows.append(dict(comparison=comp,source=s,n=int(mask.sum()),mean_difference=float(d[mask].mean()),
                          leave_this_source_out=float(d[~mask].mean())))
    table(ROOT/'results/PRIMARY_ESTIMATES.tsv',estimates);table(ROOT/'results/FPR_GATES.tsv',fprrows)
    table(ROOT/'results/SCIENTIFIC_GAIN_GATES.tsv',gates);table(ROOT/'results/SOURCE_DIAGNOSTICS.tsv',source_rows)
    check_sources()
    save(ROOT/'results/SCIENTIFIC_COMPLETE.json',dict(at=now(),technical_acceptance=True,
      engineering_attempts=3,prior_attempt_failed=True,high_precision_full_rank_GLS=True,
      unique_scientific_GLS_preparations=670,technical_replay_preparations_before_failure=211,
      total_GLS_preparations_including_failed_attempt=881,
      patients=30,sources=4,nonlinear_maps=2,reused_query_designs=335,nonlinear_GLS_preparations=670,
      decoder_calls=answer_calls,scalar_T_answers=answer_calls*15*512,independent_integer_disagreements=0,
      max_independent_beta_error=numerical_max,roundoff_exceptions=len(exceptions),
      elapsed_seconds=time.time()-start,new_patients=0,new_masks=0,new_graphs=0,OS_model_forwards=0,
      survival_fits=0,representation_fits=0,auxiliary_response_predictor_fits=0,original_sources_unchanged=True,
      scientific_gain=gates,stop='No additional rules, patients, queries, experiments or response predictors',
      general_nonlinear_discovery_claim=False,external_validation=False))
    print('COMPLETE',json.dumps(gates),flush=True)
if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ['prepare','run']: raise SystemExit('usage: bench.py prepare|run')
    (prepare if sys.argv[1]=='prepare' else run)()

