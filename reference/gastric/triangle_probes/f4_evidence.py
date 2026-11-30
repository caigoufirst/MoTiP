"""All prespecified members retained; blocked uncertainty and paired controls."""
from representation import *
from streaming import Stream
import pyarrow.parquet as pq

class Stats:
    def __init__(self,ds):
        self.ds=ds;self.wp,self.ws=bootweights(len(ds['co']),ds['co'].source_id.to_numpy(),CFG['seeds']['bootstrap']);self.den={}
    def __call__(self,g):
        if len(g):assert not g.row_index.duplicated().any(),'one state/contrast per patient per estimand'
        n=len(g);sources=g.source_id.nunique() if n else 0;out=dict(n_patients=n,n_sources=sources,bootstrap_replicates=2000,source_interval_status='few_clusters_descriptive_unstable' if sources<=5 else 'conditional_cluster_interval',uncertainty='conditional on frozen models and selected candidate dictionaries; no training uncertainty')
        pos=g.row_index.to_numpy(int) if n else np.array([],int);key=tuple(pos)
        if key not in self.den:self.den[key]=[(w[:,pos].sum(1)) for w in [self.wp,self.ws]]
        for label,w,den in zip(['patient','source'],[self.wp,self.ws],self.den[key]):
            ok=den>0;out[label+'_valid_bootstrap']=int(ok.sum())
            vals=g[['delta_eta','delta_risk730_pp']].to_numpy(float) if n else np.zeros((0,2))
            if n and np.all(vals==vals[0]):lo=hi=vals[0]
            elif ok.any():
                means=(w[:,pos]@vals)[ok]/den[ok,None];lo,hi=np.quantile(means,[.025,.975],axis=0)
            else:lo=hi=np.array([np.nan,np.nan])
            for j,c in enumerate(['eta','risk_pp']):out[f'{c}_{label}_mean_ci_low']=float(lo[j]);out[f'{c}_{label}_mean_ci_high']=float(hi[j])
        for c in ['delta_eta','delta_risk730_pp','L_amount','L_allocation']:
            if c in g:out[c+'_mean']=float(g[c].mean()) if n else np.nan;out[c+'_median']=float(g[c].median()) if n else np.nan
        for c in ['actual_k','actual_donor_fraction','actual_total_fraction','donor_original_count','total_original_count']:
            if c in g:
                for fn in ['min','median','max']:out[c+'_'+fn]=float(getattr(g[c],fn)()) if n else np.nan
        out.update(positive_numeric=int((g.delta_eta>0).sum()) if n else 0,negative_numeric=int((g.delta_eta<0).sum()) if n else 0,exact_zero=int((g.delta_eta==0).sum()) if n else 0)
        return out

def inner_sensitivity(ds):
    idx=frame(OUT/'inner_model_index.tsv');weights=frame(OUT/'subtype_weights.tsv');rows=[]
    for slot in SLOTS:
        for bg in BG:
            wm=weights[(weights.slot==slot)&(weights.background==bg)&(weights.representation=='CLOSURE_FULL111')].set_index('canonical_key');irs=idx[(idx.slot==slot)&(idx.background==bg)&(idx.representation=='CLOSURE_FULL111')]
            for ir in irs.itertuples():
                b=load(ir.asset_path);st=b['state'];_,eff=effective(st,b['beta']);tr=np.array(b['training_rows']);raw=raw_matrix(ds,st['groups']);xx=transform110(raw,st)[tr];U,s,Vt=np.linalg.svd(xx,full_matrices=False);tol=max(xx.shape)*np.finfo(float).eps*s[0];rowspace=Vt[s>tol]
                for p in ds['pairs'][ds['pairs'].slot==slot].itertuples():
                    g=next(g for g in st['groups'] if g['composition']==p.composition);ef=next(g for g in eff if g['composition']==p.composition);a=g['keys'].index(p.forward_donor);t=g['keys'].index(p.forward_recipient);delta=float(ef['b_m'][t]-ef['b_m'][a]);full=float(wm.loc[p.forward_recipient,'effective_subtype_weight']-wm.loc[p.forward_donor,'effective_subtype_weight'])
                    v=np.zeros(len(st['keep']));direction=g['H'][t]-g['H'][a]
                    for col,z in zip(g['x_cols'],direction):
                        at=np.flatnonzero(st['keep']==col)
                        if len(at):v[at[0]]=z/st['scale'][at[0]]
                    residual=v-rowspace.T@(rowspace@v);frac=float(np.linalg.norm(residual)/np.linalg.norm(v)) if np.linalg.norm(v) else np.nan
                    rows.append(dict(slot=slot,background=bg,pair_id=p.pair_id,composition=p.composition,donor_key=p.forward_donor,recipient_key=p.forward_recipient,inner=ir.inner,lambda_value=ir.selected_lambda,final_weight_difference=full,inner_weight_difference=delta,final_sign=int(np.sign(full)),inner_sign=int(np.sign(delta)),same_sign=bool(np.sign(full)==np.sign(delta)),null_direction_fraction=frac,data_direction_in_training_span=frac<=1e-8,training_n=len(tr),train_donor_holders=int((g['counts'][tr,a]>0).sum()),train_recipient_holders=int((g['counts'][tr,t]>0).sum()),model_path=ir.asset_path,model_sha256=ir.asset_sha256,interpretation='overlapping inner training sensitivity at final selected lambda; no extra fit or independent replication'))
    return save('inner_fit_contrast_sensitivity.tsv',rows)

def A_comparisons(ds,stat):
    cache=load(OUT/'A_metric_cache.pkl');rows=[];fixed=frame(OUT/'A_fixed_weight_summary.tsv').set_index(['background','representation'])
    for bg in BG:
        for left,right in [('CLOSURE_FULL111','TARGET_TOTAL111'),('CLOSURE_FULL111','TRI_COMPOSITION110'),('CLOSURE_FULL111','OLD9')]:
            deltas={name:np.zeros(2000) for name in ['C730','Brier730','IBS']};point={name:0. for name in deltas}
            for kind,w in [('patient',stat.wp),('source',stat.ws)]:
                vals={name:np.zeros(2000) for name in deltas};valid={name:np.ones(2000,bool) for name in deltas}
                for slot in SLOTS:
                    a=cache[f'{bg}/{left}/slot{slot}'];b=cache[f'{bg}/{right}/slot{slot}'];pos=a['rows'];ww=w[:,pos];den=ww.sum(1);weight=a['original_fold_weight'];cden=np.einsum('bi,ij,bj->b',ww,a['Cden'],ww,optimize=True);anum=np.einsum('bi,ij,bj->b',ww,a['Cnum'],ww,optimize=True);bnum=np.einsum('bi,ij,bj->b',ww,b['Cnum'],ww,optimize=True);valid['C730']&=cden>0;vals['C730']+=weight*np.divide(anum-bnum,cden,out=np.zeros(2000),where=cden>0)
                    for metric,col in [('Brier730','brier_grid'),('IBS','IBS_patient')]:
                        av=a[col][:,-1] if metric=='Brier730' else a[col];bv=b[col][:,-1] if metric=='Brier730' else b[col];valid[metric]&=den>0;vals[metric]+=weight*np.divide(ww@(av-bv),den,out=np.zeros(2000),where=den>0)
                for metric,v in vals.items():
                    ok=valid[metric];lo,hi=np.quantile(v[ok],[.025,.975]) if ok.any() else [np.nan,np.nan];rows.append(dict(background=bg,left_representation=left,right_representation=right,metric=metric,point_difference=float(fixed.loc[(bg,left),metric]-fixed.loc[(bg,right),metric]),resampling=kind,ci_low=lo,ci_high=hi,valid_replicates=int(ok.sum()),bootstrap_replicates=2000,weight_rule='fixed prescribed heldout_n/185; all three fold metrics must be estimable in resample',paired=True,interpretation='conditional information diagnostic; no model selection or discovery test'))
    return save('A_paired_comparisons.tsv',rows)


def main():
    assert read(OUT/'F3_COMPLETE.json')['new_fits']==0
    ds=dataset();stat=Stats(ds);primary=frame(OUT/'primary_responses.parquet');pairs=ds['pairs'];sens=inner_sensitivity(ds);A_comparisons(ds,stat)
    wm=frame(OUT/'subtype_weights.tsv').set_index(['slot','background','representation','canonical_key']);traces=frame(OUT/'instance_trace.tsv');pairrows=[];amount=[]
    for slot in SLOTS:
        for bg in BG:
            for rep in REPS:
                m=primary[(primary.slot==slot)&(primary.background==bg)&(primary.representation==rep)]
                for role in ['heldout','training']:
                    r=m[m.role==role]
                    for subset in ['all_valid','within_training_range']:
                        a=r if subset=='all_valid' else r[r.within_training_range]
                        for comp in CFG['selection']['target_compositions_by_slot'][str(slot)]:
                            for op in ['Q1_SOFT_AMOUNT','Q1I_INTEGER_AMOUNT']:
                                x=a[(a.composition==comp)&(a.operation==op)];amount.append(dict(slot=slot,background=bg,representation=rep,role=role,subset=subset,composition=comp,operation=op,q=.5,nonestimable_reason='no exact integer half (gcd rule) or no positive registered total' if not len(x) else '',**stat(x)))
                        for p in pairs[pairs.slot==slot].itertuples():
                            for direction,s,t in [('FWD',p.forward_donor,p.forward_recipient),('REV',p.forward_recipient,p.forward_donor)]:
                                budgets=['own_donor','same_k_min']
                                sc=s.split('|')[1];tc=t.split('|')[1]
                                if p.composition=='S01_S12_S14':
                                    budgets+=['S01_TRISTATE']
                                    if direction=='FWD' and sc=='CCC':budgets+=['S01_COMMON_C_ORIGIN']
                                else:
                                    if p.template_id.startswith('S02_CLOSE_'):budgets+=['S02_COMMON_CLOSURE_'+direction]
                                    for qi,c in enumerate([['PCC','PCP','0CC','0CP'],['PCP','PPP','0CP','0PP']],1):
                                        if sc in c and tc in c:budgets+=[f'S02_SQUARE{qi}']
                                ss=sens[(sens.slot==slot)&(sens.background==bg)&(sens.pair_id==p.pair_id)]
                                for budget in budgets:
                                    for op in ['Q3_TRANSFER','Q3L_DONOR_LOSS','Q3G_RECIPIENT_GAIN','Q3C_MATCHED_AMOUNT']:
                                        x=a[(a.pair_id==p.pair_id)&(a.direction==direction)&(a.budget_scope==budget)&(a.operation==op)]
                                        diff=wm.loc[(slot,bg,rep,t),'effective_subtype_weight']-wm.loc[(slot,bg,rep,s),'effective_subtype_weight']
                                        pairrows.append(dict(slot=slot,background=bg,representation=rep,role=role,subset=subset,composition=p.composition,pair_id=p.pair_id,template_id=p.template_id,question_family=p.question_family,direction=direction,donor_key=s,recipient_key=t,budget_scope=budget,operation=op,q=.5,effective_weight_difference=diff,inner_same_sign=int(ss.same_sign.sum()) if rep=='CLOSURE_FULL111' else None,inner_span_supported=int(ss.data_direction_in_training_span.sum()) if rep=='CLOSURE_FULL111' else None,nonestimable_reason='no eligible donor/common-holder patient' if not len(x) and subset=='all_valid' else 'no eligible state inside all training marginal ranges' if not len(x) else '',**stat(x)))
                say('F4_PAIR_EVIDENCE',slot=slot,background=bg,representation=rep)
    save('pair_evidence.tsv',pairrows);save('composition_summary.tsv',amount)
    paired=[];base=['slot','model_identity','background','representation','role','row_index','patient_id','source_id','composition','actual_k'];spec=base+['pair_id','direction','budget_scope']
    def contrast(l,r,on,name):
        z=l.merge(r,on=on,suffixes=('_l','_r'),validate='one_to_one')
        if not len(z):return
        out=z[on].copy();out['contrast']=name
        for c in ['delta_eta','delta_risk730_pp','L_amount','L_allocation']:out[c]=z[c+'_l']-z[c+'_r']
        out['left_state_hash']=z.state_hash_l;out['right_state_hash']=z.state_hash_r;out['left_delta_eta']=z.delta_eta_l;out['right_delta_eta']=z.delta_eta_r;out['within_training_range']=z.within_training_range_l&z.within_training_range_r;paired.append(out)
    q=primary[primary.operation=='Q3_TRANSFER'];mini=q[q.budget_scope=='same_k_min']
    contrast(mini[mini.direction=='FWD'],mini[mini.direction=='REV'],base+['pair_id','budget_scope'],'SAME_K_FWD_MINUS_REV')
    contrast(primary[primary.operation=='Q3L_DONOR_LOSS'],primary[primary.operation=='Q3C_MATCHED_AMOUNT'],spec,'SELECTIVE_LOSS_MINUS_SAME_TOTAL_AMOUNT')
    for op in ['Q3_TRANSFER','Q3L_DONOR_LOSS','Q3G_RECIPIENT_GAIN','Q3C_MATCHED_AMOUNT','Q1_SOFT_AMOUNT','Q1I_INTEGER_AMOUNT']:
        z=primary[primary.operation==op];on=['slot','representation','role','row_index','patient_id','source_id','composition','actual_k','pair_id','direction','budget_scope','donor_key','recipient_key']
        contrast(z[z.background=='CT'],z[z.background=='T'],on,'CT_MINUS_T_'+op)
        on=[c for c in on if c!='representation']+['background']
        contrast(z[z.representation=='CLOSURE_FULL111'],z[z.representation=='TARGET_TOTAL111'],on,'FULL_MINUS_TOTAL_'+op)
    for slot in SLOTS:
        a=q[q.slot==slot]
        def arm(budget,src,dst):return a[(a.budget_scope==budget)&a.donor_key.str.endswith('|'+src)&a.recipient_key.str.endswith('|'+dst)]
        if slot in [25,28,29]:
            contrast(arm('S01_COMMON_C_ORIGIN','CCC','C0C'),arm('S01_COMMON_C_ORIGIN','CCC','CPC'),base+['budget_scope'],'S01_SAME_C_ORIGIN_C0_MINUS_CP')
            for origin,l,r in [('CCC','C0C','CPC'),('CPC','C0C','CCC'),('C0C','CPC','CCC')]:contrast(arm('S01_TRISTATE',origin,l),arm('S01_TRISTATE',origin,r),base+['budget_scope'],f'S01_TRI_{origin}_TO_{l}_MINUS_{r}')
        if slot in [25,28]:
            for direction in ['FWD','REV']:
                b='S02_COMMON_CLOSURE_'+direction
                def closure(c):return arm(b,'P'+c,'0'+c) if direction=='FWD' else arm(b,'0'+c,'P'+c)
                for l,r in [('CC','CP'),('CP','PP'),('CC','PP')]:contrast(closure(l),closure(r),base+['budget_scope'],f'S02_COMMON_{direction}_{l}_MINUS_{r}')
            for qi,(A,B,C,D) in enumerate([('PCC','PCP','0CC','0CP'),('PCP','PPP','0CP','0PP')],1):
                budget=f'S02_SQUARE{qi}';keys=base+['budget_scope'];arms=[arm(budget,A,C),arm(budget,B,D),arm(budget,A,B),arm(budget,C,D)]
                wide=None
                for name,part in zip(['AC','BD','AB','CD'],arms):
                    cols=keys+['delta_eta','delta_risk730_pp','L_amount','L_allocation','within_training_range','state_hash'];part=part[cols].rename(columns={c:name+'_'+c for c in cols if c not in keys});wide=part if wide is None else wide.merge(part,on=keys,validate='one_to_one')
                if len(wide):
                    out=wide[keys].copy();out['contrast']=f'S02_SQUARE{qi}_CONTEXT';out['delta_eta']=wide.AC_delta_eta-wide.BD_delta_eta;out['context_eta_other_path']=wide.AB_delta_eta-wide.CD_delta_eta;out['context_eta_identity_error']=abs(out.delta_eta-out.context_eta_other_path);assert out.context_eta_identity_error.max()<=1e-10
                    out['delta_risk730_pp']=wide.AC_delta_risk730_pp-wide.BD_delta_risk730_pp;out['risk_other_path_pp']=wide.AB_delta_risk730_pp-wide.CD_delta_risk730_pp
                    for c in ['L_amount','L_allocation']:out[c]=wide['AC_'+c]-wide['BD_'+c]
                    out['within_training_range']=np.logical_and.reduce([wide[n+'_within_training_range'] for n in ['AC','BD','AB','CD']]);out['left_state_hash']=wide.AC_state_hash;out['right_state_hash']=wide.BD_state_hash
                    for c in wide:
                        if c not in keys:out[c]=wide[c]
                    paired.append(out)
    pp=pd.concat(paired,ignore_index=True)
    for c in ['model_identity','background','representation','pair_id','direction','budget_scope','donor_key','recipient_key']:
        if c not in pp:pp[c]=''
        pp[c]=pp[c].fillna('')
    save('paired_context_responses.parquet',pp)
    pc=[];pk=['slot','model_identity','background','representation','role','composition','contrast','pair_id','direction','budget_scope','donor_key','recipient_key']
    for key,g in pp.groupby(pk,sort=False,dropna=False):
        for subset,a in [('all_valid',g),('within_training_range',g[g.within_training_range])]:pc.append(dict(zip(pk,key),subset=subset,q=.5,nonestimable_reason='no common eligible states in training marginal ranges' if not len(a) else '',**stat(a)))
    save('context_evidence.tsv',pc)
    # Complementary transfer minus separate loss and gain: an algebraic diagnostic.
    t=primary[primary.operation=='Q3_TRANSFER'];l=primary[primary.operation=='Q3L_DONOR_LOSS'];g=primary[primary.operation=='Q3G_RECIPIENT_GAIN'];z=t[spec+['delta_eta','within_training_range']].merge(l[spec+['delta_eta','within_training_range']],on=spec,suffixes=('_transfer','_loss'),validate='one_to_one').merge(g[spec+['delta_eta','within_training_range']],on=spec,validate='one_to_one')
    z['I_eta']=z.delta_eta_transfer-z.delta_eta_loss-z.delta_eta;z['interpretation']='shared-denominator representation algebra; not biological synergy';save('transfer_interaction_primary.parquet',z)
    # Three-state eta triangle identity on a common population and k; risk not additive.
    tri=q[q.budget_scope=='S01_TRISTATE'];tk=base+['budget_scope'];parts=[]
    for src,dst,name in [('CCC','CPC','CP'),('CPC','C0C','P0'),('CCC','C0C','C0')]:parts.append(tri[tri.donor_key.str.endswith('|'+src)&tri.recipient_key.str.endswith('|'+dst)][tk+['delta_eta','delta_risk730_pp']].rename(columns={'delta_eta':name+'_eta','delta_risk730_pp':name+'_risk_pp'}))
    tz=parts[0].merge(parts[1],on=tk,validate='one_to_one').merge(parts[2],on=tk,validate='one_to_one');tz['eta_chain_error']=abs(tz.CP_eta+tz.P0_eta-tz.C0_eta);assert tz.eta_chain_error.max()<=1e-10;tz['risk_nonadditive_residual_pp']=tz.CP_risk_pp+tz.P0_risk_pp-tz.C0_risk_pp;save('three_state_identity.parquet',tz)
    cross=[];ck=['background','representation','composition','operation','donor_key','recipient_key','direction','budget_scope']
    for key,g in primary[primary.role=='heldout'].groupby(ck,sort=False,dropna=False):
        if key[3]=='ZERO':continue
        info=dict(zip(ck,key));slots=[s for s in SLOTS if info['composition'] in CFG['selection']['target_compositions_by_slot'][str(s)]]
        for subset,a in [('all_valid',g),('within_training_range',g[g.within_training_range])]:cross.append(dict(**info,subset=subset,q=.5,selected_slots=json.dumps(slots),actual_estimable_slots=json.dumps(sorted(map(int,a.slot.unique()))),coverage_heldout_n=sum(len(ds['scopes'][s]['test']) for s in slots),unselected_folds='unmeasured; never filled with zero',**stat(a)))
    save('cross_fold_evidence.tsv',cross)
    src=primary.groupby(['slot','background','representation','role','composition','operation','donor_key','recipient_key','direction','budget_scope','source_id'],sort=False).agg(n_patients=('row_index','size'),mean_delta_eta=('delta_eta','mean'),median_delta_eta=('delta_eta','median'),mean_delta_risk730_pp=('delta_risk730_pp','mean'),mean_L_amount=('L_amount','mean'),mean_L_allocation=('L_allocation','mean'),n_in_range=('within_training_range','sum')).reset_index();src['q']=.5;save('per_source_evidence.tsv',src)
    # All requested doses, including failures to intervene; no repeated prediction or fitting.
    keys=['slot','model_identity','background','representation','role','composition','operation','pair_id','direction','budget_scope','donor_key','recipient_key'];cols=keys+['row_index','source_id','eligible','exact_q_aliases','delta_eta','delta_risk730_pp','L_amount','L_allocation','within_training_range','actual_k','actual_donor_fraction','actual_total_fraction'];partials=[]
    for file in ['patient_responses.parquet','training_patient_responses.parquet']:
        for batch in pq.ParquetFile(OUT/file).iter_batches(batch_size=150000,columns=cols):
            b=batch.to_pandas()
            for qval in [0.,.1,.25,.5,.75,1.]:
                pat=r'(?<![\d.])'+str(qval).replace('.',r'\.')+r'(?![\d.])';a=b[b.exact_q_aliases.str.contains(pat,regex=True)].copy();a['in_range_eligible']=a.within_training_range&a.eligible
                h=a.groupby(keys,sort=False,dropna=False).agg(n_planned=('row_index','size'),n_eligible=('eligible','sum'),eta_sum=('delta_eta','sum'),risk_sum=('delta_risk730_pp','sum'),amount_sum=('L_amount','sum'),allocation_sum=('L_allocation','sum'),n_in_range=('in_range_eligible','sum'),actual_k_min=('actual_k','min'),actual_k_max=('actual_k','max'),donor_fraction_min=('actual_donor_fraction','min'),donor_fraction_max=('actual_donor_fraction','max')).reset_index();h['q']=qval;partials.append(h)
        say('F4_DOSES_STREAMED',file=file)
    allp=pd.concat(partials,ignore_index=True);sums=['n_planned','n_eligible','eta_sum','risk_sum','amount_sum','allocation_sum','n_in_range'];agg={c:'sum' for c in sums};agg.update({c:'min' if c.endswith('_min') else 'max' for c in ['actual_k_min','actual_k_max','donor_fraction_min','donor_fraction_max']});d=allp.groupby(keys+['q'],sort=False,dropna=False).agg(agg).reset_index();den=d.n_eligible.replace(0,np.nan)
    for a,b in [('eta','delta_eta'),('risk','delta_risk730_pp'),('amount','L_amount'),('allocation','L_allocation')]:d['mean_'+b]=d[a+'_sum']/den
    d['n_not_intervenable']=d.n_planned-d.n_eligible;d['n_outside_or_undefined']=d.n_eligible-d.n_in_range;save('dose_range_audit.tsv',d);save('dose_response_summary.tsv',d)
    # Preserve the original estimands and old background/position evidence explicitly.
    original=frame(PILOT/'results/composition_evidence_by_slot.tsv');save('original_composition_evidence_reused.tsv',original)
    reused=frame(MEMBERS/'results/pair_evidence.tsv');reused=reused[(reused.composition.isin(['S01_S11_S14','S01_S14_S18']))&(reused.role=='heldout')&(reused.subset=='all_valid')];save('edge_position_and_background_reused.tsv',reused)
    comparison=[]
    for r in pd.DataFrame(amount).query("role=='heldout' and subset=='all_valid' and operation=='Q1_SOFT_AMOUNT'").itertuples():
        for op in ['footprint','reference_global_share','reference_coverage','reference_concentration','reference_joint']:
            h=original[(original.slot==r.slot)&(original.composition==r.composition)&(original.model==NAMES[r.background])&(original.operator==op)].iloc[0]
            comparison.append(dict(slot=r.slot,composition=r.composition,background=r.background,original_model='OLD9',original_operator=op,original_delta_eta=h.delta_eta,original_risk_pp=h.delta_risk730_pp,extended_model=r.representation,extended_operator=r.operation,extended_delta_eta=r.delta_eta_mean,extended_risk_pp=r.delta_risk730_pp_mean,scope='new registered repertoire includes prescribed open types; original operations and models differ; no exact decomposition'))
    save('original_vs_extended_evidence.tsv',comparison)
    js(OUT/'bootstrap_design.json',dict(seed=CFG['seeds']['bootstrap'],replicates=2000,frame='345 original patients and21 sources; common patient/source multiplicities for all operations, doses, CT/T and representations; each estimand uses its own eligible denominator',heldout_scope='3 originally selected folds185 people only; S02 only2 applicable folds132 people',training='separate repeated training scopes, never pooled as independent patients',uncertainty='conditional on frozen models and selected questions; no full retraining or selection uncertainty',risk_additive=False))
    js(OUT/'F4_ANALYSIS_COMPLETE.json',dict(completed_at=now(),pair_evidence_rows=len(pairrows),context_evidence_rows=len(pc),paired_patient_rows=len(pp),all_dose_rows=len(d),cross_fold_rows=len(cross),new_fits=0,new_predictions=0,bootstrap_replicates=2000));say('F4_ANALYSIS_COMPLETE',pairs=len(pairrows),context=len(pc))
if __name__=='__main__':main()
