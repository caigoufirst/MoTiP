"""Prespecified count states; each distinct input is predicted once per frozen fit."""
from common import *
from math import gcd
def build():
    d=data();c=d['counts'].astype(int);ops=pd.read_csv(RUN/'protocol/C02_C03_OPERATIONS.tsv',sep='\t');states={};rows=[];contrasts=[]
    def add(op,phase,pi,k,pairs,aliases,donor='',recipient='',budget_scope='own_donor',budget=None,requires='ALL'):
        pairs=sorted(pairs);changed=[(j,int(v)) for j,v in pairs if int(v)!=c[pi,j]]
        assert all(v>=0 for j,v in pairs)
        sid=f'p{pi}|'+(','.join(f'{j}:{v}' for j,v in changed) if changed else 'original')
        if sid not in states:states[sid]=dict(state_id=sid,row_index=pi,changed_counts_json=json.dumps(changed))
        if donor in TYPES:
            j=TYPES.index(donor);nd=int(c[pi,j]);nr=int(c[pi,TYPES.index(recipient)]) if recipient in TYPES else None
        else:nd=sum(int(c[pi,j]) for j,v in pairs);nr=None
        effective_budget=nd if budget is None else int(budget)
        iid=f'{op}:p{pi}:{budget_scope}:k{k}'
        total_before=sum(int(c[pi,j]) for j,v in pairs);total_after=sum(int(v) for j,v in pairs)
        if recipient in TYPES:assert total_before==total_after
        rows.append(dict(intervention_id=iid,state_id=sid,phase=phase,operation=op,row_index=pi,patient_id=d['patients'].patient_id.iloc[pi],source_id=d['patients'].source_id.iloc[pi],donor=donor,recipient=recipient,N_donor=nd,N_recipient=nr,k=int(k),budget=effective_budget,budget_scope=budget_scope,actual_donor_fraction=k/nd if nd else 0,actual_budget_fraction=k/effective_budget if effective_budget else 0,nominal_q_aliases=json.dumps(aliases),counts_before_json=json.dumps({TYPES[j]:int(c[pi,j]) for j,v in pairs}),counts_after_json=json.dumps({TYPES[j]:int(v) for j,v in pairs}),total_before=total_before,total_after=total_after,target_present=nd>0,status='editable_conditional_input' if nd else 'no_donor_not_negative_evidence',required_representation=requires,D=float(d['m']['areas'][pi]),O4=float(d['m']['opportunities'][pi,0]),non_target_inputs_frozen=True,physical_graph_feasibility='not_tested_L1_type_count_transfer'))
        return iid
    mapping={}
    for pi in range(345):
        for j,name in enumerate(TYPES):
            for k,aliases in dose_states(c[pi,j]):
                add('COUNT_'+name,'C2',pi,k,[(j,c[pi,j]-k)],aliases,donor=name,requires='ALL' if j<9 else 'EXT16')
        for a,b in [('C02','C03'),('C04','C01'),('C06','C05')]:
            ja,jb=TYPES.index(a),TYPES.index(b)
            for donor,rec in [(ja,jb),(jb,ja)]:
                name='PAIR02_03' if (donor,rec)==(1,2) else 'PAIR03_02' if (donor,rec)==(2,1) else f'PAIR_{TYPES[donor]}_{TYPES[rec]}'
                for k,aliases in dose_states(c[pi,donor]):
                    iid=add(name,'C2',pi,k,[(donor,c[pi,donor]-k),(rec,c[pi,rec]+k)],aliases,donor=TYPES[donor],recipient=TYPES[rec]);mapping[(pi,name,k,'own_donor')]=iid
            g=gcd(int(c[pi,ja]),int(c[pi,jb]));nd=int(c[pi,ja]+c[pi,jb])
            for j in range(g,-1,-1) if g else [0]:
                va=int(c[pi,ja]*j//g) if g else 0;vb=int(c[pi,jb]*j//g) if g else 0;q=1-j/g if g else 0;k=nd-va-vb
                assert va*c[pi,jb]==vb*c[pi,ja]
                add(f'JOINT_{a}_{b}','C2',pi,k,[(ja,va),(jb,vb)],[x for x in Q if abs(x-q)<1e-12],donor=a+'+'+b,budget_scope='exact_gcd_ratio',budget=nd)
        for row in ops[ops.family!='existing_pair'].itertuples():
            jd,jr=TYPES.index(row.source),TYPES.index(row.target)
            for k,aliases in dose_states(c[pi,jd]):
                iid=add(row.operation_id,'C3' if row.family=='primary' else 'C4',pi,k,[(jd,c[pi,jd]-k),(jr,c[pi,jr]+k)],aliases,donor=row.source,recipient=row.target,requires='EXT16');mapping[(pi,row.operation_id,k,'own_donor')]=iid
        # C5 own-donor three-state and positional comparisons.
        groups=[('C02_AD_three_states','C02',['ORIGINAL','PAIR02_03','EX02_AD']),('C03_AD_three_states','C03',['ORIGINAL','PAIR03_02','CP03_AD'])]
        groups +=[(f'C03_{edge}_three_states','C03',['ORIGINAL',f'CP03_{edge}',f'DEL03_{edge}']) for edge in ['AB','BC','CD']]
        groups +=[('C02_CP_positions','C02',['CP02_AB','CP02_BC','CP02_CD']),('C03_CP_positions','C03',['CP03_AB','CP03_BC','CP03_CD']),('C03_deletion_positions','C03',['DEL03_AB','DEL03_BC','DEL03_CD'])]
        from itertools import combinations
        for label,donor,arms in groups:
            jd=TYPES.index(donor)
            if c[pi,jd]==0:continue
            for k,aliases in dose_states(c[pi,jd]):
                for rhs,lhs in combinations(arms,2):
                    ia0=f'ORIGINAL:p{pi}' if lhs=='ORIGINAL' else mapping[(pi,lhs,k,'own_donor')]
                    ib0=f'ORIGINAL:p{pi}' if rhs=='ORIGINAL' else mapping[(pi,rhs,k,'own_donor')]
                    contrasts.append(dict(contrast_id=f'{label}:{lhs}-{rhs}:p{pi}:k{k}',family=label,lhs_operation=lhs,rhs_operation=rhs,lhs_intervention=ia0,rhs_intervention=ib0,row_index=pi,patient_id=d['patients'].patient_id.iloc[pi],source_id=d['patients'].source_id.iloc[pi],k=int(k),budget=int(c[pi,jd]),budget_scope='own_donor',nominal_q_aliases=json.dumps(aliases),required_representation='EXT16',donor=donor))
        if c[pi,1]>0 and c[pi,2]>0:
            budget=min(c[pi,1],c[pi,2])
            for k,aliases in dose_states(budget):
                for name in ['PAIR02_03','PAIR03_02','CP02_AB','CP02_BC','CP02_CD','CP03_AB','CP03_BC','CP03_CD']:
                    row=ops[ops.operation_id==name].iloc[0];jd,jr=TYPES.index(row.source),TYPES.index(row.target)
                    iid=add(name,'C5',pi,k,[(jd,c[pi,jd]-k),(jr,c[pi,jr]+k)],aliases,donor=row.source,recipient=row.target,budget_scope='common_N02_N03',budget=budget,requires='ALL' if name.startswith('PAIR') else 'EXT16');mapping[(pi,name,k,'common_N02_N03')]=iid
                for lhs,rhs in [('CP03_'+edge,'CP02_'+edge) for edge in ['AB','BC','CD']]+[('PAIR02_03','PAIR03_02')]:
                    contrasts.append(dict(contrast_id=f'cross_background:{lhs}-{rhs}:p{pi}:k{k}',family='cross_background_'+('CP' if lhs.startswith('CP') else 'existing_pair'),lhs_operation=lhs,rhs_operation=rhs,lhs_intervention=mapping[(pi,lhs,k,'common_N02_N03')],rhs_intervention=mapping[(pi,rhs,k,'common_N02_N03')],row_index=pi,patient_id=d['patients'].patient_id.iloc[pi],source_id=d['patients'].source_id.iloc[pi],k=int(k),budget=int(budget),budget_scope='common_N02_N03',nominal_q_aliases=json.dumps(aliases),required_representation='EXT16' if lhs.startswith('CP') else 'ALL',donor='C02_and_C03',actual_fraction_C02=k/c[pi,1],actual_fraction_C03=k/c[pi,2]))
    interventions=save('interventions.tsv',rows);st=save('input_states.parquet',list(states.values()));con=save('paired_contrast_definitions.tsv',contrasts)
    assert not interventions.intervention_id.duplicated().any() and not con.contrast_id.duplicated().any()
    js(RUN/'locks/INTERVENTION_LOCK.json',dict(locked_at=now(),input_states=len(st),labelled_interventions=len(interventions),paired_definitions=len(con),C3_primary_operations=7,C4_supplementary_operations=4,all_operations_independent_from_original=True,interventions_sha256=sha(OUT/'interventions.tsv'),paired_sha256=sha(OUT/'paired_contrast_definitions.tsv'),state_sha256=sha(OUT/'input_states.parquet'),selection_uses_B_responses=False))
    say('INTERVENTIONS_LOCKED',states=len(st),labels=len(interventions),contrasts=len(con))
if __name__=='__main__':build()
