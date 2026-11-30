"""I0 descriptive patient-first summaries; preserve complete-seed paired arms."""
from common import *

def main():
    d=frame(OUT/'support_contribution_summary.tsv')
    keys=['slot','model_identity','background','representation','operation_id','experiment','arm','k','support_category']
    for extra,name in [(['source_id'],'source'),([], 'model')]:
        rows=[]
        for key,g in d.groupby(keys+extra,dropna=False,sort=True):
            row=dict(zip(keys+extra,key));row.update(n_patients=g.patient_id.nunique(),n_sources=g.source_id.nunique(),
                mean_patient_signed_delta_eta=float(g.signed_delta_eta.mean()),median_patient_signed_delta_eta=float(g.signed_delta_eta.median()),
                mean_patient_absolute_delta_eta=float(g.absolute_delta_eta.mean()),median_patient_absolute_share=float(g.absolute_share.median()),
                mean_patient_coordinate_count=float(g.coordinate_count.mean()),unit='patient_after_seed_average',analysis='original_all_states')
            rows.append(row)
        save('support_contribution_'+name+'_summary.tsv',rows)
    r=frame(OUT/'support_no_new_outside_patient_responses.tsv');pairkeys=['patient_id','source_id','slot','operation_id','background','representation','model_identity','experiment','k']
    m=r[r.experiment.isin(['R0','R1'])&r.arm.eq('M')];l=r[r.experiment.isin(['R0','R1'])&r.arm.eq('L')]
    p=m.merge(l,on=pairkeys,suffixes=('_M','_L'),validate='one_to_one');paired=p[pairkeys].copy()
    for metric in ['delta_eta','delta_risk730_pp']:paired[metric]=p[metric+'_M']-p[metric+'_L']
    paired['arm']='M_minus_L';paired['supplemental_eligible']=p.supplemental_eligible_M&p.supplemental_eligible_L
    paired['all_required_seeds']=p.all_required_seeds_M&p.all_required_seeds_L
    paired['no_new_outside']=p.no_new_outside_M&p.no_new_outside_L
    save('support_no_new_outside_paired_responses.tsv',paired)
    allr=pd.concat([r,paired],ignore_index=True);keys=['slot','operation_id','background','representation','model_identity','experiment','arm','k'];rows=[]
    for key,g in allr.groupby(keys,dropna=False,sort=True):
        meta=dict(zip(keys,key))
        for analysis,subset in [('original_all_states',g),('no_new_outside_all_seeds_both_arms',g[g.supplemental_eligible])]:
            rows.append(dict(meta,analysis=analysis,n_patients=subset.patient_id.nunique(),n_sources=subset.source_id.nunique(),original_patients=g.patient_id.nunique(),
                mean_delta_eta=float(subset.delta_eta.mean()) if len(subset) else np.nan,median_delta_eta=float(subset.delta_eta.median()) if len(subset) else np.nan,
                mean_delta_risk730_pp=float(subset.delta_risk730_pp.mean()) if len(subset) else np.nan,median_delta_risk730_pp=float(subset.delta_risk730_pp.median()) if len(subset) else np.nan,
                complete_input_inside_claim=False,unit='patient_after_seed_average'))
    save('support_response_sensitivity_summary.tsv',rows)
    say('I0_DESCRIPTIVE_SUMMARIES_COMPLETE',paired_patient_groups=len(paired))

if __name__=='__main__':main()
