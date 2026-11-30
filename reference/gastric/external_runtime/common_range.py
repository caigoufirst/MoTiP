"""Patient denominators common to every input state in a locked comparison."""
from common import *

def main():
    ranges=frame(OUT/'ALL_RANGE_SUMMARIES.tsv');responses=frame(OUT/'OPT3_PATIENT_RESPONSES.tsv');fact=frame(OUT/'OPT4_PATIENT_RESPONSES.tsv');pair=frame(OUT/'OPT5_PAIRED_RESPONSES.tsv');rows=[]
    for (task,identity),d in responses.groupby(['task','model_identity']):
        for patient,u in d.groupby('patient_id'):
            u=u.set_index('version')
            for vs in [('V0','V05'),('V0','V10'),('V0','V05','V10')]:
                valid=all(u.loc[v,'status']=='completed' for v in vs)
                inside=valid and all(bool(u.loc[v,'both_before_after_within_range']) for v in vs)
                vals=[float(u.loc[v,'delta_eta']-u.loc['V0','delta_eta']) for v in vs if v!='V0'] if valid else []
                rows.append(dict(stage='OPT3',task=task,comparison='_'.join(vs),patient_id=patient,model_identity=identity,all_required_interventions_available=valid,all_required_inputs_within_frozen_range=inside,metric='mean_absolute_response_difference',eta_metric=float(np.mean(np.abs(vals))) if vals else None))
    for (patient,identity),d in fact.groupby(['patient_id','model_identity']):
        rr=ranges[(ranges.stage=='OPT4')&(ranges.patient_id==patient)&(ranges.model_identity==identity)];assert len(rr)==3
        rows.append(dict(stage='OPT4',task='PCC',comparison='PCC_0CC_PCP_0CP',patient_id=patient,model_identity=identity,all_required_interventions_available=True,all_required_inputs_within_frozen_range=bool(rr.both_before_after_within_range.all()),metric='I_eta',eta_metric=float(d.I_eta.iloc[0])))
    for r in pair.itertuples():
        rr=ranges[(ranges.stage=='OPT5')&(ranges.patient_id==r.patient_id)&(ranges.model_identity==r.model_identity)];assert len(rr)==2
        rows.append(dict(stage='OPT5',task='M19',comparison='original_oldM_Mpack',patient_id=r.patient_id,model_identity=r.model_identity,all_required_interventions_available=True,all_required_inputs_within_frozen_range=bool(rr.both_before_after_within_range.all()),metric='paired_delta_eta',eta_metric=float(r.paired_delta_eta)))
    d=save('COMMON_RANGE_MEMBERSHIP.tsv',rows);out=[]
    for key,g in d.groupby(['stage','task','comparison','model_identity','metric']):
        eligible=g[g.all_required_interventions_available];common=g[g.all_required_inputs_within_frozen_range]
        out.append(dict(zip(['stage','task','comparison','model_identity','metric'],key))|dict(preselected_patients=len(g),available_patients=len(eligible),common_range_patients=len(common),all_available_mean_eta=float(eligible.eta_metric.mean()) if len(eligible) else None,common_range_mean_eta=float(common.eta_metric.mean()) if len(common) else None,common_range_result='available' if len(common) else 'NA_empty_common_set',range_definition='all retained input coordinates within original corresponding training marginal min/max, tolerance 1e-12; marginal ranges do not establish joint distribution support'))
    save('COMMON_RANGE_SUMMARY.tsv',out);say('COMMON_RANGE_COMPLETE',comparisons=len(out),new_states=0,new_model_calls=0)

if __name__=='__main__':main()
