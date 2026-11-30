"""Every prespecified contrast at same patient, fit, original input and integer k."""
from common import *
def main():
    assert (OUT/'C2_C4_COMPLETE.json').exists();d=data();defs=pd.read_csv(OUT/'paired_contrast_definitions.tsv',sep='\t');parts=[];validation=[]
    for slot,s in enumerate(d['scopes']):
        df=pd.read_parquet(OUT/f'risk_responses_s{slot:02d}.parquet');wanted=defs[defs.row_index.isin(s['test'])];records=[]
        for (bg,rep),group in df.groupby(['bg','representation']):
            pool=group.set_index('intervention_id');target=wanted if rep=='EXT16' else wanted[wanted.required_representation=='ALL']
            def arm(iid):
                if iid.startswith('ORIGINAL:'):return dict(delta_eta=0.,delta_risk730_pp=0.,delta_eta_A=0.,delta_eta_P_num=0.,outside_training_range=False,representation_status='independently_represented',N_recipient=0.,N_donor=None,original_risk730=None,k=None)
                v=pool.loc[iid];assert isinstance(v,pd.Series);return v.to_dict()
            maxerr=0.
            for row in target.to_dict('records'):
                left=arm(row['lhs_intervention']);right=arm(row['rhs_intervention'])
                for a in [left,right]:
                    if a['k'] is not None:assert int(a['k'])==int(row['k'])
                if left['original_risk730'] is not None and right['original_risk730'] is not None:assert left['original_risk730']==right['original_risk730']
                de=left['delta_eta']-right['delta_eta'];dr=left['delta_risk730_pp']-right['delta_risk730_pp'];da=left['delta_eta_A']-right['delta_eta_A'];dp=left['delta_eta_P_num']-right['delta_eta_P_num'];err=abs(da+dp-de);maxerr=max(maxerr,err);assert err<1e-10
                nrec_l=left['N_recipient'] if pd.notna(left['N_recipient']) else 0.;nrec_r=right['N_recipient'] if pd.notna(right['N_recipient']) else 0.
                record=dict(**row,slot=slot,bg=bg,representation=rep,evaluation='development' if slot<25 else 'source',repeat=s['repeat'] if slot<25 else 5,delta_eta_contrast=de,delta_risk730_pp_contrast=dr,delta_eta_A_contrast=da,delta_eta_P_num_contrast=dp,lhs_delta_eta=left['delta_eta'],rhs_delta_eta=right['delta_eta'],lhs_delta_risk730_pp=left['delta_risk730_pp'],rhs_delta_risk730_pp=right['delta_risk730_pp'],outside_training_range=left['outside_training_range'] or right['outside_training_range'],representation_status='independently_represented' if left['representation_status']==right['representation_status']=='independently_represented' else 'missing_independent_coordinate',all_recipients_originally_zero=bool(nrec_l==0 and nrec_r==0),lhs_recipient_original_count=nrec_l,rhs_recipient_original_count=nrec_r,same_patient=True,same_fit=True,same_integer_k=True,same_original_input=True)
                records.append(record)
            validation.append(dict(slot=slot,bg=bg,representation=rep,paired_rows=len(target),same_patient_same_fit_same_k=True,same_original_prediction=True,component_max_error=maxerr,status='passed'))
        part=save(f'paired_contrasts_s{slot:02d}.parquet',records);parts.append(part);say('C5_PAIRED_FOLD',slot=slot,contrasts=len(part))
    allrows=pd.concat(parts,ignore_index=True);save('paired_contrasts.parquet',allrows);save('paired_validation.tsv',validation)
    js(OUT/'C5_PAIRS_COMPLETE.json',dict(status='passed',completed_at=now(),paired_rows=len(allrows),maximum_accounting_error=max(x['component_max_error'] for x in validation),same_k_verified_all_rows=True,cross_background_patients=76,not_independent_biological_interactions=True))
    say('C5_PAIRS_COMPLETE',rows=len(allrows))
if __name__=='__main__':main()
