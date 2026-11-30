"""Reuse existing V1.10 predictions only: matched edge-position comparisons."""
from f4_evidence import Stats
from representation import *
import pyarrow.parquet as pq

def main():
    ds=dataset();stat=Stats(ds);path=track(MEMBERS/'results/primary_responses.parquet');cols=['slot','model_identity','background','representation','role','row_index','patient_id','source_id','composition','operation','donor_key','recipient_key','direction','budget_scope','actual_k','delta_eta','delta_risk730_pp','L_amount','L_allocation','state_hash','within_training_range']
    z=pq.read_table(path,filters=[('composition','=','S01_S11_S14'),('representation','=','TRI_COMPOSITION110'),('operation','=','Q3_TRANSFER'),('direction','=','FWD'),('budget_scope','=','own_donor')],columns=cols).to_pandas();z=z[z.donor_key.str.endswith('|CCC')];out=[];evidence=[];on=['slot','model_identity','background','representation','role','row_index','patient_id','source_id','composition','actual_k']
    for l,r in [('CCP','CPC'),('CCP','PCC'),('CPC','PCC')]:
        a=z[z.recipient_key.str.endswith('|'+l)];b=z[z.recipient_key.str.endswith('|'+r)];m=a.merge(b,on=on,suffixes=('_l','_r'),validate='one_to_one');p=m[on].copy();p['contrast']=l+'_MINUS_'+r+'_SAME_ONE_P_EDGE_COUNT';p['recipient_left']=l;p['recipient_right']=r
        for col in ['delta_eta','delta_risk730_pp','L_amount','L_allocation']:p[col]=m[col+'_l']-m[col+'_r']
        p['within_training_range']=m.within_training_range_l&m.within_training_range_r;p['left_state_hash']=m.state_hash_l;p['right_state_hash']=m.state_hash_r;p['reused_prediction_source']=str(path);p['new_predictions']=0;out.append(p)
    pp=pd.concat(out,ignore_index=True);save('edge_position_reused_paired.parquet',pp)
    for key,g in pp.groupby(['slot','background','role','contrast'],sort=False):
        for subset,a in [('all_valid',g),('within_training_range',g[g.within_training_range])]:evidence.append(dict(zip(['slot','background','role','contrast'],key),subset=subset,q=.5,model='TRI_COMPOSITION110 original closed-only',origin='reuse original predictions, same CCC donor and k; compare recipients with one P at different named edges',**stat(a)))
    save('edge_position_reused_evidence.tsv',evidence)
    js(OUT/'reused_position_provenance.json',dict(completed_at=now(),source=str(path),sha256=sha(path),original_freeze_sha256=sha(track(MEMBERS/'results/MODEL_FREEZE.json')),new_fits=0,new_predictions=0,models_unchanged=True,composition='S01_S11_S14',slots=[27,29]))
if __name__=='__main__':main()
