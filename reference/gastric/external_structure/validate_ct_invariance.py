"""Z1 fixed engineering probes; 12 new validation calls, no patient risk claims."""
from frozen_api import *
from ct_decomposition import decompose,tissue_constant
def main():
    assert (RUN/'ANALYSIS_LOCK.json').exists();lock=read(RUN/'locks/PROBE_INPUT_LOCK.json');out=[];proof=[]
    for r in rows(RUN/'protocol/MODELS.tsv'):
        if not r['model_identity'].startswith('CT/'):continue
        b=load(r['path']);bone=load(b['bone_path']);genpath=Path(bone['context'])/'generators'/(bone['features']['generators'][0]+'.pkl');gen=load(genpath);child=load(gen['full_model_path'])
        tissue_constant(r['model_identity']);proof.append(dict(model_identity=r['model_identity'],frozen_model_sha256=sha(r['path']),CT_bone_sha256=sha(b['bone_path']),generator_sha256=sha(genpath),generator_child_sha256=sha(gen['full_model_path']),child_banks=child['features']['banks'],AP_uses_only_tissue_support_and_frozen_parameters=True,clinical_enters_additively_once=True,no_clinical_tissue_product=True,frozen_forward_source_sha256=sha(EXT/'code/frozen_forward.py')))
    for pair in lock['pairs']:
        per=[]
        for j,c in enumerate(lock['clinical_probes']):
            preds=[];parts=[]
            for state in ['before','after']:
                row=pair[state];assert sha(row['features_path'])==row['feature_file_sha256'];f=load(row['features_path']);assert feature_hash(f)==row['input_hash']
                ds=schema(c,row['total_support_pixels']);p=predict(ds,f,row['model_identity'],'validation','probe|'+pair['category']+'|'+str(j)+'|'+state);preds.append(p);parts.append(decompose(p,row['model_identity']))
            operation='G_C02_BC_CP' if pair['before']['model_identity'].split('/')[1]=='EXT16' else 'G_TRI_REGISTERED'
            b=ds.bundles[(25,'CT',pair['before']['model_identity'].split('/')[1])];blocks,_,error=attribution(ds,b,preds[0],preds[1],operation)
            delta=preds[1]['eta']-preds[0]['eta'];gdelta=parts[1]['tissue_eta']-parts[0]['tissue_eta'];assert abs(delta-gdelta)<=1e-10
            assert parts[0]['clinical_offset']==parts[1]['clinical_offset'] and blocks['clinical_fixed']==0
            per.append(dict(probe=c,delta_eta=delta,direct_tissue_delta=gdelta,risk_delta_pp=100*(preds[1]['risk730']-preds[0]['risk730']),full_block_sum=sum(blocks.values()),ledger_error=error,clinical_fixed_delta=parts[1]['clinical_offset']-parts[0]['clinical_offset']))
        assert abs(per[0]['delta_eta']-per[1]['delta_eta'])<=1e-10
        out.append(dict(category=pair['category'],patient_input_id=pair['before']['patient_id'],model_identity=pair['before']['model_identity'],probes_are_engineering_values=True,clinical_probe_results=per,eta_difference_between_probes=abs(per[0]['delta_eta']-per[1]['delta_eta']),passed=True))
    result=dict(at=now(),passed=True,evidence_identity='clinical_offset_invariant',source_semantics_confirmed=False,formula='eta_CT(x,c)=g_CT(x)+h_CT(c)+constant',structural_review=proof,probe_checks=out,new_validation_calls=12,inherited_validation_calls=16,risk_magnitude_not_invariant=True,tolerance=1e-10)
    js(RUN/'CLINICAL_OFFSET_INVARIANCE.json',result);stage('Z1','CT_clinical_offset_cancellation_verified',new_probe_calls=12,total_validation_used=28)
if __name__=='__main__':main()
