"""Original-only OPT1 input-contract check; no model or edited-state call."""
import portable
from portable import *

if __name__=='__main__':
    rows=[]
    for case in read(RUN/'locks/OPT1_ENGINEERING_LOCK.json')['cases']:
        m=read(case['manifest']);a=frame(m['assignment_path']);folder=RUN/'datasets/explicit_inputs_direct'/case['patient_id'];folder.mkdir(parents=True,exist_ok=True)
        # Keep only raw feature row and physical patch ID; no cached assignment oracle.
        a[['patch_id','feature_row']].to_parquet(folder/'feature_mapping.parquet',index=False);reference=m.pop('assignment_path');m['feature_mapping_path']=str(folder/'feature_mapping.parquet');m['patient_id']='DIRECT_ALIAS_'+case['patient_id'];m['wsi_id']='DIRECT_ALIAS_'+case['wsi_id'];js(folder/'manifest.json',m)
        portable.ACTIVE_INPUT_GUARD=m
        try:d,labels,runner=assign_features(m)
        finally:portable.ACTIVE_INPUT_GUARD=None
        support=frame(m['support_path']);expected=a.set_index('patch_id').loc[support.patch_id]
        assert np.array_equal(labels,expected.probe_state) and np.array_equal(runner,expected.runner_up_state)
        np.savez_compressed(folder/'recomputed_assignment.npz',labels=labels,runner_up=runner,patch_ids=support.patch_id.to_numpy(str))
        rows.append(dict(patient_id=case['patient_id'],direct_alias=m['patient_id'],patches=len(labels),labels_exact=True,runner_up_exact=True,reference_assignment_consumed_by_inference=False,model_calls=0,nonoriginal_states=0,manifest_sha256=sha(folder/'manifest.json')))
    save('OPT1_DIRECT_MAPPING_CHECK.tsv',rows);js(OUT/'OPT1_DIRECT_MAPPING_COMPLETE.json',dict(at=now(),passed=True,cases=len(rows),original_only=True,nonoriginal_states=0,model_calls=0,assignment_oracle_not_required=True));js(RUN/'logs/DIRECT_MAPPING_READ_LOG.json',portable.ACCESS_LOG)
