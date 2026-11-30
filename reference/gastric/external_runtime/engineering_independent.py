"""Fixed first-anchor independent measurement fixture before evaluation execution."""
from common import *
from engine import initialize_frozen_audit,Source,feature_hash,graph_state_persist
from independent_measure import inspect_state
from independent_forward import predict_single
import gc

def main():
    ds,ff=initialize_frozen_audit();cases=frame(OUT/'actual_cases.tsv')
    rec=next(cases[cases.anchor_v119].sort_values('selection_rank').itertuples());patient=rec.patient_id
    src=Source(ds,rec);src.primitives();zero=src.rebuild(src.states.copy(),'independent_engineering_original_fixture')
    assert zero.input_hash==read(src.cache/'zero/identity.json')['input_hash']
    dest=RUN/'datasets/engineering_independent_zero'/patient;graph_state_persist(zero,dest)
    with np.load(src.cache/'source_array_identity.npz') as z:source={k:z[k].copy() for k in z.files}
    typemap=read(OUT/'RAW_TRIANGLE_KEY_MAP.json')['keys']
    baseline=inspect_state(ds,dest,source,src.frame,src.edges,src.stats,typemap)
    plan=read(RUN/'datasets/design'/(patient+'.json'))
    a=next(a for a in plan['aliases'] if a['arm']=='M19' and a['seed']==20261015 and a['q']==.025)
    folder=RUN/'datasets/states'/a['mask_id'];assert read(folder/'COMPLETE.json')['passed']
    # The first serial sentinel predates these additional audit metadata files.
    # Reconstruct only the saved node-order metadata from its already-persisted exact parent partition.
    if not (folder/'window_nodes.parquet').exists():
        with np.load(folder/'full_inputs.npz') as z:pp=z['patch_parent'].copy()
        pd.DataFrame([dict(window_ordinal=w,position=j,parent_id=int(p)) for w,patches in src.window_patches.items() for j,p in enumerate(np.unique(pp[patches]))]).to_parquet(folder/'window_nodes.parquet',index=False,compression='zstd')
        pd.DataFrame([dict(window_ordinal=w,**{k:int(row[k]) for k in ['i','j','x0','y0','x1','y1']},is_AP=w in src.ap_window_set,is_coarse=w<src.coarse_nw) for w,row in enumerate(src.windows)]).to_parquet(folder/'windows.parquet',index=False,compression='zstd')
    measured=inspect_state(ds,folder,source,src.frame,src.edges,src.stats,typemap)
    risk=frame(folder/'responses.tsv').set_index('model_identity');errors=[]
    for key,b in ds.bundles.items():
        name='%s/%s/slot25'%(key[1],key[2]);p=predict_single(ds,b,measured['features'],src.pi,typemap)
        error=max(abs(p['eta']-risk.loc[name,'edited_eta']),abs(p['risk730']-risk.loc[name,'edited_risk730']))
        assert error<=1e-10;errors.append(error)
    js(OUT/'ENGINE_INDEPENDENT_SAVED_STATE_FIXTURE.json',dict(passed=True,at=now(),patient_id=patient,mask_id=a['mask_id'],
        original_and_nonzero_support_loci_and_coarse_local_independently_recomputed=True,
        complete_2_3_node_enumeration_and_spatial_components=True,
        independent_induced_observations=baseline['independent_induced_observations']+measured['independent_induced_observations'],
        original_support_rows=baseline['independent_support_rows'],edited_support_rows=measured['independent_support_rows'],
        independent_AP_canonical_keys=baseline['independent_AP_canonical_keys']+measured['independent_AP_canonical_keys'],
        continuous_errors=measured['continuous_errors'],independent_model_forward_error=max(errors),
        nonzero_independent_audit_model_forwards=4,new_nonzero_masks=0,new_fits=0))
    say('ENGINE_INDEPENDENT_SAVED_STATE_PASS',patient=patient,mask_id=a['mask_id'])

if __name__=='__main__':main()
