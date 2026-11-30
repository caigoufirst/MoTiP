"""Frozen explicit-manifest inference entrypoint. No historical-ID lookup."""
from portable import *
from execute_support import persist,predict,build
import portable

def main():
    manifest=read(sys.argv[1]);required=['patient_id','wsi_id','feature_path','support_path','contacts_path','geometry_path','geometry_sha256','clinical','windows','coarse_nw','ap_window_ordinals','physical_support','MPP','asset_version']
    assert all(k in manifest for k in required);assert manifest['MPP']==.5;assert not manifest.get('historical_lookup_fallback',False)
    assert set(manifest['clinical'])>={'age','male','stage'}
    assert manifest.get('feature_mapping_path') or manifest.get('assignment_path')
    portable.ACTIVE_INPUT_GUARD=manifest
    try:
        src=source_from_manifest(manifest,True);g=build('EXPLICIT_INFERENCE','original',src,src.states.copy(),'explicit_baseline');ff=fast_forward_install(FrozenForward(src.ds));pred=predict('EXPLICIT_INFERENCE','original',src.patient,'explicit_baseline',src.ds,ff,g,['EXT16','CLOSURE_FULL111']);folder=RUN/'datasets/explicit_predictions'/src.patient;persist(g,folder,pred);js(folder/'READ_LOG.json',portable.ACCESS_LOG)
    finally:portable.ACTIVE_INPUT_GUARD=None

if __name__=='__main__':main()
