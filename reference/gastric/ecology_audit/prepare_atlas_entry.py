"""Image-only full-development descriptive dictionary; never an OOF training scope."""
from runtime import *
pin(32);protect()
from representations import Store,np

def main():
    binding=read(ROOT/'protocol/training_source_binding.json')
    for path,value in binding['sources'].items():assert sha(path)==value
    manifest=read(ROOT/'features/raw_measurement_manifest.json')
    patients=manifest['patients'];assert len(patients)==345 and manifest['status']=='complete'
    original=read(ROOT/'inputs/scope_index.json')['outer']
    assert all(len(q['train'])<len(patients) for q in original)
    store=Store(patients);tr=np.arange(len(patients));scope=store.scope(tr)
    write(ROOT/'protocol/atlas_preparation.json',dict(scope=scope,patients=patients,
        label='atlas_descriptive_full_development',prediction_use=False,
        outcome_access=False,scientific_rules_frozen_before_preparation=True,
        core=32,pid=os.getpid(),started=time.time()))
    store.module(tr,'ROLE_MT');value=store.cache[scope,'ROLE_MT'];eco=store.ecotype(tr,value,scope)
    for path,value in binding['sources'].items():assert sha(path)==value
    write(ROOT/'results/atlas_representation_preparation.json',dict(status='complete',scope=scope,
        label='atlas_descriptive_full_development',prediction_use=False,outcome_access=False,
        patients=len(patients),ecotype_count=eco['k'],PT4_started=False))
    print('ATLAS_IMAGE_DICTIONARY_READY',scope,eco['k'],flush=True)

if __name__=='__main__':main()
