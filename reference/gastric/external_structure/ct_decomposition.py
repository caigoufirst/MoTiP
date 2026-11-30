"""Direct CT tissue component from frozen linear maps, with no clinical input."""
from frozen_api import *
@lru_cache(maxsize=2)
def tissue_constant(identity):
    model=next(r for r in rows(RUN/'protocol/MODELS.tsv') if r['model_identity']==identity);b=load(model['path']);bone=load(b['bone_path']);f=bone['features']
    assert set(f['generators']) and len(f['generators'])==1 and len(bone['model'].coef_)==1
    gen=load(Path(bone['context'])/'generators'/(f['generators'][0]+'.pkl'));child=load(gen['full_model_path'])
    assert 'generators' not in child['features'] and set(child['features']['banks'])<=set(['area','area_local'])
    multiplier=float(np.asarray(bone['model'].coef_).ravel()[0]/gen['scale']);constant=multiplier*(logbaseline(child['baseline'])[-1]-gen['mean'])
    return float(constant)
def decompose(p,identity):
    tissue=tissue_constant(identity)+p['AP_increment']
    for part in p['bone']['parts']:tissue += float(np.asarray(part['standardized']).ravel()@np.asarray(part['standardized_coefficients']).ravel())*part['delta_multiplier']
    clinical=float(np.asarray(p['bone']['clinical_fixed']).ravel()[0]);err=abs(tissue+clinical-p['eta']);assert err<=1e-10,(identity,err)
    return dict(tissue_eta=float(tissue),clinical_offset=clinical,additive_reconstruction_error=err)
