#!/usr/bin/env python3
"""Independent raw-input prediction audit for all saved engineering forwards."""
from local_method.runtime import *
single_threads()
import pickle
import numpy as np
from local_method.independent_forward import evaluate


def main():
    cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpus[21] if len(cpus)>21 else cpus[-1]});os.nice(10)
    source=read(WORK/'audit/COMPLETE_FORWARD_VALIDATION.json');assert source['passed']
    with Path(source['synthetic_models']['path']).open('rb') as h:models=pickle.load(h)
    checks=[];maximum=dict(eta=0.,risk=0.,raw=0.,survival=0.)
    for kind,model in models.items():
        for receipt in sorted((WORK/'results/forwards'/model['model_id']).glob('*/*/COMPLETE.json')):
            r=read(receipt)
            if not reusable(receipt,r['input']):raise ValueError('Engineering forward checksum failed')
            with (receipt.parent/'forward.pkl').open('rb') as h:p=pickle.load(h)
            sr=Path(p['state_receipt']['path']);root=sr.parent if sr.name=='STATE_COMPLETE.json' else sr.parent.parent
            summary=read(root/'measurement/measurements.json');q=evaluate(model,summary,dict(age=60.,male=0.,stage='II'))
            errors=dict(eta=abs(q['eta']-p['eta'][0]),risk=abs(q['risk730']-p['risk730'][0]),raw=float(abs(q['motif_raw']-p['motif_raw'][0]).max()),survival=float(abs(q['survival']-p['survival'][0]).max()))
            if errors['eta']>1e-9 or errors['risk']>1e-10 or errors['raw']>1e-9 or errors['survival']>1e-10:raise AssertionError(errors)
            for key,v in errors.items():maximum[key]=max(maximum[key],float(v))
            checks.append(dict(kind=kind,patient_id=p['patient_id'],state_id=p['state_id'],passed=True))
    atomic_json(WORK/'audit/INDEPENDENT_FORWARD_VALIDATION.json',dict(at=now(),passed=True,checks=checks,max_error=maximum,validator=artifact(__file__),code=artifact(WORK/'code/local_method/independent_forward.py'),
                production_forward_or_feature_transform_called=False,formal_COAD_models=False,existing_fixed_image_patients=3))
    log('independent_forward_validation_passed',forwards=len(checks),max_error=maximum)


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/INDEPENDENT_FORWARD_VALIDATION.json',dict(at=now(),passed=False,error=repr(ex)));raise
