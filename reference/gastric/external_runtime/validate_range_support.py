"""Independently recompute frozen marginal range flags from saved full vectors."""
from common import *

def main():
    bounds=frame(OUT/'frozen_training_input_ranges.parquet');checks=[]
    for p in sorted((RUN/'datasets').glob('OPT[345]/**/RANGE_SUMMARY.tsv')):
        table=frame(p)
        for r in table.itertuples():
            stem=r.model_identity.replace('/','_');before=load(p.parent/('reference_prediction_'+stem+'.pkl'));after=load(p.parent/('prediction_'+stem+'.pkl'))
            old=[np.asarray(before['raw']).ravel()]+[np.asarray(part['standardized']).ravel() for part in before['bone']['parts']];new=[np.asarray(after['raw']).ravel()]+[np.asarray(part['standardized']).ravel() for part in after['bone']['parts']];bb=bounds[bounds.model_identity.eq(r.model_identity)];components=['AP_registered_raw']+[part['bank']+'_standardized' for part in before['bone']['parts']];n0=n1=nnew=unchanged=dimensions=0
            for name,a,b in zip(components,old,new):
                d=bb[bb.component.eq(name)].sort_values('coordinate_index');assert len(d)==len(a)==len(b);retained=d.retained_model_coordinate.to_numpy(bool);lo=d.training_min.to_numpy();hi=d.training_max.to_numpy();outside0=((a<lo-1e-12)|(a>hi+1e-12))&retained;outside1=((b<lo-1e-12)|(b>hi+1e-12))&retained;n0+=int(outside0.sum());n1+=int(outside1.sum());nnew+=int((outside1&~outside0).sum());unchanged+=int((outside0&(a==b)).sum());dimensions+=int(retained.sum())
            assert n0==r.before_outside_coordinates and n1==r.after_outside_coordinates and nnew==r.newly_outside_coordinates and unchanged==r.unchanged_preexisting_outside_coordinates and dimensions==r.full_input_dimensions
            assert bool(n0)==r.before_any_outside and bool(n1)==r.after_any_outside and bool(nnew)==r.newly_any_outside and (n0==n1==0)==r.both_before_after_within_range
            checks.append(dict(path=str(p.relative_to(RUN)),patient_id=r.patient_id,model_identity=r.model_identity,before_outside=n0,after_outside=n1,newly_outside=nnew,full_consumed_input_dimensions=dimensions,passed=True))
    assert len(checks)==len(frame(OUT/'ALL_RANGE_SUMMARIES.tsv'))
    js(RUN/'validation/INPUT_RANGE_AUDIT.json',dict(passed=True,full_vector_comparisons=len(checks),checks=checks,new_states=0,new_model_calls=0,bounds='results/frozen_training_input_ranges.parquet',bound_change_or_clipping=False));say('INDEPENDENT_INPUT_RANGE_AUDIT',comparisons=len(checks),passed=True)

if __name__=='__main__':main()
