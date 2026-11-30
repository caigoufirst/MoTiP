"""Complete marginal ranges on original frozen training rows; never used to select masks."""
from incremental import *
from frozen_forward import *

def model_id(key):return '%s/%s/slot%d'%(key[1],key[2],key[0])

def create_ranges(ds,ff):
    original=ff.original_features_all();ranges={};raws={};bones={};rows=[]
    for key,b in ds.bundles.items():
        identity=model_id(key);tr=b['training_rows']
        if 'original_raw' in b:raw=b['original_raw']
        else:
            if 'EXT16' not in raws:
                cfg=read(RUN/'protocol/C02_C03_CONFIG.json');bank=ff.bundle(cfg['data']['complete_combination_bank'])
                ix=np.searchsorted(bank['keys'],ds.keys16);assert np.array_equal(bank['keys'][ix],ds.keys16)
                n=bank['instances'][:,ix].toarray();orders=(ds.keys16>>np.uint64(60)).astype(int)-4
                raws['EXT16']=np.c_[np.log1p(n/ds.m['areas'][:,None]),np.sqrt(div(n,ds.m['opportunities'][:,orders]))]
            raw=raws['EXT16']
        components=[dict(component='AP_registered_raw',lo=raw[tr].min(0),hi=raw[tr].max(0),
            consumed=np.isin(np.arange(raw.shape[1]),b['state']['keep']),raw_training=raw)]
        if b['bone_path'] not in bones:bones[b['bone_path']]=ff.forward_bone(b['bone_path'],original,np.arange(345))
        for i,p in enumerate(bones[b['bone_path']]['parts']):
            z=p['standardized'];components.append(dict(component=p['bank']+'_standardized',lo=z[tr].min(0),hi=z[tr].max(0),consumed=np.ones(z.shape[1],bool)))
        ranges[identity]=components
        for comp in components:
            for j in range(len(comp['lo'])):rows.append(dict(model_identity=identity,slot=key[0],background=key[1],representation=key[2],component=comp['component'],coordinate_index=j,training_min=comp['lo'][j],training_max=comp['hi'][j],retained_model_coordinate=bool(comp['consumed'][j]),training_patients=len(tr)))
    save('frozen_training_input_ranges.parquet',rows)
    dump(RUN/'inputs/frozen_input_ranges.pkl',ranges)
    say('FROZEN_INPUT_RANGES_CREATED',models=len(ranges),coordinate_records=len(rows),new_fits=0)
    return ranges

def vectors(p):return [np.asarray(p['raw']).ravel()]+[np.asarray(a['standardized']).ravel() for a in p['bone']['parts']]

def audit(identity,p0,p1,ranges,mid,patient):
    rows=[];summary=[]
    for desc,a,b in zip(ranges[identity],vectors(p0),vectors(p1)):
        lo,hi,consumed=desc['lo'],desc['hi'],desc['consumed'];assert len(a)==len(lo)==len(b)
        below0=np.maximum(lo-a,0);above0=np.maximum(a-hi,0);mag0=np.maximum(below0,above0)
        below1=np.maximum(lo-b,0);above1=np.maximum(b-hi,0);mag1=np.maximum(below1,above1)
        out0=(mag0>1e-12);out1=(mag1>1e-12);changed=a!=b
        # Sparse representation is exhaustive for all changed or ever-outside coordinates.
        # All remaining coordinates are proven unchanged and inside; baseline vectors and ranges are saved.
        for j in np.flatnonzero(changed|out0|out1):
            rows.append(dict(mask_id=mid,patient_id=patient,model_identity=identity,component=desc['component'],coordinate_index=int(j),
                before=float(a[j]),after=float(b[j]),training_min=float(lo[j]),training_max=float(hi[j]),
                before_outside=bool(out0[j]),after_outside=bool(out1[j]),newly_outside=bool(out1[j] and not out0[j]),
                preexisting_outside=bool(out0[j]),unchanged_preexisting_outside=bool(out0[j] and not changed[j]),
                before_exceedance=float(mag0[j]),after_exceedance=float(mag1[j]),changed=bool(changed[j]),retained_model_coordinate=bool(consumed[j])))
        summary.append(dict(component=desc['component'],dimensions=len(a),consumed_dimensions=int(consumed.sum()),
            before_outside=int((out0&consumed).sum()),after_outside=int((out1&consumed).sum()),
            newly_outside=int((out1&~out0&consumed).sum()),preexisting_outside=int((out0&consumed).sum()),
            unchanged_preexisting_outside=int((out0&~changed&consumed).sum()),
            max_before_exceedance=float(mag0[consumed].max(initial=0)),max_after_exceedance=float(mag1[consumed].max(initial=0))))
    total=dict(mask_id=mid,patient_id=patient,model_identity=identity,
        before_any_outside=any(s['before_outside'] for s in summary),after_any_outside=any(s['after_outside'] for s in summary),
        newly_any_outside=any(s['newly_outside'] for s in summary),
        both_before_after_within_range=not any(s['before_outside'] or s['after_outside'] for s in summary),
        before_outside_coordinates=sum(s['before_outside'] for s in summary),after_outside_coordinates=sum(s['after_outside'] for s in summary),
        newly_outside_coordinates=sum(s['newly_outside'] for s in summary),
        unchanged_preexisting_outside_coordinates=sum(s['unchanged_preexisting_outside'] for s in summary),
        full_input_dimensions=sum(s['consumed_dimensions'] for s in summary),
        max_before_exceedance=max(s['max_before_exceedance'] for s in summary),max_after_exceedance=max(s['max_after_exceedance'] for s in summary),
        blocks=json.dumps(summary,separators=(',',':')),range_type='marginal_not_joint_support')
    return rows,total
