"""Complete coarse measurements and training-only array schema binding."""
from .runtime import *
single_threads()
import numpy as np
import pandas as pd
from . import full_measurement as fm
from .geometry import ParentSupport
from .backbone_fit import ScopeData
from .closure_core import canonical
from .motif_core import decode_type
from .motif_fit import closure_keys


def coarse_only(task,window_directory,destination):
    """Same numerical units/atom receipts as full measurement; AP is deferred.

Deep CT generator scopes have no AP input. Omitting that unused computation
does not omit any predictor coordinate. Full panel scopes extend these exact
atoms/loci using fm.measure and get a separate full completion receipt.
"""
    source=Path(window_directory);out=writable(destination);out.mkdir(parents=True,exist_ok=True)
    r=read(source/'COMPLETE.json')
    if not reusable(source/'COMPLETE.json',r['input']):raise ValueError('Invalid complete windows')
    cps=sorted((source/'chunks').glob('*.json'))
    for cp in cps:
        r=read(cp)
        if not reusable(cp,r['input']):raise ValueError('Invalid complete graph chunk')
    identity=dict(window_receipt_sha256=sha(source/'COMPLETE.json'),parent_receipt_sha256=sha(Path(task['parent_region_dir'])/'COMPLETE.json'),
                  window_chunks_sha256=object_sha([artifact(p) for p in cps]),adapter_sha256=sha(fm.__file__),
                  native_kernel_sha256=sha(Path(fm.__file__).with_name('native')/'graph_kernel.so'))
    own=dict(measurement=identity,binding_sha256=sha(__file__));rp=out/'COARSE_COMPLETE.json'
    if reusable(rp,own):return read(out/'coarse_measurements.json')
    if rp.exists():raise ValueError('Committed coarse measurement changed')
    support=ParentSupport(task);ap=out/'atoms.parquet';ar=out/'atoms.json'
    if not reusable(ar,identity):
        if ar.exists():raise ValueError('Invalid committed atoms')
        atoms=fm.support_atoms(support);atoms.to_parquet(ap,index=False)
        atomic_json(ar,dict(passed=True,input=identity,artifacts=[artifact(ap)],producer_sha256=sha(__file__),at=now()))
    atoms=pd.read_parquet(ap);windows=pd.read_parquet(Path(task['parent_region_dir'])/'windows.parquet').to_dict('records')
    # Relation overrides cannot escape into the raster fallback of fm.measure.
    coords={(w['i'],w['j']) for w in windows}
    if any((int(i)*2,int(j)*2) not in coords for i,j in set(zip(atoms.cell_i//2,atoms.cell_j//2))):
        raise ValueError('AP cell missing from complete saved graph grid')
    lp=out/'loci.parquet';lr=out/'loci.json'
    if not reusable(lr,identity):
        if lr.exists():raise ValueError('Invalid committed loci')
        obs=np.load(source/'observations.npy',mmap_mode='r');loci=fm.locus_footprints(obs,windows,atoms)
        pd.DataFrame(loci,columns=['locus_id','a','b','c','view','relation_code','type_numeric','window_ordinals','footprint_area_px','x_moment2','y_moment2','atom_ids']).to_parquet(lp,index=False)
        atomic_json(lr,dict(passed=True,input=identity,artifacts=[artifact(lp)],producer_sha256=sha(__file__),at=now()))
    loci=pd.read_parquet(lp).to_dict('records');m=fm.coarse_summary(loci,support.states)
    m.update(total_support_pixels=int(atoms.area_px.sum()),area_mm2=int(atoms.area_px.sum())*.25/1e6)
    sp=out/'coarse_measurements.json';atomic_json(sp,m)
    atomic_json(rp,dict(passed=True,input=own,artifacts=[artifact(p) for p in [ar,ap,lr,lp,sp]],
                        AP_not_a_coarse_backbone_input=True,full_AP_measurement_complete=False,at=now()))
    return clean(m)


def bind_coarse(patient_ids,patients,y,summaries,tr,dictionary_id,measurement_ids,*,purpose='formal_training',schema=None):
    tr=np.asarray(tr,int)
    keys=tuple(sorted({tuple(k) for i in tr for k in summaries[int(i)]['coarse_keys']})) if schema is None else tuple(map(tuple,schema))
    mapping={k:j for j,k in enumerate(keys)};n=len(patient_ids);k=len(keys)
    arrays={name:np.zeros((n,k),float) for name in ['coarse_counts','area_counts','coverage','concentration']}
    roots={name:np.empty((n,180),float) for name in ['area_totals','valid_fraction','root_empty']}
    for i,m in enumerate(summaries):
        source_keys=list(map(tuple,m['coarse_keys']))
        if len(set(source_keys))!=len(source_keys):raise ValueError('Duplicate complete measured coarse family')
        for name in arrays:
            if len(m[name])!=len(source_keys):raise ValueError('Incomplete measured family vector')
        for j,key in enumerate(source_keys):
            if key in mapping:
                for name in arrays:arrays[name][i,mapping[key]]=m[name][j]
        for name in roots:roots[name][i]=m[name]
    return ScopeData(patient_ids=tuple(patient_ids),patients=patients,y=y,coarse_keys=keys,coarse=arrays.pop('coarse_counts'),
                     **arrays,**roots,dictionary_training_patient_ids=tuple(patient_ids[int(i)] for i in tr),dictionary_id=dictionary_id,
                     measurement_ids=tuple(measurement_ids),purpose=purpose)


def motif_arrays(summaries,exact_keys,compositions):
    area=np.array([m['area_mm2'] for m in summaries]);opportunities=np.array([m['opportunities'] for m in summaries],np.int64)
    exact=np.array([[m['AP_all_counts'].get(str(int(k)),m['AP_all_counts'].get(int(k),0)) for k in exact_keys] for m in summaries],np.int64).reshape(len(summaries),len(exact_keys))
    triangle={tuple(c):np.zeros((len(summaries),len(closure_keys(c))),np.int64) for c in compositions}
    positions={c:{key:j for j,key in enumerate(closure_keys(c))} for c in triangle}
    for i,m in enumerate(summaries):
        for token,count in m['type_counts'].items():
            view,states,edges=decode_type(int(token))
            if view!='U' or len(states)!=3:continue
            comp=tuple(sorted(states))
            if comp in triangle:
                key=canonical(states,edges)
                if key not in positions[comp]:raise ValueError('Observed connected triangle outside registered closure')
                triangle[comp][i,positions[comp][key]]+=int(count)
    return dict(exact_counts=exact,exact_keys=list(map(int,exact_keys)),opportunities=opportunities,area=area,triangle_counts=triangle)
