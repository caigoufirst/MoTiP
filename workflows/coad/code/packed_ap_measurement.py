"""Lossless AP window bundles; original enumeration and numeric definitions.

Every key, mask, parent ID and relation matrix remains available. One atomic
checkpoint holds at most 32 windows instead of synchronizing two files per
window. Existing complete measurements and partial legacy windows are reused.
"""
from local_method.runtime import *
single_threads()
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
from local_method import full_measurement as fm

BUNDLE_WINDOWS=32


def save_bundle(path, values):
    cells=[];ko=[0];po=[0];mo=[0];keys=[];masks=[];parents=[];matrices=[]
    for i,j,k,m,p,r in values:
        k=np.asarray(k,np.uint64);m=np.asarray(m,np.uint64);p=np.asarray(p,np.int64);r=np.asarray(r,np.uint8)
        if k.shape!=m.shape or r.shape!=(len(p),len(p)):raise ValueError('Malformed AP bundle window')
        cells.append((i,j));keys.append(k);masks.append(m);parents.append(p);matrices.append(r.ravel())
        ko.append(ko[-1]+len(k));po.append(po[-1]+len(p));mo.append(mo[-1]+r.size)
    arrays=dict(cells=np.array(cells,np.int32).reshape(-1,2),key_offsets=np.array(ko,np.int64),
                parent_offsets=np.array(po,np.int64),matrix_offsets=np.array(mo,np.int64),
                keys=np.concatenate(keys),masks=np.concatenate(masks),parents=np.concatenate(parents),matrix=np.concatenate(matrices))
    path=Path(path);tmp=path.with_name(path.name+'.pending')
    with tmp.open('wb') as h:
        np.savez_compressed(h,**arrays);h.flush();os.fsync(h.fileno())
    os.replace(tmp,path)
    loaded=load_bundle(path)
    if len(loaded)!=len(values):raise AssertionError('AP bundle roundtrip window count changed')
    for a,b in zip(values,loaded):
        if a[:2]!=b[:2] or any(not np.array_equal(x,y) for x,y in zip(a[2:],b[2:])):
            raise AssertionError('AP bundle roundtrip changed an instance or graph')


def load_bundle(path):
    with np.load(path,allow_pickle=False) as z:a={k:z[k] for k in z.files}
    n=len(a['cells']);ko=a['key_offsets'];po=a['parent_offsets'];mo=a['matrix_offsets']
    for offsets,size in ((ko,len(a['keys'])),(po,len(a['parents'])),(mo,len(a['matrix']))):
        if offsets.shape!=(n+1,) or offsets[0]!=0 or offsets[-1]!=size or np.any(np.diff(offsets)<0):
            raise ValueError('Invalid AP bundle offsets')
    if len(a['masks'])!=len(a['keys']):raise ValueError('AP masks/keys mismatch')
    if len(set(map(tuple,a['cells'].tolist())))!=n:raise ValueError('Duplicate AP bundle cell')
    result=[]
    for u,(i,j) in enumerate(a['cells']):
        p=a['parents'][po[u]:po[u+1]]
        if mo[u+1]-mo[u]!=len(p)**2:raise ValueError('AP relation matrix size changed')
        result.append((int(i),int(j),a['keys'][ko[u]:ko[u+1]],a['masks'][ko[u]:ko[u+1]],p,
                       a['matrix'][mo[u]:mo[u+1]].reshape(len(p),len(p))))
    return result


def measure(task,window_directory,destination):
    room();source=Path(window_directory);out=writable(destination);out.mkdir(parents=True,exist_ok=True)
    original=read(source/'COMPLETE.json')
    if not reusable(source/'COMPLETE.json',original['input']):raise ValueError('Incomplete window enumeration')
    chunks=sorted((source/'chunks').glob('*.json'))
    for cp in chunks:
        r=read(cp)
        if not reusable(cp,r['input']):raise ValueError('Invalid graph chunk '+str(cp))
    identity=dict(window_receipt_sha256=sha(source/'COMPLETE.json'),parent_receipt_sha256=sha(Path(task['parent_region_dir'])/'COMPLETE.json'),
                  window_chunks_sha256=object_sha([artifact(p) for p in chunks]),adapter_sha256=sha(fm.__file__),
                  native_kernel_sha256=sha(Path(fm.__file__).with_name('native')/'graph_kernel.so'))
    rp=out/'COMPLETE.json'
    if reusable(rp,identity):return read(rp)
    if rp.exists():raise ValueError('Committed full measurement changed; preserve original')
    support=fm.ParentSupport(task)
    ap=out/'atoms.parquet';ar=out/'atoms.json'
    if not reusable(ar,identity):
        if ar.exists():raise ValueError('Invalid committed support atoms')
        atoms=fm.support_atoms(support);atoms.to_parquet(ap,index=False)
        atomic_json(ar,dict(passed=True,input=identity,artifacts=[artifact(ap)],at=now(),execution_producer=artifact(__file__)))
    atoms=pd.read_parquet(ap)
    windows=pd.read_parquet(Path(task['parent_region_dir'])/'windows.parquet').to_dict('records')
    lp=out/'loci.parquet';lr=out/'loci.json'
    if not reusable(lr,identity):
        if lr.exists():raise ValueError('Invalid committed coarse loci')
        obs=np.load(source/'observations.npy',mmap_mode='r')
        loci=fm.locus_footprints(obs,windows,atoms)
        pd.DataFrame(loci,columns=['locus_id','a','b','c','view','relation_code','type_numeric','window_ordinals',
                     'footprint_area_px','x_moment2','y_moment2','atom_ids']).to_parquet(lp,index=False)
        atomic_json(lr,dict(passed=True,input=identity,artifacts=[artifact(lp)],at=now(),execution_producer=artifact(__file__)))
    loci=pd.read_parquet(lp).to_dict('records');summary=fm.coarse_summary(loci,support.states)
    cells=sorted((int(i),int(j)) for i,j in set(zip(atoms.cell_i//2,atoms.cell_j//2)))
    coordinates={(int(w['i']),int(w['j'])):i for i,w in enumerate(windows)}
    needed={coordinates[(i*2,j*2)] for i,j in cells if (i*2,j*2) in coordinates}
    nodes=defaultdict(list);edges=defaultdict(list)
    for p in sorted((source/'chunks').glob('*_nodes.parquet')):
        frame=pd.read_parquet(p);frame=frame[frame.window.isin(needed)]
        for r in frame.itertuples(index=False):nodes[int(r.window)].append(int(r.parent))
    for p in sorted((source/'chunks').glob('*_edges.parquet')):
        frame=pd.read_parquet(p);frame=frame[frame.window.isin(needed)]
        for r in frame.itertuples(index=False):edges[int(r.window)].append(dict(a=int(r.a),b=int(r.b),relation=r.relation))
    kernel=fm.CompleteAPKernel();packed=out/'ap_bundles_v1';packed.mkdir(exist_ok=True)
    total=Counter();opportunities=np.zeros(3,np.int64);paths=[];index=[];legacy_count=0
    for start in range(0,len(cells),BUNDLE_WINDOWS):
        room();part=cells[start:start+BUNDLE_WINDOWS];stop=start+len(part);token=f'{start:08d}_{stop:08d}'
        br=packed/(token+'.json');bp=packed/(token+'.npz')
        bi=dict(measurement=identity,storage='lossless_AP_32_window_bundle_v1',start=start,stop=stop,cells=part,producer=artifact(__file__))
        if not reusable(br,bi):
            if br.exists():raise ValueError('Committed AP bundle changed')
            values=[];legacy=[]
            for i,j in part:
                old=out/'ap_windows'/f'i{i}_j{j}.json'
                if old.exists():
                    oi=dict(identity,AP_i=i,AP_j=j)
                    if not reusable(old,oi):raise ValueError('Existing legacy AP window changed')
                    path=old.with_suffix('.npz')
                    with np.load(path,allow_pickle=False) as z:k,m,p,r=[z[n] for n in ('keys','masks','parents','matrix')]
                    legacy.append(artifact(old));legacy_count+=1
                else:
                    wi=coordinates.get((2*i,2*j))
                    if wi is not None:
                        p=sorted(nodes[wi]);ee=edges[wi]
                        if not p:raise ValueError('AP support window missing nodes')
                    else:
                        box=(-224+i*896,-224+j*896,672+i*896,672+j*896)
                        pixels,_=support.read_window(box);g=fm.build_window(pixels,support.states,box)
                        if g['completeness']['status']!='complete':raise ValueError('Unknown AP pairs')
                        p=sorted(map(int,g['nodes']));ee=g['edges']
                    positions={v:q for q,v in enumerate(p)};r=np.zeros((len(p),len(p)),np.uint8)
                    for e in ee:
                        a,b=positions[int(e['a'])],positions[int(e['b'])];r[a,b]=r[b,a]='0CP'.index(e['relation'])
                    k,m=kernel.enumerate([support.states[v] for v in p],r);p=np.array(p,np.int64)
                values.append((i,j,k,m,p,r))
            save_bundle(bp,values)
            atomic_json(br,dict(passed=True,input=bi,artifacts=[artifact(bp)],at=now(),
                                reused_legacy_windows=legacy,instances=sum(len(v[2]) for v in values),all_instance_arrays_retained=True))
        values=load_bundle(bp)
        if [(v[0],v[1]) for v in values]!=part:raise ValueError('AP bundle cell order differs')
        for i,j,k,m,p,r in values:
            keys,counts=np.unique(k,return_counts=True);total.update({int(x):int(y) for x,y in zip(keys,counts)})
            opportunities+=np.array([int(((k>>np.uint64(60))==v).sum()) for v in (4,5,6)])
        paths.extend([br,bp]);index.append(dict(start=start,stop=stop,cells=part,receipt=artifact(br)))
    summary.update(AP_all_counts=dict(sorted(total.items())),opportunities=opportunities,
                   total_support_pixels=int(atoms.area_px.sum()),area_mm2=int(atoms.area_px.sum())*.25/1e6)
    sp=out/'measurements.json';atomic_json(sp,summary)
    idx=out/'AP_STORAGE_INDEX.json';atomic_json(idx,dict(passed=True,input=identity,storage='lossless_AP_32_window_bundle_v1',
                         producer=artifact(__file__),bundles=index,all_keys_masks_parents_matrices_retained=True,
                         preexisting_legacy_files_preserved=True))
    result=dict(passed=True,input=identity,artifacts=[artifact(p) for p in [ap,ar,lp,lr,sp,idx,*paths]],
                patient_id=task['patient_id'],state_identity=task['state_schema'],at=now(),coarse_loci=len(loci),
                coarse_windows=len(windows),AP_windows=len(cells),AP_instances=sum(total.values()),true_support_footprints=True,
                full_model_measurement_complete=False,scope='all coarse areas/local distributions and AP counts; full fitted-model input binding verified separately',
                execution_producer=artifact(__file__),storage='lossless_AP_32_window_bundle_v1')
    atomic_json(rp,result);return result
