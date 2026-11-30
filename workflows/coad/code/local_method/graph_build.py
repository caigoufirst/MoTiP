"""New-run support, canonical parent and complete window adapters.

Parent and window algorithms follow tissue_full/inputs.py; pure units are
extracted in REFERENCE_PORT_MANIFEST. This module does not select candidates.
"""
from .runtime import *
single_threads()
import time
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
from .spatial import prepare_support,load_prepared
from .parent_core import parent_components
from .geometry import ParentSupport,build_window
from .motif_core import iter_numeric_window,_window_locus_components


def prepare(row):
    acq=WORK/'datasets/acquisition'/row['file_id']
    receipt=read(acq/'COMPLETE.json')
    if not reusable(acq/'COMPLETE.json',receipt['input']):raise ValueError('Incomplete acquisition')
    dest=WORK/'datasets/support'/row['file_id'];dest.mkdir(parents=True,exist_ok=True)
    identity=dict(acquisition_receipt_sha256=sha(acq/'COMPLETE.json'),adapter_sha256=sha(__file__),
                  support_source_sha256=sha(Path(__file__).with_name('spatial.py')))
    if not reusable(dest/'COMPLETE.json',identity):
        room();frame=pd.read_parquet(acq/'valid_patch_manifest.parquet')
        if frame.empty:raise ValueError('No qualified patches; support not estimable')
        prepared=prepare_support(acq,frame,dest)
        files=['valid_patch_support.parquet','actual_patch_contacts.parquet','actual_contact_segments.parquet',
               'patch_support_boundaries.parquet','support_preparation.json']
        atomic_json(dest/'COMPLETE.json',dict(passed=True,input=identity,artifacts=[artifact(dest/f) for f in files],
            patches=len(frame),contact_edges=len(prepared.contacts),at=now()))
    return load_prepared(dest)


def parents(row,labels,destination,representation_id):
    """Rebuild every parent from complete original support for this label state."""
    prepared=prepare(row);frame=prepared.frame.copy();labels=np.asarray(labels)
    if labels.shape!=(len(frame),) or not np.equal(labels,labels.astype(int)).all() or np.any((labels<0)|(labels>=20)):
        raise ValueError('Complete integer G20 patch label map required')
    out=writable(destination);out.mkdir(parents=True,exist_ok=True)
    identity=dict(support_receipt_sha256=sha(prepared.directory/'COMPLETE.json'),labels_sha256=array_sha(labels.astype(np.int8)),
        representation_id=representation_id,adapter_sha256=sha(__file__),parent_source_sha256=sha(Path(__file__).with_name('parent_core.py')))
    if reusable(out/'COMPLETE.json',identity):return read(out/'task.json')
    edges=prepared.contacts[['patch_a','patch_b']].to_numpy(np.int64)
    region,canonical=parent_components(frame.patch_id.to_numpy(),labels,edges)
    frame['patch_index']=np.arange(len(frame),dtype=np.int32)
    frame['region_id']=region;frame['final_global_state']=labels.astype(np.int8)
    regions=frame.groupby('region_id',sort=True).agg(final_global_state=('final_global_state','first'),
        effective_support_pixels=('effective_support_pixels','sum'),patch_count=('patch_id','size'),
        canonical_patch_id=('patch_id','min')).reset_index()
    if int(regions.effective_support_pixels.sum())!=int(frame.effective_support_pixels.sum()):raise AssertionError('Parent area conservation')
    bbox=[10**18,10**18,-1,-1]
    for r in frame.itertuples():
        yy,xx=np.nonzero(prepared.support.patch(int(r.global_grid_row),int(r.global_grid_column)))
        x=int(r.global_grid_column)*224;y=int(r.global_grid_row)*224
        bbox=[min(bbox[0],x+int(xx.min())),min(bbox[1],y+int(yy.min())),max(bbox[2],x+int(xx.max())+1),max(bbox[3],y+int(yy.max())+1)]
    xmin,ymin,xmax,ymax=bbox
    imin,imax=(xmin-672)//448+1,(xmax+223)//448;jmin,jmax=(ymin-672)//448+1,(ymax+223)//448
    windows=[dict(window_id=f'{row["patient_id"]}__i{i}_j{j}',i=i,j=j,x0_px=-224+448*i,y0_px=-224+448*j,
        x1_px=672+448*i,y1_px=672+448*j) for i in range(imin,imax+1) for j in range(jmin,jmax+1)]
    frame.to_parquet(out/'patch_region_mapping.parquet',index=False);regions.to_parquet(out/'regions.parquet',index=False)
    pd.DataFrame(windows).to_parquet(out/'windows.parquet',index=False)
    task=dict(task_id=object_sha(identity),patient_id=row['patient_id'],wsi_id=row['slide_id'],
        acquisition_dir=str(prepared.support.directory),parent_patch_mapping=str(out/'patch_region_mapping.parquet'),
        parent_region_dir=str(out),state_schema=representation_id,expected_parents=len(regions),
        expected_windows=len(windows),support_bbox_px=bbox)
    atomic_json(out/'task.json',task)
    atomic_json(out/'COMPLETE.json',dict(passed=True,input=identity,artifacts=[artifact(out/f) for f in
        ['patch_region_mapping.parquet','regions.parquet','windows.parquet','task.json']],at=now()))
    return task


def windows(task,destination,chunk_size=32):
    """Exact original geometry, all connected induced 2/3 node observations.

    Window observations and four-neighbor physical loci remain separate assets.
    This is the reference geometry path; performance changes require validation.
    """
    started=time.monotonic();room();out=writable(destination);out.mkdir(parents=True,exist_ok=True)
    source=Path(task['parent_region_dir']);support=ParentSupport(task)
    ww=pd.read_parquet(source/'windows.parquet').to_dict('records')
    identity=dict(parent_receipt_sha256=sha(source/'COMPLETE.json'),adapter_sha256=sha(__file__),
        geometry_sha256=sha(Path(__file__).with_name('geometry.py')),enumeration_sha256=sha(Path(__file__).with_name('motif_core.py')))
    if reusable(out/'COMPLETE.json',identity):return read(out/'COMPLETE.json')
    chunks=out/'chunks';chunks.mkdir(exist_ok=True);allpaths=[]
    for start in range(0,len(ww),chunk_size):
        room();stop=min(start+chunk_size,len(ww));cid=f'{start:08d}_{stop:08d}'
        rp=chunks/(cid+'.json');inp=dict(identity,start=start,stop=stop)
        if not reusable(rp,inp):
            observations=[];edges=[];nodes=[]
            for wi in range(start,stop):
                window=ww[wi];box=tuple(window[k] for k in ['x0_px','y0_px','x1_px','y1_px'])
                pixels,_=support.read_window(box);graph=build_window(pixels,support.states,box)
                if graph['completeness']['status']!='complete':raise ValueError('Incomplete geometry cannot mean absent edge')
                present={int(k):support.states[int(k)] for k in graph['nodes']}
                relations={(int(e['a']),int(e['b'])):e['relation'] for e in graph['edges']}
                for values in iter_numeric_window(present,relations,wi):observations.append(values)
                nodes.extend(dict(window=wi,parent=p,state=s,area_px=graph['nodes'][p]) for p,s in present.items())
                edges.extend(dict(window=wi,a=a,b=b,relation=v) for (a,b),v in relations.items())
            obs=np.concatenate(observations) if observations else np.empty((0,8),np.int64)
            op=chunks/(cid+'.npy');np.save(op,obs,allow_pickle=False)
            ep=chunks/(cid+'_edges.parquet');pd.DataFrame(edges,columns=['window','a','b','relation']).to_parquet(ep,index=False)
            npth=chunks/(cid+'_nodes.parquet');pd.DataFrame(nodes,columns=['window','parent','state','area_px']).to_parquet(npth,index=False)
            atomic_json(rp,dict(passed=True,input=inp,artifacts=[artifact(p) for p in [op,ep,npth]],at=now()))
        allpaths.append(chunks/(cid+'.npy'))
        log('window_progress',patient_id=task['patient_id'],done=stop,total=len(ww),seconds=time.monotonic()-started)
    values=[np.load(p,allow_pickle=False) for p in allpaths];obs=np.concatenate(values)
    if len(obs):
        ordered,labels,first,counts=_window_locus_components(obs,ww)
    else:ordered=obs;labels=np.empty(0,np.int32);first=np.empty(0,np.int64);counts=np.empty(0,np.int64)
    paths=[]
    for name,a in dict(observations=ordered,locus_labels=labels,locus_first_observation=first,locus_observation_counts=counts).items():
        p=out/(name+'.npy');np.save(p,a,allow_pickle=False);paths.append(p)
    result=dict(passed=True,input=identity,artifacts=[artifact(p) for p in paths],window_count=len(ww),observations=len(obs),
        physical_loci=len(first),elapsed_seconds=time.monotonic()-started,at=now(),
        includes_exact_AP_4_5_6=False,full_model_measurement_complete=False)
    atomic_json(out/'COMPLETE.json',result);return result
