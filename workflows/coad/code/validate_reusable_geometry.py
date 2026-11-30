#!/usr/bin/env python3
"""Compare cached geometry to independently built raster graphs on fixed pilots."""
from local_method.runtime import *
single_threads()
import argparse
import time
import numpy as np
import pandas as pd
from local_method.reusable_geometry import patch_pairs,CachedGeometry,windows_from_cache
from local_method.geometry import ParentSupport
from local_method.geometry_exact import build_window,raster_reference_windows
from local_method.full_measurement import measure


def check_graph(root,cache_dir):
    task=read(root/'parents/task.json');cache=CachedGeometry(task,cache_dir)
    ww=pd.read_parquet(root/'parents/windows.parquet').to_dict('records')
    count=0;corrections=[];support=ParentSupport(task)
    for cp in sorted((root/'windows/chunks').glob('*.json')):
        r=read(cp)
        if not reusable(cp,r['input']):raise ValueError('Invalid original raster graph chunk')
        base=cp.with_suffix('');nodes=pd.read_parquet(str(base)+'_nodes.parquet');edges=pd.read_parquet(str(base)+'_edges.parquet')
        nn={int(w):dict(zip(f.parent.astype(int),f.area_px.astype(int))) for w,f in nodes.groupby('window')}
        ee={int(w):{(int(e.a),int(e.b)):e.relation for e in f.itertuples()} for w,f in edges.groupby('window')}
        for i in range(r['input']['start'],r['input']['stop']):
            w=ww[i];g=cache.window(tuple(w[k] for k in ['x0_px','y0_px','x1_px','y1_px']))
            actual={(e['a'],e['b']):e['relation'] for e in g['edges']};old=ee.get(i,{})
            if g['nodes']!=nn.get(i,{}):raise AssertionError('Cached/reference nodes or areas disagree')
            if actual!=old:
                box=tuple(w[k] for k in ['x0_px','y0_px','x1_px','y1_px']);pixels,_=support.read_window(box);exact=build_window(pixels,support.states,box)
                expected={(e['a'],e['b']):e['relation'] for e in exact['edges']}
                if expected!=actual:raise AssertionError(f'Cached and inclusive integer raster graph disagree: {root} window {i}')
                changes=[e for e in exact['edges'] if (e['a'],e['b']) not in old]
                if any(expected.get(k)!=v for k,v in old.items()) or any(e['relation']!='P' or e['distance_sq']!=224**2 for e in changes):
                    raise AssertionError('Difference is not the diagnosed inclusive-boundary omission')
                corrections.extend(dict(window=i,a=e['a'],b=e['b'],distance_sq=e['distance_sq']) for e in changes)
            count+=1
    # Distances and contact lengths are not in the compact old chunk; compute
    # their independent raster values on a fixed geometry-only window sample.
    distance_windows=0
    samples=np.linspace(0,len(ww)-1,min(13,len(ww))).astype(int)
    for i in samples:
        w=ww[i];box=tuple(w[k] for k in ['x0_px','y0_px','x1_px','y1_px']);pixels,_=support.read_window(box)
        original=build_window(pixels,support.states,box);cached=cache.window(box)
        a={(e['a'],e['b']):(e['relation'],e['distance_sq'],e['length_px']) for e in original['edges']}
        b={(e['a'],e['b']):(e['relation'],e['distance_sq'],e['length_px']) for e in cached['edges']}
        if a!=b:raise AssertionError('Minimum integer distance/contact length changed')
        distance_windows+=1
    return dict(root=str(root),windows=count,independent_distance_windows=distance_windows,passed=True,
                legacy_exact_threshold_omissions=corrections,
                source_receipt=artifact(root/'windows/COMPLETE.json'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--watch',action='store_true');args=ap.parse_args()
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{allowed[23] if len(allowed)>23 else allowed[-1]});os.nice(10)
    rows=read(WORK/'locks/pilot_plan.json')['patients'];code=artifact(WORK/'code/local_method/reusable_geometry.py')
    reports={};caches={}
    while True:
        pending=[];failures=[]
        for row in rows:
            pid=row['patient_id'];fid=row['file_id']
            try:
                if fid not in caches:caches[fid]=patch_pairs(row)
                roots=[WORK/'datasets/engineering_graphs'/fid]
                pert=WORK/'datasets/engineering_perturbations'/fid
                if (pert/'ENGINEERING_COMPLETE.json').exists():
                    roots+=sorted((pert/'states').iterdir())
                    # Only committed, fully rebuilt states are checked.
                    roots=[p for p in roots if (p/'windows/COMPLETE.json').exists()]
                    restores=sorted(pert.glob('**/restore/windows/COMPLETE.json'))
                    roots += [p.parent.parent for p in restores]
                else:pending.append(pid)
                for root in roots:
                    key=object_sha(dict(root=str(root),receipt=artifact(root/'windows/COMPLETE.json'),code=code))
                    rp=WORK/'audit/reusable_geometry_v2'/fid/(key+'.json')
                    if rp.exists():result=read(rp)
                    else:
                        result=check_graph(root,caches[fid]);result['validator']=artifact(__file__);atomic_json(rp,result)
                    reports[str(root)]=result
                    log('cached_graph_equivalence',patient_id=pid,root=str(root),windows=result['windows'])
                if fid==rows[-1]['file_id']:
                    base=roots[0];dest=WORK/'datasets/engineering_geometry_equivalence_v2'/fid
                    task=read(base/'parents/task.json')
                    windows_from_cache(task,dest/'windows',caches[fid]);measure(task,dest/'windows',dest/'measurement')
                    raster_reference_windows(task,dest/'raster_windows')
                    measure(task,dest/'raster_windows',dest/'raster_measurement')
                    a=read(dest/'raster_measurement/measurements.json');b=read(dest/'measurement/measurements.json')
                    if object_sha(a)!=object_sha(b):raise AssertionError('Complete coarse and AP physical measurement changed')
                    reports['complete_measurement_equivalence']=dict(passed=True,patient_id=pid,source=artifact(dest/'raster_measurement/measurements.json'),cached=artifact(dest/'measurement/measurements.json'))
            except Exception as ex:
                failures.append(dict(patient_id=pid,error=repr(ex)))
        passed=not pending and not failures and len(caches)==3
        atomic_json(WORK/'audit/REUSABLE_GEOMETRY_VALIDATION.json',dict(at=now(),passed=passed,code=code,checks=list(reports.values()),
                    pending_perturbation_patients=pending,failures=failures,all_three_fixed_pilots=True,scientific_method_change=False))
        if passed or failures or not args.watch:break
        time.sleep(45)


if __name__=='__main__':main()
