"""Exact descriptive contribution of globally one-square regions.

This is a read-only count of graphlets in the original complete graph and its
induced subgraph on non-singleton nodes. The difference counts original
observations involving a singleton. Production data and definitions are never
filtered, rewritten, re-enumerated into observations or used to infer Q.
"""
from __future__ import annotations
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import sqlite3
import time

from . import common as c
from .motifs import VIEWS


def bitset_counts(adjacency,keep=None):
    """Exact dyads, triangles and induced paths, using Python integer bitsets."""
    if keep is None:keep=(1<<len(adjacency))-1
    graph=[neighbors&keep if keep&(1<<index) else 0 for index,neighbors in enumerate(adjacency)]
    degrees=[neighbors.bit_count() for neighbors in graph]
    dyads=sum(degrees)//2
    wedges=sum(degree*(degree-1)//2 for degree in degrees)
    triangles=0
    for a,neighbors in enumerate(graph):
        # Each triangle is counted once at its smallest vertex a, second b,
        # and common neighbor c>b. No triple is materialized.
        higher=neighbors&~((1<<(a+1))-1)
        while higher:
            bit=higher&-higher;b=bit.bit_length()-1
            triangles+=(neighbors&graph[b]&~((1<<(b+1))-1)).bit_count()
            higher-=bit
    paths=wedges-3*triangles
    if paths<0:raise AssertionError('Triangle/wedge consistency failure')
    return {'dyad':dyads,'open_path':paths,'triangle':triangles}


def window_counts(nodes,edges,singletons):
    ids=sorted(nodes);index={node:i for i,node in enumerate(ids)}
    graphs=[[0]*len(ids) for _ in range(3)]
    keep=sum(1<<index[node] for node in ids if node not in singletons)
    for a,b,relation in edges:
        ai,bi=index[a],index[b]
        if relation not in ('C','P'):raise ValueError('Unknown relation not an induced absence')
        view=0 if relation=='C' else 1
        graphs[view][ai]|=1<<bi;graphs[view][bi]|=1<<ai
        graphs[2][ai]|=1<<bi;graphs[2][bi]|=1<<ai
    result={}
    for view,graph in zip(VIEWS,graphs):
        total=bitset_counts(graph);none=bitset_counts(graph,keep)
        result[view]={'all':total,'no_singleton':none,'at_least_one_singleton':{shape:total[shape]-none[shape] for shape in total}}
    return result


def diagnose(task,output_dir=None):
    out=Path(task['output_dir']);db_path=out/'graph.sqlite'
    output=Path(output_dir or c.RESULT/'diagnostics'/'singleton_contribution'/task['arm']/task['patient_id']);output.mkdir(parents=True,exist_ok=True)
    complete=output/'complete.json'
    if complete.exists():return c.read_json(complete)
    started=time.monotonic();conn=sqlite3.connect(f'file:{db_path}?mode=ro',uri=True,timeout=30)
    metadata=json.loads(conn.execute("SELECT value FROM graph_metadata WHERE key='contract'").fetchone()[0])
    windows=conn.execute('SELECT window_id,i,j,status FROM windows ORDER BY i,j').fetchall()
    if len(windows)!=metadata['expected_windows'] or any(row[3]!='complete' for row in windows):raise ValueError('Diagnostic requires the whole completed graph')
    region_rows=conn.execute('SELECT region_id,state,parent_region_id,area_px FROM regions').fetchall()
    regions={row[0]:row[1:] for row in region_rows}
    singletons={node for node,(state,parent,area) in regions.items() if area==1}
    area=sum(row[2] for row in regions.values());state=Counter(regions[node][0] for node in singletons)
    parent_single=Counter(regions[node][1] for node in singletons)
    aggregate={view:{cohort:Counter() for cohort in ('all','no_singleton','at_least_one_singleton')} for view in VIEWS}
    edge_counts=Counter();per_window=[];receipt_checks=receipt_misses=0
    for ordinal,(window_id,i,j,status) in enumerate(windows):
        nodes=[row[0] for row in conn.execute('SELECT region_id FROM window_nodes WHERE window_id=? AND area_px>0',(window_id,))]
        edges=conn.execute('SELECT a,b,relation FROM edges WHERE window_id=?',(window_id,)).fetchall()
        counts=window_counts(nodes,edges,singletons)
        flat={'window_id':window_id,'i':i,'j':j,'nodes':len(nodes),'singleton_nodes':sum(node in singletons for node in nodes)}
        for view in VIEWS:
            for cohort in counts[view]:
                aggregate[view][cohort].update(counts[view][cohort])
                for shape,value in counts[view][cohort].items():flat[f'{view}.{cohort}.{shape}']=value
        for a,b,relation in edges:
            singleton_count=int(a in singletons)+int(b in singletons)
            same_state=regions[a][0]==regions[b][0];same_parent=regions[a][1]==regions[b][1]
            edge_counts[(relation,singleton_count,same_state,same_parent)]+=1
        obs=out/'compact'/'observations'/f'w{ordinal:07d}.json'
        if obs.exists():
            receipt=c.read_json(obs)
            if receipt['window_id']!=window_id:raise AssertionError('Persisted observation window order mismatch')
            for vi,view in enumerate(VIEWS):
                if sum(counts[view]['all'].values())!=int(receipt['view_counts'].get(str(vi),0)):
                    raise AssertionError('Independent bitset totals disagree with all persisted window observations')
            receipt_checks+=1
        else:receipt_misses+=1
        per_window.append(flat)
        if (ordinal+1)%100==0:
            c.write_json(output/'progress.json',{'task_id':task['task_id'],'complete_windows_counted':ordinal+1,'total_windows':len(windows),
                'partial_original_observations':sum(sum(aggregate[v]['all'].values()) for v in VIEWS),
                'partial_singleton_involved_observations':sum(sum(aggregate[v]['at_least_one_singleton'].values()) for v in VIEWS),
                'partial_totals_not_full_graph':True,'wall_seconds':time.monotonic()-started,'UTC':c.now()})
    conn.close()
    with (output/'window_counts.tsv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(per_window[0]),delimiter='\t');writer.writeheader();writer.writerows(per_window)
    edge_rows=[{'relation':relation,'singleton_endpoints':ns,'same_state':ss,'same_parent':sp,'edge_observations':number} for (relation,ns,ss,sp),number in sorted(edge_counts.items())]
    with (output/'edge_singleton_strata.tsv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(edge_rows[0]),delimiter='\t');writer.writeheader();writer.writerows(edge_rows)
    summary=[]
    for view in VIEWS:
        for shape in ('dyad','open_path','triangle'):
            total=aggregate[view]['all'][shape];none=aggregate[view]['no_singleton'][shape];involved=aggregate[view]['at_least_one_singleton'][shape]
            summary.append({'view':view,'shape':shape,'all_original_observations':total,'no_singleton_observations':none,'at_least_one_singleton_observations':involved,'singleton_involved_fraction':involved/total if total else None})
    with (output/'graphlet_singleton_contribution.tsv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summary[0]),delimiter='\t');writer.writeheader();writer.writerows(summary)
    result={'status':'complete_diagnostic_only','task_id':task['task_id'],'patient_id':task['patient_id'],'arm':task['arm'],
        'global_regions':len(regions),'global_single_pixel_regions':len(singletons),'singleton_region_fraction':len(singletons)/len(regions) if regions else None,
        'D_support_pixels':area,'singleton_support_pixels':len(singletons),'singleton_D_area_fraction':len(singletons)/area if area else None,
        'singleton_state_counts':dict(state),'parents_with_singletons':len(parent_single),'largest_parent_singleton_count':max(parent_single.values(),default=0),
        'graph_windows':len(windows),'graphlet_counts':summary,'edge_strata':edge_rows,
        'all_original_graphlet_observations':sum(row['all_original_observations'] for row in summary),
        'singleton_involved_original_graphlet_observations':sum(row['at_least_one_singleton_observations'] for row in summary),
        'persisted_observation_receipts_independently_matched':receipt_checks,'observation_receipts_not_yet_available':receipt_misses,
        'scientific_singleton_definition':'global region area_px=1 at0.5um squares, area0.25um2; not window-clipped small area',
        'identity':'count(full original graph)-count(induced original graph on non-singleton nodes) equals original induced graphlets with at least one singleton',
        'production_nodes_filtered':False,'graphs_or_observations_modified':False,'new_observations_enumerated_or_stored':False,
        'counts_are_independent_instances':False,'counts_are_Q':False,'Q':'not_measured','type_or_primary_context_selection':False,
        'scope_warning':'views overlap and counts are window observations, not independent loci or cell opportunities; same-state/parent do not identify pathology or prove QC origin',
        'wall_seconds':time.monotonic()-started,'UTC':c.now()}
    c.write_json(complete,result);print(json.dumps({'task_id':task['task_id'],'global_single_pixel_regions':len(singletons),'all_observations':result['all_original_graphlet_observations'],'singleton_involved':result['singleton_involved_original_graphlet_observations'],'seconds':result['wall_seconds']}),flush=True)
    return result
