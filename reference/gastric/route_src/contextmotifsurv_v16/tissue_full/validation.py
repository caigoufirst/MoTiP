"""Necessary adaptation, frozen-position, and recovery checks, in one lane."""
from pathlib import Path
import itertools
import json
import os
import sqlite3
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import common as c

def regression():
    from .inputs import TaskContext, build_parents, parent_components
    from .graphs import build_graph
    from .geometry_support import ParentSupport
    from .compact import iter_numeric_window
    from .verify import semantic_key, _decoded_relations
    tasks = pd.read_csv(c.MANIFEST / 'tasks_356.tsv', sep='\t', keep_default_na=False)
    panel = pd.read_csv(c.MANIFEST / 'regression_windows_36.tsv', sep='\t')
    total = {'windows':0, 'parents':0, 'C':0, 'P':0, 'observations':0, 'union_triads':0}
    # Global connectivity may run outside a window; labels are not window CC.
    labels, _ = parent_components(np.array(['d','c','b','a','z']), np.array([2,2,2,2,14]), [(0,1),(1,2),(2,3)])
    assert len(set(labels[:4])) == 1 and labels[4] != labels[0]
    for row in tasks[tasks.patient_id.isin(c.PANEL)].to_dict('records'):
        ctx = build_parents(TaskContext(row))
        support = ParentSupport(ctx.task)
        for window in panel[panel.patient_id.eq(row['patient_id'])].to_dict('records'):
            graph = build_graph(ctx.task, window, support)
            directory = c.ROOT / 'results/v16_3l_semantic_region_local_motif_v1/windows' / window['window_id'] / 'G/original'
            old = c.read_json(directory / 'graph.json')
            old['nodes'] = {int(k):v for k,v in old['nodes'].items()}
            old['states'] = {int(k):v for k,v in old['states'].items()}
            for field in ('nodes','states','box_px','junctions','completeness','support_area_px'):
                assert json.dumps(graph[field],sort_keys=True) == json.dumps(old[field],sort_keys=True), (window['window_id'], field)
            def edges(g):
                return [{k:json.loads(v) if k=='witness_json' else v for k,v in e.items() if k!='edge_key'} for e in g['edges']]
            assert edges(graph) == edges(old)
            labels, patches = support.read_window(graph['box_px'])
            assert np.array_equal(labels, np.load(directory / 'parent_labels.npy'))
            # Patch IDs, rather than source row order, are the scientific key.
            relations = {(e['a'],e['b']):e['relation'] for e in graph['edges']}
            blocks = list(iter_numeric_window(graph['states'], relations))
            arr = np.concatenate(blocks) if blocks else np.empty((0,8),np.int64)
            from ..v16_3k.verify import brute_graphlets
            expected = brute_graphlets(graph['nodes'], graph['states'], relations)
            actual = {}
            for obs in arr:
                ids, rel = _decoded_relations(obs)
                view = ('contact_only','proximity_only','typed_union')[int(obs[3])]
                actual[view,ids] = semantic_key(ids,graph['states'],rel,view)
            assert actual == expected
            total['windows'] += 1
            total['parents'] += len(graph['nodes'])
            total['C'] += graph['completeness']['C']
            total['P'] += graph['completeness']['P']
            total['observations'] += len(arr)
            total['union_triads'] += int(np.sum((arr[:,3]==2)&(arr[:,2]>=0)))
    assert total == {'windows':36,'parents':124,'C':113,'P':72,'observations':888,'union_triads':289}, total
    c.write_json(c.RESULT / 'verification/old_three_regression.json', {'status':'passed', **total,
                 'global_parent_semantic_partition':'bijective','all_distance_tie_witnesses':'equal'})
    return total

def recovery():
    from .compact import enumerate_compact, CompactReader, _window_locus_components
    from .resources import write_credit
    source = c.RESULT / 'verification/support_fixture'
    db = source / 'graph.sqlite'
    task = {'task_id':'synthetic/support', 'arm':'G', 'dictionary_id':'fixture', 'state_assignment_id':'fixture'}
    directory = c.RESULT / 'verification/recovery' / str(time.time_ns())
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / 'resumed'
    # Persist all observation shards, stop before loci, then re-enter.
    r = enumerate_compact(db,task,out,stop_after_observations=True)
    assert r['status'] == 'observations_complete_loci_pending'
    assert not (out / 'complete.json').exists()
    enumerate_compact(db,task,out)
    clean = CompactReader(source / 'compact')
    resumed = CompactReader(out)
    assert list(clean.iter_loci()) == list(resumed.iter_loci())
    for k in range(len(clean.windows)):
        assert list(clean.iter_window_observations(k)) == list(resumed.iter_window_observations(k))
    # Completion order has no scientific effect on four-neighbour components.
    rows=[]
    for k in range(len(clean.windows)):
        for r in clean.iter_window_observations(k,decoded=False):
            rows.append([r[n] for n in ('a','b','c','view','relation_code','type_numeric','window_ordinal','observation_ordinal')])
    arr=np.asarray(rows,np.int64)
    def components(a):
        ordered, lab, first, count = _window_locus_components(a,clean.windows)
        return {frozenset(map(tuple,ordered[lab==k].tolist())) for k in range(len(first))}
    assert components(arr) == components(arr[np.random.default_rng(11).permutation(len(arr))])
    # Different external shard counts must conserve identical semantic loci.
    from .compact import _PartitionWriter, _array
    expected_components=components(arr)
    for bits in (1,2,8):
        writer=_PartitionWriter(directory / ('partition_bits_'+str(bits)),bits=bits)
        shuffled=arr[np.random.default_rng(11+bits).permutation(len(arr))]
        for batch in np.array_split(shuffled,7):
            if len(batch): writer.add(batch)
        partitions=writer.close()
        actual_components=set(); partition_rows=0
        for path,count in partitions.items():
            frames=[_array(pq.read_table(f)) for f in sorted(Path(path).glob('*.parquet'))]
            block=np.concatenate(frames)
            assert len(block)==count
            partition_rows+=count
            actual_components.update(components(block))
        assert partition_rows==len(arr) and actual_components==expected_components
    # Missing windows are never promoted to absence or complete.
    broken = directory / 'unknown.sqlite'
    with sqlite3.connect(db) as src, sqlite3.connect(broken) as dst: src.backup(dst)
    with sqlite3.connect(broken) as con: con.execute("UPDATE windows SET status='unknown' WHERE window_id=(SELECT window_id FROM windows LIMIT 1)")
    try: enumerate_compact(broken,task,directory / 'unknown')
    except ValueError: pass
    else: raise AssertionError('unknown graph incorrectly accepted')
    assert not (directory / 'unknown/complete.json').exists()
    try:
        with write_credit('deliberate_no_space',10**18): raise AssertionError('space admission unexpectedly passed')
    except OSError: pass
    # A failed atomic replace must preserve the previous complete document.
    import unittest.mock
    path = directory / 'atomic.json'
    c.write_json(path,{'status':'previous'})
    try:
        with unittest.mock.patch('os.replace',side_effect=OSError('synthetic publish failure')):
            c.write_json(path,{'status':'complete'})
    except OSError: pass
    assert c.read_json(path) == {'status':'previous'}
    c.write_json(directory / 'result.json', {'status':'passed','checkpoint_reentry_equals_clean':True,
        'random_completion_order_invariant':True,'partition_bits_checked':[1,2,8],'missing_input_stays_unknown':True,
        'disk_denial_and_publish_failure_no_false_complete':True, 'real_process_kill_test':False})

def main():
    from .verify import verify_fixtures
    from .support_fixture import main as support_fixture
    (c.RESULT / 'verification').mkdir(parents=True,exist_ok=True)
    verify_fixtures()
    support_fixture()
    regression()
    recovery()
    c.write_json(c.RESULT / 'verification/necessary_validation.json', {'status':'passed', 'UTC':c.now(),
        'scope':'frozen L geometry; full synthetic host/support; three real parent partitions and 36 fixed graphs; checkpoint recovery',
        'outcome_data_accessed':False, 'real_QOF':'not_measured', 'runtime_children':0})
