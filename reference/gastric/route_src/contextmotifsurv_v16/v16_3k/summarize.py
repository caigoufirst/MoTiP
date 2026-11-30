"""Bounded compact/legacy summaries with fixed-denominator unknown bounds.

Existing state-presence scalars, complete component counts and complete local
motif enumeration are separate evidence layers. Missing computations never
supply zeros; all opportunities remain unmeasured.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json
import math
import sqlite3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from . import common as c
from .inputs import read_manifest
from .motifs import iter_theoretical_types
from .compact import type_record
from .witness import loads_witness

DENOMINATOR = 356
ALL_BITS = (1 << DENOMINATOR) - 1


def pair_qualification(type_a, type_b):
    """Complete pair screen; use occurrence upper bounds if available."""
    aa = int(type_a.get('occurrence_upper_bits', type_a['necessary_upper_bits']), 16)
    bb = int(type_b.get('occurrence_upper_bits', type_b['necessary_upper_bits']), 16)
    a, b, joint = aa.bit_count(), bb.bit_count(), (aa & bb).bit_count()
    return {'a_upper': a, 'b_upper': b, 'joint_upper': joint,
            'fixed_denominator': DENOMINATOR,
            'status': 'excluded_by_necessary_support' if min(a, b) < 285 or joint < 250 else 'not_excluded_but_unverified',
            'Q': 'not_measured', 'O': 'not_measured', 'F': 'not_measured'}


def support_bounds(requirements, arm, state_bits, state_known, multiple_bits, node_complete, observed, motif_complete):
    """Intersect reliable evidence while retaining every unmeasured patient."""
    state_upper, region_upper = ALL_BITS, ALL_BITS
    for state, multiplicity in requirements.items():
        su = state_bits[(arm, state)] | (ALL_BITS ^ state_known[(arm, state)])
        state_upper &= su
        region_upper &= su & (multiple_bits[(arm, state, multiplicity)] | (ALL_BITS ^ node_complete[arm]))
    if observed & ~region_upper:
        raise AssertionError('Actual observation contradicts frozen state/component necessary support')
    occurrence_upper = observed | (region_upper & (ALL_BITS ^ motif_complete[arm]))
    return state_upper, region_upper, occurrence_upper


def _tables(conn):
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def compact_type_counts(out, task):
    """Only committed window receipts count, even during interrupted enumeration."""
    root = Path(out) / 'compact'
    if not (root / 'observations').exists():
        return {}, {}, {}, False
    schema = c.read_json(root / 'contract.json')['state_schema'] if (root / 'contract.json').exists() else str(task.get('state_schema',str(task['dictionary_id'])+'|'+str(task['state_assignment_id'])))
    # Disjoint observation workers can finish before the compact coordinator
    # creates contract/types/windows files. Their per-window receipts are still
    # exact observations bound to the persisted complete graph and task schema.
    graph_path=Path(out)/'graph.sqlite'
    graph=sqlite3.connect(f'file:{graph_path}?mode=ro',uri=True)
    graph_windows=graph.execute('SELECT window_id,status FROM windows ORDER BY i,j').fetchall()
    graph.close()
    # Capture the checkpoint before scanning receipts. A concurrent writer may
    # finish meanwhile; that must not turn a partial snapshot into claimed
    # complete counts assembled from fewer committed windows.
    completed = root / 'complete.json'
    complete_at_entry = completed.exists()
    observations, loci, area = Counter(), Counter(), Counter()
    for path in sorted((root / 'observations').glob('w*.json')):
        if path.with_suffix('.parquet').exists():
            receipt = c.read_json(path)
            ordinal=int(receipt['window_ordinal'])
            if not 0<=ordinal<len(graph_windows) or graph_windows[ordinal]!=(receipt['window_id'],'complete'):
                raise AssertionError('Observation receipt is not bound to the actual complete graph window')
            count=int(receipt['observations'])
            if sum(map(int,receipt['type_counts'].values()))!=count or sum(map(int,receipt['view_counts'].values()))!=count:
                raise AssertionError('Committed observation receipt count mismatch')
            observations.update({int(k): int(v) for k, v in receipt['type_counts'].items()})
    if complete_at_entry:
        receipt = c.read_json(completed)
        for shard in receipt['locus_shards']:
            for batch in pq.ParquetFile(shard['file']).iter_batches(columns=['type_numeric'], batch_size=65536):
                values, counts = np.unique(batch.column(0).to_numpy(), return_counts=True)
                loci.update(dict(zip(map(int, values), map(int, counts))))
        measured = Path(out) / 'footprints' / 'complete.json'
        if measured.exists():
            # Measurement shards follow the same locus ID intervals. Never load
            # every locus, and never interpret a sum with overlap as union/Q.
            measurements = c.read_json(measured)
            graph_shards = receipt['locus_shards']
            for index, shard in enumerate(measurements['measurement_shards']):
                types = pq.read_table(graph_shards[index]['file'], columns=['locus_id', 'type_numeric'])
                values = pq.read_table(shard['file'], columns=['locus_id', 'footprint_area_px'])
                ti, vi = types['locus_id'].to_numpy(), values['locus_id'].to_numpy()
                if not np.array_equal(ti, vi):
                    raise AssertionError('Footprint/type shard locus IDs differ')
                numbers = types['type_numeric'].to_numpy()
                sizes = values['footprint_area_px'].to_numpy()
                for number in np.unique(numbers):
                    area[int(number)] += int(sizes[numbers == number].sum())
    records = {number: type_record(number, schema) for number in observations}
    counts = {records[number]['type_key']: (count, loci[number] if complete_at_entry else None, area[number] if area else None)
              for number, count in observations.items()}
    return {record['type_key']: record for record in records.values()}, counts, observations, complete_at_entry


def _describe_graph(conn, task, regions, output):
    """Stream edges; deduplicate contact segments by an on-disk ordered table."""
    conn.row_factory = sqlite3.Row
    nw = conn.execute("SELECT COUNT(*) FROM windows WHERE status='complete'").fetchone()[0]
    nwn = conn.execute("SELECT COUNT(*) FROM window_nodes n JOIN windows w USING(window_id) WHERE w.status='complete'").fetchone()[0]
    graph_rows = []
    for view, allowed in [('contact_only', ('C',)), ('proximity_only', ('P',)), ('typed_union', ('C', 'P'))]:
        marks = ','.join('?' for _ in allowed)
        where = f" FROM edges e JOIN windows w USING(window_id) WHERE w.status='complete' AND relation IN ({marks})"
        edge_n = conn.execute('SELECT COUNT(*)' + where, allowed).fetchone()[0]
        pairs = conn.execute('SELECT COUNT(*) FROM (SELECT DISTINCT a,b' + where + ')', allowed).fetchone()[0]
        linked = conn.execute('SELECT COUNT(*) FROM (SELECT e.window_id,a AS r' + where + ' UNION SELECT e.window_id,b AS r' + where + ')', allowed + allowed).fetchone()[0]
        graph_rows.append({**{k: task[k] for k in ('task_id', 'patient_id', 'arm', 'variant')}, 'view': view,
            'complete_windows_described': nw, 'window_node_observations': nwn, 'edge_observations': edge_n,
            'unique_global_region_pairs': pairs, 'mean_window_degree': 2*edge_n/nwn if nwn else None,
            'isolated_window_node_fraction': (nwn-linked)/nwn if nwn else None})
    segment_db = output / 'contact_union_work.sqlite'
    temp = sqlite3.connect(segment_db)
    temp.execute('PRAGMA temp_store=FILE')
    temp.execute('DROP TABLE IF EXISTS segments')
    temp.execute('CREATE TABLE segments(a INTEGER,b INTEGER,axis INTEGER,line INTEGER,lo INTEGER,hi INTEGER)')
    pending, pcount, psum, pmin, pmax, samep, pointp, truncp = [], 0, 0., None, None, 0, 0, 0
    states = dict(zip(regions.region_id.astype(int), regions.state.astype(int)))
    for a, b, relation, length, distance_sq, witness in conn.execute("SELECT e.a,e.b,e.relation,e.length_px,e.distance_sq,e.witness_json FROM edges e JOIN windows w USING(window_id) WHERE w.status='complete'"):
        ww = loads_witness(witness)
        if relation == 'C':
            for x0, y0, x1, y1 in ww['segments_px']:
                pending.append((a, b, 0, x0, min(y0,y1), max(y0,y1)) if x0 == x1 else (a, b, 1, y0, min(x0,x1), max(x0,x1)))
                if len(pending) >= 50000:
                    temp.executemany('INSERT INTO segments VALUES (?,?,?,?,?,?)', pending); pending.clear(); temp.commit()
        elif relation == 'P':
            d = math.sqrt(distance_sq)*.5
            pcount += 1; psum += d; pmin = d if pmin is None else min(pmin,d); pmax = d if pmax is None else max(pmax,d)
            samep += int(states[a] == states[b]); pointp += int(distance_sq == 0); truncp += int(ww['window_truncated_witness'])
    temp.executemany('INSERT INTO segments VALUES (?,?,?,?,?,?)', pending); temp.commit()
    total_c, prior, end = 0, None, None
    for a,b,axis,line,lo,hi in temp.execute('SELECT * FROM segments ORDER BY a,b,axis,line,lo,hi'):
        key = (a,b,axis,line)
        if key != prior or lo > end:
            total_c += hi-lo; end = hi; prior = key
        elif hi > end:
            total_c += hi-end; end = hi
    temp.close(); segment_db.unlink()
    return graph_rows, {'windows': nw, 'C_unique_length_um': total_c*.5, 'P_observations': pcount,
        'P_same_state_observations': samep, 'P_point_touch_observations': pointp,
        'P_truncated_witness_observations': truncp, 'P_distance_mean_um': psum/pcount if pcount else None,
        'P_distance_min_um': pmin, 'P_distance_max_um': pmax,
        'junction_events': conn.execute('SELECT COUNT(*) FROM junction_events').fetchone()[0]}


def summarize(tasks=None, output_dir=None, describe_graphs=True):
    tasks = read_manifest() if tasks is None else tasks
    output = Path(output_dir or c.RESULT/'summary'); output.mkdir(parents=True, exist_ok=True)
    patients = tasks[(tasks.arm=='old') & (tasks.kind=='baseline')].sort_values('development_order').patient_id.tolist()
    if len(patients) != DENOMINATOR or len(set(patients)) != DENOMINATOR:
        raise AssertionError('Fixed 356-patient baseline denominator must be preserved')
    patient_index = {p:i for i,p in enumerate(patients)}
    config_rows, composition, graph_rows, catalog, failure_rows = [], [], [], {}, []
    observed_bits, state_bits, state_known, multiples = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    node_complete, motif_complete, graph_complete = defaultdict(int), defaultdict(int), defaultdict(int)
    # This already delivered scalar table contains both arms, including all old
    # patients. It provides state absence even when new graphs are unfinished.
    state_source = c.ROOT/'results/v16_3g_frozen_prototype_patch_assignment_v1/support_summary/patient_state_20.tsv'
    state_frame = pd.read_csv(state_source, sep='\t')
    for row in state_frame.to_dict('records'):
        if row['patient_id'] not in patient_index or row['input_status'] != 'complete':
            continue
        bit = 1 << patient_index[row['patient_id']]
        for arm, prefix in (('old','old'), ('G','probe')):
            key = (arm,int(row['state_id'])); state_known[key] |= bit
            if float(row[prefix+'_area_um2']) > 0: state_bits[key] |= bit
    pending_db = output/'coverage.pending.sqlite'
    if pending_db.exists(): pending_db.unlink()
    db = sqlite3.connect(pending_db)
    db.executescript('''CREATE TABLE type_patient_observed(task_id TEXT,patient_id TEXT,arm TEXT,variant TEXT,type_key TEXT,observations INTEGER,loci INTEGER,footprint_positive INTEGER,footprint_area_px INTEGER,enumeration_status TEXT);
    CREATE TABLE type_coverage(type_key TEXT PRIMARY KEY,arm TEXT,view TEXT,node_count INTEGER,shape TEXT,canonical_json TEXT,observed_bits TEXT,necessary_upper_bits TEXT,observed_n INTEGER,necessary_upper_n INTEGER,observed_status TEXT,necessary_status TEXT,state_upper_bits TEXT,state_upper_n INTEGER,occurrence_upper_bits TEXT,occurrence_upper_n INTEGER,coverage_bottleneck TEXT);
    CREATE TABLE candidate_pair_screen(type_a TEXT,type_b TEXT,arm TEXT,joint_lower_n INTEGER,joint_upper_n INTEGER,status TEXT);''')
    for task in tasks.to_dict('records'):
        out = Path(task['output_dir']); baseline = task['kind']=='baseline'; arm = task['arm']; bit = 1<<patient_index[task['patient_id']]
        component_receipt = out/'components'/'summary.json'
        nodes_done = component_receipt.exists() and c.read_json(component_receipt).get('status')=='complete'
        compact_done = (out/'compact'/'complete.json').exists()
        record = {k:task[k] for k in ('task_id','patient_id','arm','variant')}
        record.update({'node_status':'complete' if nodes_done else 'not_measured', 'graph_status':'not_measured',
                       'motif_status':'complete' if compact_done else 'not_measured', 'Q':'not_measured','O':'not_measured','F':'not_measured'})
        regions = None
        if nodes_done:
            regions = pd.read_parquet(out/'components'/'regions.parquet')
            states = Counter(regions.state.astype(int)); area = int(regions.support_pixels.sum())
            if baseline:
                node_complete[arm] |= bit
                for state, n in states.items():
                    for m in (1,2,3):
                        if n >= m: multiples[(arm,state,m)] |= bit
            record.update({'regions':len(regions),'D_area_um2':area*.25})
            for state in range(20):
                rr = regions[regions.state.eq(state)]; size=int(rr.support_pixels.sum())
                composition.append({**{k:task[k] for k in ('task_id','patient_id','arm','variant')},'state':state,'support_px':size,
                    'area_fraction_D': size/area if area else None,'regions':len(rr),
                    'region_area_min_um2':float(rr.area_um2.min()) if len(rr) else None,
                    'region_area_median_um2':float(rr.area_um2.median()) if len(rr) else None,
                    'region_area_max_um2':float(rr.area_um2.max()) if len(rr) else None})
        graph_path = out/'graph.sqlite'
        if graph_path.exists():
            conn = sqlite3.connect(f'file:{graph_path}?mode=ro',uri=True); tables=_tables(conn)
            meta = conn.execute("SELECT value FROM graph_metadata WHERE key='contract'").fetchone()
            expected = json.loads(meta[0])['expected_windows'] if meta else None
            completed = conn.execute("SELECT COUNT(*) FROM windows WHERE status='complete'").fetchone()[0]
            is_complete = expected is not None and completed==expected
            record.update({'graph_status':'complete' if is_complete else 'partial','complete_windows':completed,'expected_windows':expected})
            if baseline and is_complete: graph_complete[arm] |= bit
            if describe_graphs and nodes_done:
                rows, desc = _describe_graph(conn,task,regions,output); graph_rows.extend(rows); record.update(desc)
            if 'motif_run_metadata' in tables and not (out/'compact'/'contract.json').exists():
                enumeration = conn.execute("SELECT value FROM motif_run_metadata WHERE key='enumeration'").fetchone()
                if enumeration:
                    complete = is_complete and json.loads(enumeration[0]).get('incomplete_windows_not_enumerated')==0
                    for key,view,n,shape,canonical,obs in conn.execute('SELECT * FROM motif_types'):
                        catalog[key]={'type_key':key,'arm':arm,'view':view,'node_count':n,'shape':shape,'canonical_json':canonical}
                    for key,nobs,nloci,measured in conn.execute('SELECT type_key,SUM(observation_count),COUNT(*),SUM(footprint_area_px) FROM loci GROUP BY type_key'):
                        db.execute('INSERT INTO type_patient_observed VALUES (?,?,?,?,?,?,?,?,?,?)',(task['task_id'],task['patient_id'],arm,task['variant'],key,nobs,nloci,1,measured,'complete' if complete else 'partial'))
                        if baseline: observed_bits[key] |= bit
                    if baseline and complete: motif_complete[arm] |= bit
                    record['motif_status']='complete' if complete else 'partial'
            conn.close()
        types, counts, _, completed = compact_type_counts(out,task)
        for key, item in types.items(): catalog[key]=dict(item,arm=arm)
        for key,(nobs,nloci,measured) in counts.items():
            db.execute('INSERT INTO type_patient_observed VALUES (?,?,?,?,?,?,?,?,?,?)',(task['task_id'],task['patient_id'],arm,task['variant'],key,nobs,nloci,1,measured,'complete' if completed else 'partial'))
            if baseline: observed_bits[key] |= bit
        if counts or completed:
            record.update({'motif_status':'complete' if completed else 'partial','observations':sum(n[0] for n in counts.values()),'loci':sum(n[1] for n in counts.values()) if completed else None})
        if baseline and completed: motif_complete[arm] |= bit
        if not (out/'complete.json').exists(): failure_rows.append({**record,'task_status':'incomplete','absence_interpretation':'unknown for uncomputed windows/types; committed positives are lower bounds'})
        config_rows.append(record); db.commit()
    for arm, group in tasks.groupby('arm'):
        schema=str(group.iloc[0].dictionary_id)+'|'+str(group.iloc[0].state_assignment_id)
        for item in iter_theoretical_types(range(20),schema): catalog.setdefault(item['type_key'],dict(item,arm=arm))
    for key,item in catalog.items():
        arm=item['arm']; required=Counter(json.loads(item['canonical_json'])['states']); observed=observed_bits[key]
        su,upper,occurrence = support_bounds(required,arm,state_bits,state_known,multiples,node_complete,observed,motif_complete)
        status = 'observed' if observed else 'proven_absent' if not occurrence else 'unseen_in_measured_subset'
        bottleneck = 'missing_state' if su.bit_count()<285 else 'insufficient_region_multiplicity' if upper.bit_count()<285 else 'missing_spatial_relation' if occurrence.bit_count()<285 else 'not_excluded_counting_unknown'
        db.execute('INSERT INTO type_coverage VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(key,arm,item['view'],item['node_count'],item['shape'],item['canonical_json'],hex(observed),hex(upper),observed.bit_count(),upper.bit_count(),status,
            'excluded_by_necessary_support' if occurrence.bit_count()<285 else 'not_excluded_but_unverified',hex(su),su.bit_count(),hex(occurrence),occurrence.bit_count(),bottleneck))
    db.commit(); db.execute('CREATE INDEX coverage_arm_view ON type_coverage(arm,view,node_count)')
    # Sparse explicit remainder; every pair with a failed endpoint is implicitly
    # excluded by its endpoint row. No dense all-type-pair memory allocation.
    candidates=db.execute('SELECT type_key,arm,observed_bits,occurrence_upper_bits FROM type_coverage WHERE occurrence_upper_n>=285').fetchall()
    for a,b in combinations(candidates,2):
        if a[1]!=b[1]: continue
        lower=(int(a[2],16)&int(b[2],16)).bit_count(); upper=(int(a[3],16)&int(b[3],16)).bit_count()
        db.execute('INSERT INTO candidate_pair_screen VALUES (?,?,?,?,?,?)',(a[0],b[0],a[1],lower,upper,'excluded_by_necessary_support' if upper<250 else 'not_excluded_but_unverified'))
    db.commit(); db.close(); pending_db.replace(output/'coverage.sqlite')
    for name,rows in [('configuration_summary',config_rows),('state_composition',composition),('graph_description',graph_rows),('input_failures',failure_rows)]:
        pd.DataFrame(rows).to_csv(output/(name+'.tsv'),sep='\t',index=False)
    result={'denominator':DENOMINATOR,'patient_bit_order':patients,'state_presence_source':str(state_source),
        'node_complete_baselines':{a:v.bit_count() for a,v in node_complete.items()},'graph_complete_baselines':{a:v.bit_count() for a,v in graph_complete.items()},
        'motif_complete_baselines':{a:v.bit_count() for a,v in motif_complete.items()},'old_baseline_measured':motif_complete['old'].bit_count(),
        'missing_old_patient_bits':hex(ALL_BITS^motif_complete['old']),'all_Q_O_F':'not_measured','formal_adoption':False,
        'footprint_positive':'positive actual nodes in committed witness windows prove positive footprint; numeric areas only when measured',
        'type_area_sum_warning':'sum of per-locus measured areas includes overlaps; not union area or Q',
        'occurrence_bounds':'observed_bits lower; occurrence_upper_bits preserves unknown patients and removes only reliable state, multiplicity or complete-enumeration absences',
        'pair_universe':'all unordered distinct type pairs within arm, implicit complete screen using endpoint bitsets and pair_qualification',
        'pair_compression':'any endpoint occurrence_upper_n<285 excluded; remaining unordered pairs explicit in candidate_pair_screen',
        'G_353_geometry':'not_measured; existing state presence provides loose bound; region multiplicity unknown except completed authorized baseline components',
        'types':len(catalog),'configuration_count':len(config_rows),'complete_configurations':len(config_rows)-len(failure_rows),
        'graph_description_computed':describe_graphs}
    c.write_json(output/'coverage_contract.json',result)
    return result
