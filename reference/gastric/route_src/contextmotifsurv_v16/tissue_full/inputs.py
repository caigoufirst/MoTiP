"""Explicit fixed-manifest joins and minimal full-WSI parent construction."""
from dataclasses import dataclass
from pathlib import Path
import json
import math
import shutil
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import common as c
from .resources import CELL_MANIFEST

@dataclass(frozen=True)
class TaskContext:
    task: dict

    @property
    def directory(self): return c.RESULT / 'configurations' / self.task['task_id']
    @property
    def manifest(self): return c.MANIFEST / 'wsis' / self.task['wsi_id']

    @classmethod
    def from_id(cls, task_id):
        rows = pd.read_csv(c.MANIFEST / 'tasks_356.tsv', sep='\t', keep_default_na=False)
        row = rows[rows.task_id.eq(task_id)]
        if len(row) != 1: raise ValueError('task not in fixed development manifest')
        task = row.iloc[0].to_dict()
        resolved = c.MANIFEST / 'wsis' / task['wsi_id'] / 'resolved_task.json'
        if resolved.exists(): task = c.read_json(resolved)
        return cls(task)

def _tsv(path):
    return pd.read_csv(path, sep='\t', keep_default_na=False)

def prepare():
    if (c.MANIFEST / 'input_lock.json').exists():
        c.check_lock()
        return c.read_json(c.MANIFEST / 'input_coverage.json')
    sources = c.ROOT / 'manifests'
    devpath = sources / 'v16_2f_full_development_G20_v1/development_patient_order_356.tsv'
    sourcepath = sources / 'v16_3g_frozen_prototype_patch_assignment_v1/tasks_365.tsv'
    dev, raw = _tsv(devpath), _tsv(sourcepath)
    raw = raw[raw.kind.eq('baseline') & raw.variant.eq('original')]
    if len(dev) != 356 or len(raw) != 356 or dev.patient_id.duplicated().any() or dev.wsi_id.duplicated().any():
        raise ValueError('fixed source identities are incomplete or duplicated')
    if set(zip(dev.patient_id, dev.wsi_id)) != set(zip(raw.patient_id, raw.wsi_id)):
        raise ValueError('G baseline and development identities differ')
    cell = _tsv(CELL_MANIFEST / 'tasks_356.tsv')
    if set(zip(dev.patient_id, dev.wsi_id)) != set(zip(cell.patient_id, cell.wsi_id)):
        raise ValueError('cell and tissue baseline identity mismatch')
    exclusions = []
    for name in ('reference_patients_6.tsv', 'confirmation_patient_seal.tsv'):
        df = _tsv(sources / 'v16_2f_full_development_G20_v1' / name)
        if set(df.patient_id) & set(dev.patient_id): raise ValueError('sealed/reference patient enters development')
        exclusions.extend({'patient_id': r.patient_id, 'wsi_id': r.wsi_id, 'reason': name,
                           'header_or_pixel_accessed': False} for r in df.itertuples())
    old = _tsv(sources / 'v16_3o_fixed_baseline_motif_catalogue_v1/tasks_3.tsv').set_index('wsi_id')
    tasks, evidence = [], []
    for row in raw.sort_values('development_order').to_dict('records'):
        wsi = row['wsi_id']
        if (row['role'], row['dictionary_id'], row['assignment_contract_id']) != ('training', c.DICTIONARY, c.ASSIGNMENT):
            raise ValueError('unexpected role or representation')
        assignment = Path(row['assignment_dir'])
        prepared, acquisition = Path(row['prepared_dir']), Path(row['acquisition_dir'])
        inputs = [assignment / 'patch_assignments.parquet', assignment / 'assignment_summary.json', assignment / 'attempt.json',
                  prepared / 'valid_patch_support.parquet', prepared / 'actual_patch_contacts.parquet',
                  prepared / 'support_preparation.json', acquisition / 'support_raster.json',
                  acquisition / 'effective_core_support_global_0p5um.packbits.npy']
        missing = [str(p) for p in inputs if not p.is_file()]
        task = {**row, 'task_id': 'G/' + row['task_id'], 'source_task_id': row['task_id'],
                'arm': 'G', 'state_assignment_id': c.ASSIGNMENT, 'state_schema': c.DICTIONARY + '|' + c.ASSIGNMENT,
                'assignment_path': str(inputs[0]), 'catalogue_status': 'input_missing' if missing else 'planned',
                'missing_paths_json': json.dumps(missing), 'old_catalogue_available': wsi in old.index,
                'old_parent_mapping': str(old.loc[wsi, 'parent_patch_mapping']) if wsi in old.index else '',
                'old_catalogue_dir': str(old.loc[wsi, 'o_output_dir']) if wsi in old.index else ''}
        if not missing:
            summary, attempt = c.read_json(inputs[1]), c.read_json(inputs[2])
            meta, raster = c.read_json(inputs[5]), c.read_json(inputs[6])
            if summary['status'] != 'complete' or attempt['status'] != 'complete':
                raise ValueError('incomplete source assignment: ' + wsi)
            for k, expected in [('wsi_id', wsi), ('patient_id', row['patient_id']), ('dictionary_id', c.DICTIONARY),
                                ('assignment_contract_id', c.ASSIGNMENT), ('n_patches', int(row['n_patches']))]:
                if summary[k] != expected: raise ValueError('source binding mismatch ' + k + ' ' + wsi)
            if any(pq.read_metadata(p).num_rows != int(row['n_patches']) for p in (inputs[0], inputs[3])):
                raise ValueError('source patch count mismatch: ' + wsi)
            if meta['n_patches'] != int(row['n_patches']) or meta['origin_um'] != [0., 0.]:
                raise ValueError('support metadata mismatch')
            if raster['pixel_size_um'] != [.5, .5] or raster['origin_um'] != [0., 0.]:
                raise ValueError('frozen optical geometry changed')
            task['support_pixels'] = int(meta['effective_support_pixels'])
            task['effective_area_um2'] = task['support_pixels'] * .25
            task['source_inputs_json'] = json.dumps([c.stamp(p) for p in inputs], sort_keys=True)
            task['source_fingerprint'] = c.digest(inputs[1]) + ':' + c.digest(inputs[5]) + ':' + c.digest(inputs[6])
        tasks.append(task)
        evidence.append({'patient_id': task['patient_id'], 'wsi_id': wsi, 'status': task['catalogue_status'],
                         'n_patches': int(task['n_patches']), 'missing': missing, 'patch_alignment': 'checked_during_parent_stage'})
    frame = pd.DataFrame(tasks)
    if int(frame.n_patches.sum()) != 4769793: raise ValueError('unexpected full-cohort patch count')
    frame.to_csv(c.MANIFEST / 'tasks_356.tsv', sep='\t', index=False)
    pd.DataFrame(exclusions).to_csv(c.MANIFEST / 'excluded_patients.tsv', sep='\t', index=False)
    shutil.copyfile(sources / 'v16_3o_fixed_baseline_motif_catalogue_v1/regression_windows_36.tsv', c.MANIFEST / 'regression_windows_36.tsv')
    c.write_json(c.MANIFEST / 'engineering_selections.json', {'namespace': c.RUN_ID, 'frozen': True,
        'registered_before_catalogue': True, 'primary_selection': False,
        'rules': [{'selection_id': v + '__' + str(n), 'view': v, 'node_count': n}
                  for v in ('contact_only', 'proximity_only', 'typed_union') for n in (2, 3)]})
    fresh = frame[~frame.old_catalogue_available].sort_values(['n_patches', 'wsi_id'])
    ordered = [fresh.iloc[len(fresh)//2].wsi_id, fresh.iloc[len(fresh)//4].wsi_id,
               fresh.iloc[(3*len(fresh))//4].wsi_id]
    ordered += [w for w in frame.wsi_id if w not in ordered]
    c.write_json(c.MANIFEST / 'production_order.json', {'rule': 'new median, Q1, Q3 by fixed patch count; then frozen development order',
                 'wsi_ids': ordered, 'first_whole_new_wsi': ordered[0], 'outcomes_used': False})
    names = ('tasks_356.tsv', 'excluded_patients.tsv', 'regression_windows_36.tsv', 'engineering_selections.json', 'production_order.json')
    c.write_json(c.MANIFEST / 'input_lock.json', {'namespace': c.RUN_ID, 'UTC': c.now(),
        'sha256': {name: c.digest(c.MANIFEST / name) for name in names}, 'upstream': {str(p): c.digest(p) for p in (devpath, sourcepath)},
        'old_large_caches_rehashed': False, 'OS_accessed': False})
    result = {'status': 'checked', 'patients': 356, 'WSIs': 356, 'patches': 4769793,
              'input_available': sum(t['catalogue_status'] == 'planned' for t in tasks),
              'input_missing': sum(t['catalogue_status'] == 'input_missing' for t in tasks), 'tasks': evidence}
    c.write_json(c.MANIFEST / 'input_coverage.json', result)
    return result

def parent_components(patch_ids, states, edges):
    """Global same-S positive-contact components; includes isolated patches."""
    n = len(patch_ids)
    roots = np.arange(n, dtype=np.int64)
    def root(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = int(roots[i])
        return i
    for a, b in edges:
        a, b = int(a), int(b)
        if not 0 <= a < n or not 0 <= b < n: raise ValueError('contact index outside source mapping')
        if states[a] == states[b]:
            x, y = root(a), root(b)
            if x != y: roots[max(x, y)] = min(x, y)
    groups = {}
    for i in range(n): groups.setdefault(root(i), []).append(i)
    canonical = sorted((min(str(patch_ids[i]) for i in members), members) for members in groups.values())
    labels = np.empty(n, np.int32)
    for rid, (_, members) in enumerate(canonical): labels[members] = rid
    # Independent sparse undirected CC checks all source contact decisions.
    accepted = [(int(a), int(b)) for a, b in edges if states[int(a)] == states[int(b)]]
    if accepted:
        ab = np.asarray(accepted).T
        graph = coo_matrix((np.ones(len(accepted)), (ab[0], ab[1])), shape=(n, n))
        count, independent = connected_components(graph, directed=False)
    else: count, independent = n, np.arange(n)
    pairs = set(zip(map(int, labels), map(int, independent)))
    if len(pairs) != count or count != len(canonical): raise AssertionError('independent parent partition mismatch')
    return labels, [v[0] for v in canonical]

def build_parents(context):
    task = dict(context.task)
    output = context.directory / 'parents'
    receipt = output / 'complete.json'
    for source in json.loads(task['source_inputs_json']):
        if c.stamp(source['path']) != source: raise ValueError('frozen input changed: ' + source['path'])
    if receipt.exists():
        if c.read_json(receipt)['source_fingerprint']!=task['source_fingerprint']:
            raise ValueError('parent receipt input fingerprint differs')
        return TaskContext.from_id(task['task_id'])
    prepared = Path(task['prepared_dir'])
    frame = pd.read_parquet(prepared / 'valid_patch_support.parquet').reset_index(drop=True)
    assigned = pd.read_parquet(task['assignment_path'])
    if frame.patch_id.duplicated().any() or assigned.patch_id.duplicated().any(): raise ValueError('duplicate patch_id')
    if set(frame.patch_id) != set(assigned.patch_id): raise ValueError('assignment/prepared patch identity mismatch')
    aligned = assigned.set_index('patch_id').loc[frame.patch_id]
    for field in ('global_grid_row', 'global_grid_column'):
        if not np.array_equal(frame[field], aligned[field]): raise ValueError('grid join mismatch')
    if set(aligned.dictionary_id) != {c.DICTIONARY} or set(aligned.assignment_contract_id) != {c.ASSIGNMENT}:
        raise ValueError('representation changed')
    if set(frame.wsi_id) != {task['wsi_id']} or set(frame.patient_id) != {task['patient_id']}:
        raise ValueError('source identity mismatch')
    states = aligned.probe_state.to_numpy()
    if not np.isfinite(states).all() or not np.equal(states, states.astype(int)).all() or np.any((states < 0) | (states >= 20)):
        raise ValueError('unknown/invalid frozen state')
    contacts = pd.read_parquet(prepared / 'actual_patch_contacts.parquet')
    if (contacts.length_um <= 0).any() or not np.equal(contacts.length_um * 2, np.rint(contacts.length_um * 2)).all():
        raise ValueError('contact is not a positive exact half-micron edge length')
    edges = contacts[['patch_a', 'patch_b']].to_numpy(np.int64)
    labels, canonical = parent_components(frame.patch_id.to_numpy(), states, edges)
    from ..v16_3.spatial import PackedSupport
    support = PackedSupport.open(task['acquisition_dir'])
    if support.origin != (0., 0.): raise ValueError('baseline origin changed')
    # One patch at a time: independent exact area/bbox and four boundary masks.
    boundary = np.empty((len(frame), 4, 224), bool)
    bbox = [10**18, 10**18, -1, -1]
    for i, row in enumerate(frame.itertuples()):
        rr, cc = int(row.global_grid_row), int(row.global_grid_column)
        mask = support.patch(rr, cc)
        if int(mask.sum()) != int(row.effective_support_pixels): raise AssertionError('cached D area mismatch')
        yy, xx = np.nonzero(mask)
        if not len(xx): raise ValueError('positive prepared patch has empty D')
        bbox = [min(bbox[0], cc*224+int(xx.min())), min(bbox[1], rr*224+int(yy.min())),
                max(bbox[2], cc*224+int(xx.max())+1), max(bbox[3], rr*224+int(yy.max())+1)]
        boundary[i] = [mask[:,0], mask[:,-1], mask[0], mask[-1]]
    lookup = {(int(r.global_grid_row), int(r.global_grid_column)): i for i,r in enumerate(frame.itertuples())}
    actual = {}
    for (rr, cc), a in lookup.items():
        for pos, sa, sb in (((rr, cc+1), 1, 0), ((rr+1, cc), 3, 2)):
            b = lookup.get(pos)
            if b is not None:
                length = int(np.count_nonzero(boundary[a,sa] & boundary[b,sb]))
                if length: actual[a,b] = length
    cached = {(int(r.patch_a), int(r.patch_b)): int(round(r.length_um*2)) for r in contacts.itertuples()}
    if cached != actual or len(cached) != len(contacts): raise AssertionError('positive D boundary contacts differ from cache')
    output.mkdir(parents=True, exist_ok=True)
    if task['old_parent_mapping']:
        old = pd.read_parquet(task['old_parent_mapping']).set_index('patch_id').loc[frame.patch_id]
        pairs = pd.DataFrame({'new': labels, 'old': old.region_id.to_numpy()}).drop_duplicates()
        if pairs.new.duplicated().any() or pairs.old.duplicated().any() or not np.array_equal(old.final_global_state, states):
            raise AssertionError('old three WSI parent semantic partition differs')
        pairs.to_csv(output / 'old_parent_semantic_map.tsv', sep='\t', index=False)
        remap = dict(zip(pairs.new, pairs.old))
        labels = np.asarray([remap[v] for v in labels], np.int32)
    frame['patch_index'] = np.arange(len(frame), dtype=np.int32)
    frame['region_id'], frame['final_global_state'] = labels, states.astype(np.int8)
    frame['source_feature_row'] = aligned.feature_row.to_numpy() if 'feature_row' in aligned else -1
    regions = frame.groupby('region_id', sort=True).agg(final_global_state=('final_global_state','first'),
        effective_support_pixels=('effective_support_pixels','sum'), patch_count=('patch_id','size'), canonical_patch_id=('patch_id','min')).reset_index()
    if int(regions.effective_support_pixels.sum()) != int(task['support_pixels']): raise AssertionError('parent D conservation')
    frame.to_parquet(output / 'patch_region_mapping.parquet', index=False)
    regions.to_parquet(output / 'regions.parquet', index=False)
    xmin,ymin,xmax,ymax = bbox
    imin,imax = (xmin-672)//448+1, (xmax+223)//448
    jmin,jmax = (ymin-672)//448+1, (ymax+223)//448
    windows = [{'task_id': task['task_id'], 'window_id': task['patient_id'] + f'__i{i}_j{j}', 'i': i, 'j': j,
                'x0_px': -224+448*i, 'y0_px': -224+448*j, 'x1_px': 672+448*i, 'y1_px': 672+448*j}
               for i in range(imin,imax+1) for j in range(jmin,jmax+1)]
    task.update(parent_region_dir=str(output), parent_patch_mapping=str(output / 'patch_region_mapping.parquet'),
                expected_parents=len(regions), expected_windows=len(windows), support_bbox_px_json=json.dumps(bbox),
                window_bounds_index_json=json.dumps([imin,jmin,imax,jmax]), output_dir=str(context.directory))
    context.manifest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(windows).to_csv(context.manifest / 'windows.tsv', sep='\t', index=False)
    c.write_json(context.manifest / 'resolved_task.json', task)
    c.write_json(receipt, {'status': 'complete', 'namespace': c.RUN_ID, 'source_fingerprint': task['source_fingerprint'],
        'patches': len(frame), 'parents': len(regions), 'D_area_px': int(task['support_pixels']),
        'independent_sparse_components': 'passed', 'all_cached_D_areas_and_contacts': 'passed',
        'parent_id_policy': 'canonical minimum patch key; old three IDs preserved via bijective semantic map',
        'patch_index_role': 'prepared source row, never feature_row', 'bbox_px': bbox, 'windows': len(windows), 'UTC': c.now()})
    return TaskContext(task)
