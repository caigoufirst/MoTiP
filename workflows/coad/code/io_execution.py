"""Opt-in I/O execution adapter; no alteration of frozen scientific modules."""
import fcntl
import json
import os
import time
from pathlib import Path
import numpy as np
from local_method.runtime import *
from shared_source_attestation import attested, unchanged, verify_artifact
from inmemory_coarse import label_free_basis, measure_in_memory

_installed = False


def required_payload(receipt, path):
    found = [a for a in receipt['artifacts'] if Path(a['path']) == Path(path)]
    if len(found) != 1:
        raise ValueError('Consumed payload absent/duplicated in completion receipt: ' + str(path))
    verify_artifact(found[0])


def compact_identity(d, row, proof):
    return dict(dictionary_receipt=artifact(d['directory']/'COMPLETE.json'),
                feature_receipt=proof['receipts']['features'], scope_id=d['scope_id'],
                provider_sha256=sha(WORK/'code/local_method/feature_provider.py'),
                geometry_receipt=proof['receipts']['patch_geometry_v2'],
                storage_contract='deep_backbone_complete_compact_features_v2',
                compact_code=artifact(WORK/'code/local_method/compact_cache.py'))


def dense_cached(d, row, proof):
    """Verify consumed coarse inputs and provenance, defer unused graph reads.

    This is not a claim that unused graph chunks were revalidated. A subsequent
    actual graph/full-state consumer still runs its original complete checks.
    """
    root = WORK/'datasets/representations'/d['id']/row['file_id']
    rp = root/'measurement/COARSE_COMPLETE.json'
    if not rp.exists(): return None
    assignment_rp = root/'ASSIGNMENT_COMPLETE.json'
    ar = read(assignment_rp)
    ai = dict(dictionary_receipt=artifact(d['directory']/'COMPLETE.json'),
              feature_receipt=proof['receipts']['features'], code_sha256=sha(WORK/'code/local_method/dictionary.py'))
    if not reusable(assignment_rp, ai): raise ValueError('Invalid committed assignment')
    with np.load(root/'assignment.npz', allow_pickle=False) as z:
        assignment = {k:z[k] for k in z.files}
    prp = root/'parents/COMPLETE.json'; pr = read(prp)
    pi = dict(support_receipt_sha256=proof['receipts']['support']['sha256'],
              labels_sha256=array_sha(assignment['labels'].astype(np.int8)), representation_id=d['id'],
              adapter_sha256=sha(WORK/'code/local_method/graph_build.py'),
              parent_source_sha256=sha(WORK/'code/local_method/parent_core.py'))
    if not pr.get('passed') or pr['input'] != pi: raise ValueError('Parent identity changed')
    required_payload(pr, root/'parents/task.json')
    task = read(root/'parents/task.json')
    wrp = root/'windows/COMPLETE.json'; wr = read(wrp)
    wi = dict(parent_receipt=artifact(prp), cache_receipt=proof['receipts']['patch_geometry_v2'],
              adapter_sha256=sha(WORK/'code/local_method/reusable_geometry.py'),
              enumeration_sha256=sha(WORK/'code/local_method/motif_core.py'), relation_overrides=[])
    if not wr.get('passed') or wr['input'] != wi: raise ValueError('Window provenance changed')
    r = read(rp); mi = r['input']['measurement']
    current = dict(mi, window_receipt_sha256=sha(wrp), parent_receipt_sha256=sha(prp),
                   adapter_sha256=sha(WORK/'code/local_method/full_measurement.py'),
                   native_kernel_sha256=sha(WORK/'code/local_method/native/graph_kernel.so'))
    if not r.get('passed') or mi != current or r['input']['binding_sha256'] != sha(WORK/'code/local_method/measurement_binding.py'):
        raise ValueError('Coarse model input source identity changed')
    required_payload(r, root/'measurement/coarse_measurements.json')
    summary = read(root/'measurement/coarse_measurements.json')
    if not unchanged(proof['source_stamps']): raise ValueError('Source changed during cached read')
    return dict(root=root, task=task, summary=summary, receipt=artifact(rp), assignment=assignment,
                dictionary_id=d['id'], verification='consumed_coarse_input_and_provenance; graph_payload_revalidation_deferred_to_graph_use')


def compact_cached(root, ip):
    from local_method.compact_cache import load
    rp = root/'COMPLETE.json'
    if not rp.exists(): return None
    if not reusable(rp, ip): raise ValueError('Committed compact measurement corrupted or identity changed')
    summary, assignment = load(root)
    return dict(root=root, summary=summary, assignment=assignment, receipt=artifact(rp),
                dictionary_id=ip['dictionary_receipt']['path'].split('/')[-2], kind='compact_backbone_input')


def new_compact(d, row, proof, root, ip, gate):
    from local_method.dictionary import patch_assignment
    from local_method.compact_cache import write
    start = time.monotonic()
    root.mkdir(parents=True, exist_ok=True)
    with (root/'run.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        old = compact_cached(root, ip)
        if old is not None: return old, {'concurrent_verified_cache_read': time.monotonic()-start}
        basis, basis_receipt = label_free_basis(row, proof)
        phases = {'shared_basis': time.monotonic()-start}; tick = time.monotonic()
        feature = WORK/'datasets/features'/row['file_id']/'x112_l2.float64.npy'
        assignment = patch_assignment(np.load(feature, mmap_mode='r', allow_pickle=False), d['values'], verify_distances=True)
        phases['patch_assignment'] = time.monotonic()-tick
        result = measure_in_memory(row, assignment['labels'], basis)
        phases.update(result['phase_seconds']); tick = time.monotonic()
        if not unchanged(proof['source_stamps']): raise ValueError('Source changed during new measurement')
        arts = write(result['summary'], assignment, root)
        manifest = dict(source=ip, at=now(), label_free_basis=basis_receipt,
                        graph_fingerprints=result['fingerprints'],
                        graph_objects_materialized_on_disk=False, no_existing_asset_retired=True,
                        exact_reconstruction='Original embeddings + training dictionary + label-free geometry; no encoder rerun',
                        assignment_validation=dict(independent_longdouble_verified=assignment['independent_longdouble_verified'],
                                                   max_distance_error=assignment['max_distance_error']),
                        producer_files=[artifact(__file__), artifact(WORK/'code/inmemory_coarse.py'),
                                        artifact(WORK/'code/shared_source_attestation.py')],
                        independent_recomputation_gate=artifact(gate))
        atomic_json(root/'REGENERATION_MANIFEST.json', manifest)
        if not unchanged(proof['source_stamps']): raise ValueError('Source changed before compact commit')
        atomic_json(root/'COMPLETE.json', dict(passed=True, at=now(), input=ip,
                    artifacts=arts+[artifact(root/'REGENERATION_MANIFEST.json')], all_coarse_coordinates_retained=True,
                    AP_not_consumed_by_this_training_scope=True, execution_only_producer='inmemory_coarse_v1'))
        phases['compact_commit'] = time.monotonic()-tick
        return compact_cached(root, ip), phases


def install(gate):
    global _installed
    if _installed: return
    from local_method.feature_provider import FeatureProvider
    original = FeatureProvider.physical

    def physical(self, tr, index, *, full=False):
        self.demand_plan.require(tr, [index])
        if full: return original(self, tr, index, full=True)
        room(); start, cpu = time.monotonic(), time.process_time()
        d = self.dictionary(tr); row = self.rows[int(index)]
        phases = {}; status = 'technical_failure'; path = 'unresolved'
        # Unfinished old dense graphs must resume their existing per-chunk work.
        dense = WORK/'datasets/representations'/d['id']/row['file_id']
        compact = WORK/'datasets/compact_backbone_inputs_v2'/d['id']/row['file_id']
        if (d['scope_id'] in self.full_scopes and not (dense/'measurement/COARSE_COMPLETE.json').exists()) or (
            d['scope_id'] not in self.full_scopes and not (compact/'COMPLETE.json').exists() and dense.exists()):
            return original(self, tr, index, full=False)
        try:
            tick = time.monotonic(); proof = attested(row); phases['source_attestation'] = time.monotonic()-tick
            tick = time.monotonic()
            if d['scope_id'] in self.full_scopes:
                path = 'fast_committed_dense_coarse'; result = dense_cached(d, row, proof)
                if result is None: raise ValueError('Committed input disappeared')
                status = 'verified_cache_read'
            else:
                ip = compact_identity(d, row, proof); result = compact_cached(compact, ip)
                if result is None:
                    path = 'new_in_memory_coarse'; result, detail = new_compact(d, row, proof, compact, ip, gate)
                    phases.update(detail); status = 'new_measurement'
                else:
                    path = 'fast_committed_compact'; status = 'verified_cache_read'
            phases['coarse_consumption'] = time.monotonic()-tick
            if not unchanged(proof['source_stamps']): raise ValueError('Source changed while consuming input')
            return result
        except BaseException:
            status = 'technical_failure'; raise
        finally:
            record = dict(at=now(), pid=os.getpid(), scope_id=d['scope_id'], dictionary_id=d['id'],
                          patient_id=row['patient_id'], full=False, status=status, execution_path=path,
                          wall_seconds=time.monotonic()-start, cpu_seconds=time.process_time()-cpu,
                          phases={k:dict(calls=1,wall_seconds=v) for k,v in phases.items()},
                          demand_identity=self.demand_plan.identity)
            with self.execution_profile.open('a') as h: h.write(json.dumps(record,sort_keys=True)+'\n')
    FeatureProvider.physical = physical
    _installed = True


def activate(policy_path):
    p = read(policy_path)
    if not p.get('frozen') or p.get('scientific_changes') is not False:
        raise ValueError('Frozen engineering-only I/O policy required')
    for a in p['adapter_files'] + p['validations'] + p['previous_policies'] + [p['analysis_lock']]:
        if artifact(a['path']) != a: raise ValueError('I/O policy asset changed: '+a['path'])
    for a in p['validations']:
        if not read(a['path']).get('passed'): raise ValueError('I/O validation did not pass')
    install(p['numerical_gate'])
    atomic_json(WORK/'audit/io_execution/bootstrap'/(str(os.getpid())+'.json'),
                dict(passed=True, at=now(), policy=artifact(policy_path), pid=os.getpid()))
