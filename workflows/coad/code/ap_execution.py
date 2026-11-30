"""Lossless AP storage and consumed-input reuse, without scientific changes."""
from local_method.runtime import *
from contextvars import ContextVar
import functools
import time
from shared_source_attestation import attested, unchanged
from io_execution import dense_cached, required_payload
from source_digest_seed import prime

_training = ContextVar('coad_complete_training_input', default=False)
_installed = False


def full_cached(d, row, proof):
    root = WORK/'datasets/representations'/d['id']/row['file_id']
    rp = root/'measurement/COMPLETE.json'
    if not rp.exists():
        return None
    result = dense_cached(d, row, proof)
    if result is None:
        raise ValueError('Complete AP state without complete coarse input')
    r = read(rp)
    expected = read(root/'measurement/COARSE_COMPLETE.json')['input']['measurement']
    if not r.get('passed') or r.get('input') != expected or r.get('patient_id') != row['patient_id']:
        raise ValueError('Complete training measurement identity changed')
    required_payload(r, root/'measurement/measurements.json')
    required_payload(r, root/'measurement/loci.parquet')
    required_payload(r, root/'measurement/loci.json')
    if read(root/'measurement/loci.json')['input'] != expected:
        raise ValueError('Training loci provenance differs')
    parent = read(root/'parents/COMPLETE.json')
    for name in ('patch_region_mapping.parquet', 'windows.parquet'):
        required_payload(parent, root/'parents'/name)
    summary = read(root/'measurement/measurements.json')
    if object_sha(result['summary']) != object_sha({k: summary[k] for k in result['summary']}):
        raise ValueError('Coarse and full model inputs disagree')
    if not unchanged(proof['source_stamps']):
        raise ValueError('Source changed during complete training input read')
    result.update(summary=summary, receipt=artifact(rp),
                  verification='all_consumed_training_inputs_and_provenance; unused_graph_AP_instance_payloads_checked_on_graph_use')
    return result


def materialize_required(job):
    from local_method import provider_pool
    tr, index, full = job
    token = _training.set(bool(full))
    try:
        result = provider_pool._provider.physical(tr, index, full=full)
        return index, result['summary'], result['receipt']['sha256']
    finally:
        _training.reset(token)


def install():
    global _installed
    if _installed:
        return
    from local_method import feature_provider as fp, full_measurement as fm, state_store, training_panel, complete_model
    import demand_execution
    import packed_ap_measurement
    fp.measure = demand_execution.timed(packed_ap_measurement.measure, 'measure')
    fm.measure = packed_ap_measurement.measure
    state_store.measure = packed_ap_measurement.measure
    cls = fp.FeatureProvider
    original = cls.physical
    original_summaries = cls.full_summaries
    original_select = training_panel.select_panel

    @functools.wraps(original)
    def physical(self, tr, index, *, full=False):
        if not full:
            return original(self, tr, index, full=False)
        start, cpu = time.monotonic(), time.process_time()
        room();self.demand_plan.require(tr, [index])
        row = self.rows[int(index)]
        proof = attested(row)
        prime(proof)
        if not _training.get():
            return original(self, tr, index, full=True)
        d = self.dictionary(tr)
        result = full_cached(d, row, proof)
        if result is None:
            return original(self, tr, index, full=True)
        record = dict(at=now(), pid=os.getpid(), scope_id=d['scope_id'], dictionary_id=d['id'],
                      patient_id=row['patient_id'], full=True, status='verified_cache_read',
                      execution_path='fast_committed_full_training_input',
                      wall_seconds=time.monotonic()-start, cpu_seconds=time.process_time()-cpu,
                      phases={}, demand_identity=self.demand_plan.identity)
        with self.execution_profile.open('a') as handle:
            handle.write(json.dumps(record, sort_keys=True)+'\n')
        return result

    @functools.wraps(original_select)
    def select(*args, **kwargs):
        token = _training.set(True)
        try:
            return original_select(*args, **kwargs)
        finally:
            _training.reset(token)

    @functools.wraps(original_summaries)
    def summaries(*args, **kwargs):
        token = _training.set(True)
        try:
            return original_summaries(*args, **kwargs)
        finally:
            _training.reset(token)

    cls.physical, cls.full_summaries = physical, summaries
    training_panel.select_panel = complete_model.select_panel = select
    demand_execution.materialize_required = materialize_required
    _installed = True


def activate(policy_path):
    p = read(policy_path)
    if not p.get('frozen') or p.get('scientific_changes') is not False:
        raise ValueError('Frozen AP engineering policy required')
    for a in p['adapter_files'] + p['validations'] + p['previous_policies'] + [p['analysis_lock']]:
        if artifact(a['path']) != a:
            raise ValueError('AP execution policy asset changed: '+a['path'])
    for a in p['validations']:
        if not read(a['path']).get('passed'):
            raise ValueError('AP execution validation did not pass')
    install()
    from source_digest_seed import install_reporter
    install_reporter(policy_path)
    atomic_json(WORK/'audit/ap_execution/bootstrap'/(str(os.getpid())+'.json'),
                dict(passed=True, at=now(), policy=artifact(policy_path), pid=os.getpid()))
