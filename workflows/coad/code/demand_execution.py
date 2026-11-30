"""Bounded scheduling adapter; frozen scientific modules remain byte-identical.

Global row indices stay stable for nested model code. Unneeded rows are marked
UNMEASURED, never physically saved or counted as completed measurements. Finite
matrix padding supports the original vectorized transforms; fitting and explicit
prediction consumers are guarded, and unused returned eta values become NaN.
"""
from collections import OrderedDict
from contextvars import ContextVar
from pathlib import Path
import functools
import json
import os
import sys
import time

_phase = ContextVar('coad_measurement_phase', default=None)
_installed = False


def empty_summary():
    return dict(coarse_keys=[], coarse_counts=[], area_counts=[], coverage=[], concentration=[],
                area_totals=[0.] * 180, valid_fraction=[0.] * 180, root_empty=[1.] * 180,
                area_mm2=1., total_support_pixels=0, AP_all_counts={}, type_counts={}, opportunities=[0, 0, 0],
                measurement_status='UNMEASURED_INDEX_PADDING_NOT_A_PHYSICAL_STATE')


def bind_required(provider, tr, measurements, dictionary_id, *, purpose='formal_training'):
    import numpy as np
    from local_method.measurement_binding import bind_coarse
    from local_method.runtime import object_sha
    needed = provider.demand_plan.rows(tr)
    n = len(provider.patient_ids)
    summaries = [empty_summary() for _ in range(n)]
    ids = ['UNMEASURED:' + provider.demand_plan.entry(tr)['scope_id'] + ':' + p for p in provider.patient_ids]
    seen = set()
    for i, summary, receipt in measurements:
        i = int(i)
        if i not in needed or i in seen:
            raise ValueError('Duplicate or unregistered measurement result')
        summaries[i], ids[i] = summary, receipt
        seen.add(i)
    if seen != set(needed):
        raise ValueError('Required measurement missing; no zero-fill fallback')
    data = bind_coarse(provider.patient_ids, provider.patients, provider.y, summaries, tr,
                       dictionary_id, ids, purpose=purpose)
    data.measured_rows = np.zeros(n, bool)
    data.measured_rows[list(needed)] = True
    data.measurement_demand_identity = provider.demand_plan.identity
    data.unmeasured_rows_are_index_padding = True
    data.verify_scope(tr)
    return data


def assert_measured(data, rows):
    import numpy as np
    rr = np.asarray(rows, int)
    if (rr < 0).any() or (rr >= len(data.patient_ids)).any():
        raise ValueError('Patient row outside cohort')
    mask = getattr(data, 'measured_rows', None)
    if mask is not None and not np.all(mask[rr]):
        raise ValueError('Attempt to fit or predict UNMEASURED index padding')
    if any(str(data.measurement_ids[int(i)]).startswith('UNMEASURED:') for i in rr):
        raise ValueError('Missing physical measurement receipt')


def install_guards():
    """Install before consumers bind aliases; update any existing local aliases."""
    import numpy as np
    from local_method import backbone_fit as bf
    from local_method import backbone_ledger as bl
    if getattr(bf, '_demand_guards_installed', False):
        return
    original_verify = bf.ScopeData.verify_scope

    @functools.wraps(original_verify)
    def verify(data, tr):
        assert_measured(data, tr)
        return original_verify(data, tr)

    bf.ScopeData.verify_scope = verify
    replacements = {}
    for old in (bf.tissue_predict, bf.ct_predict, bl.raw_contributions):
        def make_predict(fn):
            @functools.wraps(fn)
            def predict(data, bundle, rows):
                assert_measured(data, rows)
                return fn(data, bundle, rows)
            return predict
        replacements[old] = make_predict(old)
    old_fit = bf.tissue_fit

    @functools.wraps(old_fit)
    def fit(data, tr, **kw):
        assert_measured(data, tr)
        bundle, eta = old_fit(data, tr, **kw)
        if hasattr(data, 'measured_rows'):
            eta = eta.copy()
            eta[~data.measured_rows] = np.nan
            bundle['measured_rows'] = data.measured_rows.copy()
            bundle['measurement_demand_identity'] = data.measurement_demand_identity
        return bundle, eta

    replacements[old_fit] = fit
    old_ct_fit = bf.ct_fit

    @functools.wraps(old_ct_fit)
    def fit_ct(provider, tr, **kw):
        bundle, eta = old_ct_fit(provider, tr, **kw)
        data = provider(tr)
        if hasattr(data, 'measured_rows'):
            eta = eta.copy()
            eta[~data.measured_rows] = np.nan
            bundle['measured_rows'] = data.measured_rows.copy()
            bundle['measurement_demand_identity'] = data.measurement_demand_identity
        return bundle, eta

    replacements[old_ct_fit] = fit_ct
    for name, module in list(sys.modules.items()):
        if name.startswith('local_method.') and module is not None:
            for key, value in list(vars(module).items()):
                if callable(value):
                    try:
                        if value in replacements:
                            setattr(module, key, replacements[value])
                    except TypeError:
                        pass
    bf._demand_guards_installed = True


def timed(fn, name):
    @functools.wraps(fn)
    def call(*args, **kwargs):
        current = _phase.get()
        if current is None:
            return fn(*args, **kwargs)
        start, cpu = time.monotonic(), time.process_time()
        try:
            return fn(*args, **kwargs)
        finally:
            item = current.setdefault(name, dict(calls=0, wall_seconds=0., cpu_seconds=0.))
            item['calls'] += 1
            item['wall_seconds'] += time.monotonic() - start
            item['cpu_seconds'] += time.process_time() - cpu
    return call


def materialize_required(job):
    from local_method import provider_pool
    tr, index, full = job
    p = provider_pool._provider.physical(tr, index, full=full)
    return index, p['summary'], p['receipt']['sha256']


def install_provider(plan, options):
    import numpy as np
    from local_method import feature_provider as fp
    from local_method.runtime import WORK, atomic_json, artifact, log, now, room, object_sha
    cls = fp.FeatureProvider
    original_init, original_physical = cls.__init__, cls.physical

    def initialize(self, lock_path=None, workers=0):
        original_init(self, lock_path, workers=0)
        if self.patient_ids != plan.patient_ids:
            raise ValueError('Execution demand cohort/order mismatch')
        self.demand_plan = plan
        self.workers = int(options['workers_per_fold']) if workers else 0
        self.execution_cache_bytes = 0
        self.execution_cache_sizes = {}
        self.execution_cache_hits = 0
        self.execution_cache_misses = 0
        self.execution_profile = WORK/'audit/measurement_execution'/(str(os.getpid()) + '.jsonl')
        self.execution_profile.parent.mkdir(parents=True, exist_ok=True)
        self.execution_cache_limit = int(options['scope_cache_bytes_per_fold'])
        self.execution_cache_scopes = int(options['scope_cache_max_scopes'])
        if workers:
            try:
                fold = int(sys.argv[sys.argv.index('--fold') + 1])
            except (ValueError, IndexError):
                raise ValueError('Parallel demand provider requires an explicit outer fold')
            cores = options['fold_cpu_affinity'][str(fold)]
            os.sched_setaffinity(0, set(cores))

    def batch(self, tr, *, full=False):
        room()
        self.dictionary(tr)
        needed = self.demand_plan.rows(tr)
        if self.workers < 2:
            for i in needed:
                p = self.physical(tr, i, full=full)
                yield i, p['summary'], p['receipt']['sha256']
            return
        if self.pool is None:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            from local_method.provider_pool import initialize as pool_initialize
            self.pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=multiprocessing.get_context('spawn'),
                                            initializer=pool_initialize, initargs=(str(self.lock_path),))
        jobs = [(list(map(int, tr)), i, full) for i in needed]
        yield from self.pool.map(materialize_required, jobs, chunksize=1)

    def physical(self, tr, index, *, full=False):
        self.demand_plan.require(tr, [index])
        room()
        start, cpu = time.monotonic(), time.process_time()
        d = self.dictionary(tr)
        row = self.rows[int(index)]
        if d['scope_id'] in self.full_scopes:
            receipt = WORK/'datasets/representations'/d['id']/row['file_id']/'measurement'/('COMPLETE.json' if full else 'COARSE_COMPLETE.json')
        else:
            receipt = WORK/'datasets/compact_backbone_inputs_v2'/d['id']/row['file_id']/'COMPLETE.json'
        already = receipt.exists()
        phases = {}
        token = _phase.set(phases)
        status = 'technical_failure'
        try:
            result = original_physical(self, tr, index, full=full)
            status = 'verified_cache_read' if already else 'new_measurement'
            return result
        finally:
            _phase.reset(token)
            record = dict(at=now(), pid=os.getpid(), scope_id=d['scope_id'], dictionary_id=d['id'], patient_id=row['patient_id'],
                          full=full, status=status, wall_seconds=time.monotonic()-start, cpu_seconds=time.process_time()-cpu,
                          phases=phases, demand_identity=plan.identity)
            with self.execution_profile.open('a') as handle:
                handle.write(json.dumps(record, sort_keys=True) + '\n')

    def call(self, tr):
        scope, _ = self.scope(tr)
        if scope in self.data_cache:
            self.data_cache.move_to_end(scope)
            self.execution_cache_hits += 1
            return self.data_cache[scope]
        self.execution_cache_misses += 1
        d = self.dictionary(tr)
        needed = self.demand_plan.rows(tr)

        def results():
            for done, (i, summary, receipt) in enumerate(self.batch(tr), 1):
                log('training_scope_required_inputs', scope=scope, patient_id=self.rows[i]['patient_id'],
                    done=done, total=len(needed), full_cohort_n=len(self.rows), required_only=True)
                yield i, summary, receipt

        data = bind_required(self, tr, results(), d['id'])
        size = sum(v.nbytes for v in vars(data).values() if isinstance(v, np.ndarray))
        # Clinical table and immutable metadata are shared, not duplicated here.
        size += len(data.coarse_keys) * 256 + len(data.measurement_ids) * 256
        while self.data_cache and (len(self.data_cache) >= self.execution_cache_scopes or self.execution_cache_bytes+size > self.execution_cache_limit):
            old, _ = self.data_cache.popitem(last=False)
            self.execution_cache_bytes -= self.execution_cache_sizes.pop(old)
        if size <= self.execution_cache_limit:
            self.data_cache[scope] = data
            self.execution_cache_sizes[scope] = size
            self.execution_cache_bytes += size
        receipt_path = WORK/'audit/measurement_execution/scopes'/scope/'BOUND_INPUT.json'
        record = dict(passed=True, at=now(), scope_id=scope, dictionary_id=d['id'],
                      demand_identity=plan.identity, measurement_rows=list(needed),
                      measurement_ids=[data.measurement_ids[i] for i in needed],
                      unmeasured_rows_never_physical_states=True, training_rows=list(map(int, tr)),
                      schema_sha256=object_sha(data.coarse_keys), bound_array_bytes=size)
        # Scope is owned by one outer fold; resumed writes are auditing only.
        atomic_json(receipt_path, record)
        log('bound_scope_cache', scope=scope, resident_scopes=len(self.data_cache), bytes=self.execution_cache_bytes,
            hits=self.execution_cache_hits, misses=self.execution_cache_misses)
        return data

    def full_summaries(self, tr):
        values = [empty_summary() for _ in self.rows]
        seen = set()
        for i, summary, _ in self.batch(tr, full=True):
            if i in seen:
                raise ValueError('Duplicate full measurement')
            values[i] = summary
            seen.add(i)
        if seen != set(self.demand_plan.rows(tr)):
            raise ValueError('Incomplete demanded AP summaries')
        return values

    cls.__init__, cls.batch, cls.physical = initialize, batch, physical
    cls.__call__, cls.full_summaries = call, full_summaries
    for name in ('patch_assignment', 'parents', 'patch_pairs', 'windows_from_cache', 'coarse_only', 'measure'):
        setattr(fp, name, timed(getattr(fp, name), name))


def mark_panel_checkpoints(plan):
    from local_method import complete_model as cm
    original = cm.dump_pickle

    @functools.wraps(original)
    def dump(path, value):
        if isinstance(value, dict) and all(k in value for k in ('arrays', 'raw', 'state', 'training_rows')):
            value['measurement_rows'] = list(plan.rows(value['training_rows']))
            value['measurement_demand_identity'] = plan.identity
            value['unmeasured_rows_are_index_padding_not_observations'] = True
        return original(path, value)

    cm.dump_pickle = dump


def activate(policy_path):
    global _installed
    if _installed:
        return
    from local_method import runtime
    from measurement_demand import DemandPlan
    policy = runtime.read(policy_path)
    if not policy.get('frozen') or policy.get('scientific_changes') is not False:
        raise ValueError('Frozen execution-only policy required')
    for a in policy['adapter_files'] + policy['validations'] + [policy['manifest'], policy['analysis_lock']]:
        if runtime.artifact(a['path']) != a:
            raise ValueError('Execution policy input changed: ' + a['path'])
    for a in policy['validations']:
        if not runtime.read(a['path']).get('passed'):
            raise ValueError('Unpassed execution validation')
    # Support guard must precede FeatureProvider's imported geometry aliases.
    from local_method.support_guard import install
    install()
    plan = DemandPlan(runtime.read(policy['manifest']['path']))
    install_provider(plan, policy['options'])
    install_guards()
    mark_panel_checkpoints(plan)
    from local_method import formal_pipeline
    original_atomic = formal_pipeline.atomic_json

    def status_atomic(path, value):
        if Path(path).name.startswith('FORMAL_FOLD_') and isinstance(value, dict) and 'measurement_workers' in value:
            value = dict(value, measurement_workers=policy['options']['workers_per_fold'],
                         CPU_affinity=sorted(os.sched_getaffinity(0)), execution_policy=runtime.artifact(policy_path))
        return original_atomic(path, value)

    formal_pipeline.atomic_json = status_atomic
    runtime.atomic_json(runtime.WORK/'audit/measurement_execution/bootstrap'/(str(os.getpid())+'.json'),
                        dict(passed=True, at=runtime.now(), pid=os.getpid(), policy=runtime.artifact(policy_path), demand_identity=plan.identity))
    _installed = True
