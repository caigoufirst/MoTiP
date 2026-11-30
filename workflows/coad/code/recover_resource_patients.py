"""Resume resource-interrupted patients without changing the sealed algorithms.

This coordinator preserves failed summaries as versioned evidence, reuses every
committed physical/forward receipt, and reconciles a fold only after its original
worker releases the fold lease.  It never signals a CPU or GPU process.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import json
import os
import pickle
import shutil
import sys
import tarfile
import time
import traceback

WORK = Path('/ics/yixuandai/dyx/cross_cancer_runs/COAD_v1')
ROOT = WORK / 'audit/resource_recovery'
POLICY = WORK / 'locks/ENGINEERING_ERRATUM_RESOURCE_RECOVERY_V1.json'
PATIENTS = ((1, 'TCGA-SS-A7HO'), (4, 'TCGA-G4-6317'))


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def artifact(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.pending')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def resource_failures(status):
    failures = status.get('failures', [])
    return bool(failures) and all(
        f.get('error', '').startswith(('ResourceCheckpoint(', 'MemoryError('))
        for f in failures)


def waiting_check(check, resource_exception, *, sleep=time.sleep, report=None):
    """Wait only for the existing capacity exception; never suppress errors."""
    def wait():
        count = 0
        while True:
            try:
                result = check()
            except resource_exception as exc:
                count += 1
                if report:
                    report(dict(at=now(), waiting=True, waits=count, error=repr(exc)))
                sleep(15)
            else:
                if count and report:
                    report(dict(at=now(), waiting=False, waits=count, resources=result))
                return result
    return wait


def install_waiting_room():
    from local_method import runtime
    original = runtime.room
    wait = waiting_check(original, runtime.ResourceCheckpoint,
                         report=lambda r: write(ROOT / 'CAPACITY_WAIT.json', r))
    aliases = []
    for name, module in list(sys.modules.items()):
        if module is None:
            continue
        if name.startswith('local_method.') or name in {
                'packed_ap_measurement', 'io_execution', 'ap_execution',
                'dictionary_io', 'inmemory_coarse'}:
            if getattr(module, 'room', None) is original:
                module.room = wait
                aliases.append(name)
    runtime.room = wait
    write(ROOT / 'ROOM_WAIT_INSTALLED.json', dict(at=now(), aliases=aliases,
          original_runtime=artifact(runtime.__file__), thresholds_changed=False,
          behavior='Retry only original ResourceCheckpoint; all other errors propagate'))
    return wait


def preserve_incomplete(folder, destination):
    """Version unaccepted output; immutable state/forward/probe caches stay put."""
    folder, destination = Path(folder), Path(destination)
    if (folder / 'PATIENT_COMPLETE.json').exists():
        raise ValueError('Cannot revise a completed patient')
    status = read(folder / 'TASK_STATUS.json')
    if not resource_failures(status):
        raise ValueError('Recovery is restricted to documented resource interruptions')
    destination.mkdir(parents=True, exist_ok=False)
    copies = []
    paths = [p for p in folder.iterdir() if p.is_file() and p.name != 'run.lock']
    paths += list((folder / 'four_state').glob('*'))
    for p in paths:
        if not p.is_file():
            continue
        q = destination / p.relative_to(folder)
        q.parent.mkdir(parents=True, exist_ok=True)
        before = artifact(p)
        shutil.copyfile(p, q)
        if digest(q) != before['sha256']:
            raise ValueError('Failed recovery history copy')
        copies.append(dict(original=before, preserved=artifact(q)))
    identification = folder / 'identification'
    moved = []
    if identification.exists():
        for p in sorted(identification.iterdir()):
            if p.is_file():
                moved.append(dict(original=artifact(p), relative=str(p.relative_to(identification))))
        os.rename(identification, destination / 'identification')
        for item in moved:
            q = destination / 'identification' / item['relative']
            if digest(q) != item['original']['sha256']:
                raise ValueError('Preserved identification evidence changed')
            item['preserved'] = artifact(q)
    receipt = dict(at=now(), copies=copies, identification=moved,
                   reason='Patient incomplete due to resource checks; identification inputs gain previously missing states',
                   physical_states_moved=False, forwards_moved=False, input_probes_moved=False)
    write(destination / 'PRESERVATION.json', receipt)
    return destination / 'PRESERVATION.json'


def cache_inventory(patient, model_entry):
    paths = list((WORK / 'datasets/physical_states' / model_entry['dictionary_id'] / patient).glob('*/STATE_COMPLETE.json'))
    for model in model_entry['model_ids'].values():
        paths += list((WORK / 'results/forwards' / model / patient).glob('*/COMPLETE.json'))
    folder = WORK / 'results/patients' / ('fold_' + str(model_entry['fold'])) / patient
    paths += list((folder / 'ledgers').glob('*/*/COMPLETE.json'))
    paths += list((folder / 'input_probes').glob('*/COMPLETE.json'))
    return {str(p): artifact(p) for p in sorted(paths)}


def assert_retained(before):
    for path, item in before.items():
        if not Path(path).is_file() or artifact(path) != item:
            raise ValueError('Previously committed cache receipt changed: ' + path)


def repair_patient(provider, fold_number, patient, entry):
    from local_method.runtime import reusable, ResourceCheckpoint
    from local_method.patient_experiments import execute_patient
    from local_method.state_archive import archive_patient
    folder = WORK / 'results/patients' / ('fold_' + str(fold_number)) / patient
    patient_receipt = folder / 'PATIENT_COMPLETE.json'
    archived = WORK / 'results/state_archives' / ('fold_' + str(fold_number)) / patient / 'ARCHIVE_COMPLETE.json'
    done = ROOT / patient / 'COMPLETE.json'
    if done.exists():
        record = read(done)
        if record.get('passed') and reusable(patient_receipt, read(patient_receipt)['input']) and reusable(archived, read(archived)['input']):
            assert_retained(record['retained_receipts'])
            return record
        raise ValueError('Prior recovery completion failed verification')
    failure = read(folder / 'PATIENT_INCOMPLETE.json')
    design = Path(failure['input']['fold_design']['path']).parent
    if not reusable(design / 'COMPLETE.json', read(design / 'COMPLETE.json')['input']):
        raise ValueError('Frozen response-free design failed verification')
    model_path = entry['models_pickle']['path']
    if digest(model_path) != entry['models_pickle']['sha256']:
        raise ValueError('Frozen model checksum mismatch')
    with Path(model_path).open('rb') as f:
        models = pickle.load(f)
    if {k: m['model_id'] for k, m in models.items()} != entry['model_ids']:
        raise ValueError('Wrong frozen CT/T models')
    fold = provider.lock['scope_blueprint']['outer'][fold_number]
    index = provider.patient_ids.index(patient)
    if index not in fold['test'] or index in fold['train']:
        raise ValueError('Recovery patient does not belong to frozen heldout fold')
    before = cache_inventory(patient, entry)
    write(ROOT / patient / 'BEFORE.json', dict(at=now(), receipts=before))
    attempt = 0
    while True:
        provider_room = sys.modules['local_method.runtime'].room
        provider_room()
        attempt += 1
        stamp = now().replace(':', '-')
        history = ROOT / patient / 'history' / stamp
        if not patient_receipt.exists():
            with (folder / 'run.lock').open('a') as lease:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                preserved = preserve_incomplete(folder, history)
            write(ROOT / 'STATUS.json', dict(at=now(), stage='repair_patient', patient_id=patient,
                  fold=fold_number, attempt=attempt, history=str(preserved), completed=False))
        try:
            result = execute_patient(provider, models, fold, design, index)
            if not result['passed']:
                if not resource_failures(read(folder / 'TASK_STATUS.json')):
                    raise ValueError('Recovery exposed a non-resource patient failure')
                continue
            archive_patient(provider, models, fold, index, folder)
        except ResourceCheckpoint:
            provider_room()
            continue
        assert_retained(before)
        record = dict(passed=True, at=now(), patient_id=patient, fold=fold_number,
                      attempt_count=attempt, patient_receipt=artifact(patient_receipt),
                      archive_receipt=artifact(archived), retained_receipts=before,
                      previously_committed_receipts_unchanged=True,
                      frozen_design=artifact(design / 'COMPLETE.json'), model_ids=entry['model_ids'],
                      analysis_lock=artifact(provider.lock_path), scientific_algorithms_changed=False,
                      independent_C6_acceptance_pending=True, GPU_used=False)
        write(done, record)
        return record


def reconcile_fold(number):
    """Reconcile a finished fold, never race its still-running worker."""
    lease = (WORK / 'locks' / ('formal_fold_' + str(number) + '.lock')).open('a')
    try:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        path = WORK / 'audit/fold_completion' / ('fold_' + str(number) + '.json')
        if not path.exists():
            return False
        previous = read(path)
        if previous['passed']:
            return True
        lock = read(WORK / 'locks/ANALYSIS_LOCK.json')
        ids = lock['cohort']['included_patient_ids']
        fold = lock['scope_blueprint']['outer'][number]
        expected = [ids[i] for i in fold['test']]
        newly_repaired = []
        for failed in previous['failed_patients']:
            pid = failed['patient_id']
            if (number, pid) not in PATIENTS:
                raise ValueError('Unregistered failed patient requires diagnosis: ' + pid)
            rr = ROOT / pid / 'COMPLETE.json'
            if not rr.exists() or not read(rr).get('passed'):
                return False
            newly_repaired.append(pid)
        if set(previous['completed_patients']) | set(newly_repaired) != set(expected):
            raise ValueError('Fold patient accounting incomplete')
        bindings = []
        for pid in expected:
            pp = WORK / 'results/patients' / ('fold_' + str(number)) / pid / 'PATIENT_COMPLETE.json'
            ar = WORK / 'results/state_archives' / ('fold_' + str(number)) / pid / 'ARCHIVE_COMPLETE.json'
            p, a = read(pp), read(ar)
            if not (p['passed'] and a['passed'] and p['patient_id'] == pid and p['fold'] == number and a['input']['patient_receipt']['sha256'] == digest(pp)):
                raise ValueError('Patient/archive completion binding failed: ' + pid)
            bindings.append(dict(patient_id=pid, patient=artifact(pp), archive=artifact(ar)))
        folder = ROOT / 'fold_reconciliation' / ('fold_' + str(number))
        folder.mkdir(parents=True, exist_ok=True)
        status_path = WORK / 'audit' / ('FORMAL_FOLD_' + str(number) + '.json')
        for p in [path, status_path]:
            q = folder / ('before_' + p.name)
            if not q.exists():
                shutil.copyfile(p, q)
        record = dict(passed=True, at=now(), fold=number, repaired_patients=newly_repaired,
                      patient_bindings=bindings, original_worker_lease_released=True,
                      independent_acceptance_pending=True)
        write(folder / 'COMPLETE.json', record)
        updated = dict(previous, passed=True, at=now(), completed_patients=expected, failed_patients=[],
                       resource_recovery=artifact(folder / 'COMPLETE.json'))
        write(path, updated)
        status = read(status_path)
        status.update(updated)
        status.update(stage='fold_complete', pid=os.getpid())
        write(status_path, status)
        return True
    finally:
        lease.close()


def publish_evidence():
    out = Path('/ics/yixuandai/motif_cross_cancer/COAD_v1')
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'RESOURCE_RECOVERY_RECORDS.tar.gz'
    if target.exists():
        return
    tmp = target.with_name(target.name + '.pending')
    with tarfile.open(tmp, 'w:gz') as tar:
        for p in [Path(__file__), POLICY, WORK / 'audit/RESOURCE_RECOVERY_VALIDATION.json', ROOT]:
            tar.add(p, arcname=str(p.relative_to(WORK)))
    os.replace(tmp, target)
    write(out / 'RESOURCE_RECOVERY_RECORDS.json', dict(at=now(), archive=artifact(target),
          analysis_lock=artifact(WORK / 'locks/ANALYSIS_LOCK.json'), scientific_changes=False,
          description='Two resource-interrupted patients resumed with committed physical/forward states retained; original missing-input summaries preserved in history'))


def validate():
    """Isolated orchestration checks; no images, models, fits or real patients."""
    from local_method import runtime
    checks = []
    class Capacity(RuntimeError):
        pass
    calls, waits = [], []
    result = {'same_result': object()}
    def check():
        calls.append(1)
        if len(calls) < 3:
            raise Capacity('reserve')
        return result
    fn = waiting_check(check, Capacity, sleep=lambda sec: waits.append(sec))
    checks.append(dict(name='resource_wait_retries_until_original_check_passes', passed=fn() is result and len(calls) == 3 and waits == [15, 15]))
    def bad():
        raise ValueError('integrity')
    try:
        waiting_check(bad, Capacity, sleep=lambda _: None)()
    except ValueError:
        checks.append(dict(name='non_resource_errors_propagate', passed=True))
    fixture = WORK / 'audit/resource_recovery_validation' / now().replace(':', '-')
    patient = fixture / 'patient'
    patient.mkdir(parents=True)
    write(patient / 'TASK_STATUS.json', dict(failures=[dict(error="ResourceCheckpoint('reserve')")]))
    write(patient / 'PATIENT_INCOMPLETE.json', dict(passed=False))
    write(patient / 'identification/COMPLETE.json', dict(passed=True, technical_missing=True))
    write(patient / 'input_probes/CT/COMPLETE.json', dict(passed=True, sentinel='retained'))
    sentinel = artifact(patient / 'input_probes/CT/COMPLETE.json')
    preserve_incomplete(patient, fixture / 'history')
    checks.append(dict(name='unaccepted_summary_versioned', passed=(fixture / 'history/identification/COMPLETE.json').is_file() and not (patient / 'identification').exists()))
    checks.append(dict(name='successful_probe_receipt_preserved', passed=artifact(patient / 'input_probes/CT/COMPLETE.json') == sentinel))
    write(patient / 'PATIENT_COMPLETE.json', dict(passed=True))
    try:
        preserve_incomplete(patient, fixture / 'forbidden')
    except ValueError:
        checks.append(dict(name='completed_patient_cannot_be_revised', passed=True))
    checks.append(dict(name='non_resource_patient_failure_not_auto_retried', passed=not resource_failures(dict(failures=[dict(error="ValueError('integrity')")]))))
    assert_retained({sentinel['path']: sentinel})
    write(patient / 'input_probes/CT/COMPLETE.json', dict(passed=True, sentinel='changed'))
    try:
        assert_retained({sentinel['path']: sentinel})
    except ValueError:
        checks.append(dict(name='receipt_change_detected', passed=True))
    lock = read(WORK / 'locks/ANALYSIS_LOCK.json')
    same = all(digest(x['path']) == x['sha256'] for x in lock['implementation_files'])
    checks.append(dict(name='all_frozen_scientific_files_unchanged', passed=same, files=len(lock['implementation_files'])))
    checks.append(dict(name='original_capacity_guard_retained', passed='32*1024**3' in Path(runtime.__file__).read_text() and '50*1024**3' in Path(runtime.__file__).read_text()))
    report = dict(passed=len(checks) == 9 and all(c['passed'] for c in checks), at=now(), checks=checks,
                  script=artifact(__file__), no_scientific_numerical_algorithm_changed=True,
                  GPU_used=False, real_patient_results_used=False)
    write(WORK / 'audit/RESOURCE_RECOVERY_VALIDATION.json', report)
    print(json.dumps(report), flush=True)
    if not report['passed']:
        raise SystemExit(1)


def run():
    policy = read(POLICY)
    if artifact(__file__) != policy['coordinator'] or not read(WORK / 'audit/RESOURCE_RECOVERY_VALIDATION.json')['passed']:
        raise ValueError('Recovery coordinator/gate is not frozen')
    if artifact(WORK / 'locks/ANALYSIS_LOCK.json') != policy['analysis_lock']:
        raise ValueError('Scientific analysis lock changed')
    os.sched_setaffinity(0, set(range(6, 12)))
    os.nice(5)
    ROOT.mkdir(parents=True, exist_ok=True)
    lease = (WORK / 'locks/resource_recovery.lock').open('a')
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Import all affected consumers before replacing their room aliases.
    from local_method import patient_experiments, state_archive, formal_pipeline
    from local_method import experiment_statistics, independent_acceptance
    from local_method.feature_provider import FeatureProvider
    wait_room = install_waiting_room()
    write(ROOT / 'STATUS.json', dict(at=now(), pid=os.getpid(), stage='initializing', completed=False))
    provider = FeatureProvider(workers=0)
    try:
        registry = {f['fold']: f for f in read(WORK / 'models/MODEL_REGISTRY.json')['folds']}
        for number, patient in PATIENTS:
            repair_patient(provider, number, patient, registry[number])
            reconcile_fold(number)
    finally:
        provider.close()
    del provider
    while not all(reconcile_fold(f) for f, _ in PATIENTS):
        write(ROOT / 'STATUS.json', dict(at=now(), pid=os.getpid(), stage='waiting_for_original_fold_worker_to_finish', completed=False))
        time.sleep(15)
    write(ROOT / 'COMPLETE.json', dict(passed=True, at=now(), repaired_patients=[p for _, p in PATIENTS],
          scientific_algorithms_changed=False, GPU_used=False, independent_acceptance_pending=True,
          patient_recovery_receipts=[artifact(ROOT / p / 'COMPLETE.json') for _, p in PATIENTS]))
    publish_evidence()
    while True:
        out = Path('/ics/yixuandai/motif_cross_cancer/COAD_v1/DELIVERY_COMPLETE.json')
        state = read(WORK / 'audit/FORMAL_PIPELINE.json')
        if out.exists() and state.get('full_experiment_complete'):
            write(ROOT / 'STATUS.json', dict(at=now(), stage='complete', completed=True, delivery=artifact(out)))
            return
        with (WORK / 'locks/formal_pipeline.lock').open('a') as pipeline_lease:
            try:
                fcntl.flock(pipeline_lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                acquired = False
            else:
                acquired = True
        if acquired:
            wait_room()
            write(ROOT / 'STATUS.json', dict(at=now(), pid=os.getpid(), stage='continuing_original_C5_C6_pipeline', completed=False))
            result = formal_pipeline.run()
            if not result.get('passed'):
                raise ValueError('Original downstream pipeline requires technical follow-up')
        else:
            write(ROOT / 'STATUS.json', dict(at=now(), pid=os.getpid(), stage='original_pipeline_running_C5_C6', completed=False))
            time.sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    if args.validate:
        validate()
    else:
        try:
            run()
        except BaseException as exc:
            write(ROOT / 'STATUS.json', dict(at=now(), pid=os.getpid(), stage='technical_followup_required',
                  completed=False, error=repr(exc), traceback=traceback.format_exc()))
            raise
