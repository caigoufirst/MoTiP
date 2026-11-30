#!/usr/bin/env python3
"""One recorded CPU-only checkpoint handoff; never signal encoder processes."""
from local_method.runtime import *
single_threads()
import psutil
import signal
import subprocess


def describe(p):
    return dict(pid=p.pid, created=p.create_time(), command=p.cmdline(), cwd=p.cwd())


def main():
    policy_path = WORK/'locks/ENGINEERING_ERRATUM_DIGEST_CACHE_V1.json'
    policy = read(policy_path)
    gate = read(WORK/'audit/DIGEST_CACHE_BOOTSTRAP_VALIDATION.json')
    assert gate['passed'] and gate['policy'] == artifact(policy_path)
    assert sha(WORK/'locks/ANALYSIS_LOCK.json') == policy['analysis_lock']['sha256']
    if (WORK/'models/MODEL_REGISTRY.json').exists():
        raise ValueError('This one-time handoff is restricted to the initial C3 phase')
    controller = psutil.Process(read(WORK/'audit/FORMAL_PIPELINE_LAUNCH.json')['pid'])
    assert controller.cmdline()[1:] == [str(WORK/'code/run_cross_cancer.py'), 'continue-formal']
    assert controller.cwd() == str(WORK)
    folds = []
    for i in range(5):
        state = read(WORK/'audit'/f'FORMAL_FOLD_{i}.json')
        assert state['stage'] == 'C3_training'
        p = psutil.Process(state['pid'])
        assert p.ppid() == controller.pid and os.getpgid(p.pid) == p.pid
        assert p.cmdline()[1:] == [str(WORK/'code/run_cross_cancer.py'), 'formal-fold', '--fold', str(i)]
        assert p.cwd() == str(WORK)
        folds.append(p)
    gpu_ids = [24092, 24093, 313590, 118615]
    gpu_before = [describe(psutil.Process(pid)) for pid in gpu_ids]
    out = WORK/'audit/cpu_handoffs'/('digest_cache_' + now().replace(':', '-'))
    out.mkdir(parents=True, exist_ok=False)
    record = dict(at=now(), policy=artifact(policy_path), handoff_code=artifact(__file__),
                  old_controller=describe(controller), old_folds=[describe(p) for p in folds],
                  GPU_sessions_before=gpu_before, GPU_processes_signalled=False)
    atomic_json(out/'PLAN.json', record)
    controller.suspend()
    suspended = []
    try:
        for p in folds:
            os.killpg(p.pid, signal.SIGSTOP)
            suspended.append(p)
        members = []
        groups = {p.pid for p in folds}
        for p in psutil.process_iter():
            try:
                if os.getpgid(p.pid) not in groups:
                    continue
                command = p.cmdline()
                if p.pid in gpu_ids or command[0] != str(WORK/'env/numeric/bin/python'):
                    raise ValueError('Unexpected process in a COAD CPU group')
                members.append(p)
            except (psutil.NoSuchProcess, ProcessLookupError):
                continue
        saved = []
        for pattern in ['models/backbones/*/tuning/*/*.json', 'models/dictionaries/*/COMPLETE.json',
                        'datasets/compact_backbone_inputs_v2/*/*/COMPLETE.json',
                        'datasets/representations/*/*/measurement/COARSE_COMPLETE.json']:
            saved.extend(artifact(p) for p in sorted(WORK.glob(pattern)))
        for path in [WORK/'audit/FORMAL_PIPELINE_LAUNCH.json', WORK/'audit/FORMAL_PIPELINE.json',
                     *[WORK/'audit'/f'FORMAL_FOLD_{i}.json' for i in range(5)]]:
            shutil.copyfile(path, out/path.name)
        atomic_json(out/'CHECKPOINTS_BEFORE.json', dict(at=now(), artifacts=saved,
                    analysis_lock=artifact(WORK/'locks/ANALYSIS_LOCK.json'),
                    CPU_processes=[describe(p) for p in members]))
        controller.terminate()
        controller.resume()
        for p in folds:
            os.killpg(p.pid, signal.SIGTERM)
            os.killpg(p.pid, signal.SIGCONT)
        _, alive = psutil.wait_procs([controller, *members], timeout=15)
        alive = [p for p in alive if p.status() != psutil.STATUS_ZOMBIE]
        if alive:
            raise RuntimeError('CPU processes did not stop; inspect recorded IDs before continuing')
    except BaseException:
        for p in suspended:
            try:
                os.killpg(p.pid, signal.SIGCONT)
            except ProcessLookupError:
                pass
        try:
            controller.resume()
        except psutil.NoSuchProcess:
            pass
        raise
    env = os.environ.copy()
    env.update(policy['launch_environment'])
    command = [str(WORK/'env/numeric/bin/python'), str(WORK/'code/run_cross_cancer.py'), 'continue-formal']
    with (WORK/'logs/formal_pipeline.log').open('a') as log:
        child = subprocess.Popen(command, cwd=WORK, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    launch = dict(at=now(), pid=child.pid, command=command, cwd=str(WORK),
                  environment=policy['launch_environment'], CPU_checkpoint_handoff=str(out),
                  execution_erratum=artifact(policy_path), GPU_processes_not_interrupted=True)
    atomic_json(WORK/'audit/FORMAL_PIPELINE_LAUNCH.json', launch)
    unchanged = all(artifact(a['path']) == a for a in saved)
    gpu_after = [describe(psutil.Process(pid)) for pid in gpu_ids]
    assert unchanged and gpu_before == gpu_after
    assert sha(WORK/'locks/ANALYSIS_LOCK.json') == policy['analysis_lock']['sha256']
    done = dict(record, at=now(), passed=True, new_controller=launch,
                verified_checkpoint_receipts_preserved=len(saved),
                GPU_sessions_after=gpu_after, original_analysis_lock_preserved=True)
    atomic_json(out/'COMPLETE.json', done)
    atomic_json(WORK/'audit/DIGEST_CACHE_CPU_HANDOFF.json', dict(done, receipt=artifact(out/'COMPLETE.json')))
    print(json.dumps(dict(passed=True, new_controller=child.pid, preserved_receipts=len(saved), GPU_sessions_preserved=True)), flush=True)


if __name__ == '__main__':
    main()
