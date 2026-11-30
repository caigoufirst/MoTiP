#!/usr/bin/env python3
"""Finish execution reporting after the ongoing receipt comparison, then exit."""
from local_method.runtime import *
import subprocess
import time
import psutil


def main():
    os.sched_setaffinity(0, {31})
    os.nice(10)
    target = WORK/'audit/DEMAND_EXECUTION_CPU_HANDOFF.json'
    while not target.exists():
        try:
            p = psutil.Process(1298841)
            if p.status() == psutil.STATUS_ZOMBIE:
                raise RuntimeError('Handoff verifier exited before passing')
            if str(WORK/'code/handoff_demand_execution.py') not in p.cmdline():
                raise RuntimeError('Handoff verifier process identity changed')
        except psutil.NoSuchProcess:
            if target.exists():
                break
            raise RuntimeError('Handoff verifier exited before passing')
        time.sleep(15)
    assert read(target)['passed']
    subprocess.run([str(WORK/'env/numeric/bin/python'), str(WORK/'code/write_execution_optimization_summary.py')], cwd=WORK, check=True)
    atomic_json(WORK/'audit/EXECUTION_OPTIMIZATION_FINALIZER.json',
                dict(passed=True, at=now(), pid=os.getpid(), handoff=artifact(target),
                     summary=artifact(WORK/'audit/CPU_OPTIMIZATION_SUMMARY_20261104.json'),
                     source=artifact(__file__), experiment_continues=True))


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        import traceback
        atomic_json(WORK/'audit/EXECUTION_OPTIMIZATION_FINALIZER.json',
                    dict(passed=False, at=now(), error=repr(exc), traceback=traceback.format_exc(),
                         formal_pipeline_not_stopped=True, GPU_processes_not_signalled=True))
        raise
