"""Explicit disjoint CPU pool for same-configuration stage recovery.

The caller records the global allocation before launch. A named lock prevents
duplicate stage pools; each child has one specified CPU and the usual monitor.
"""
import fcntl
import json
import os
import subprocess
import time

from . import common as c
from .runtime import THREAD_ENV, available_cpus


def pool_on_cpus(name, jobs, cpus):
    cpus = list(map(int, cpus))
    if not cpus or len(cpus) != len(set(cpus)) or len(cpus) > 31 or not set(cpus) <= set(available_cpus()):
        raise ValueError('Invalid explicit CPU allocation')
    lock = (c.LOG / f'{name}.driver.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pending, running, receipts, exhausted = iter(jobs), {}, [], False
    try:
        while running or not exhausted:
            used = {v[2] for v in running.values()}
            while len(running) < len(cpus) and not exhausted:
                try:
                    task, code = next(pending)
                except StopIteration:
                    exhausted = True
                    break
                cpu = next(x for x in cpus if x not in used)
                env = os.environ.copy()
                env.update({k:'1' for k in THREAD_ENV})
                logfile = c.LOG / 'worker_stdout' / f'{task.replace("/","__")}.{time.time_ns()}.log'
                logfile.parent.mkdir(parents=True, exist_ok=True)
                with logfile.open('w') as stream:
                    proc = subprocess.Popen(['python'], executable=str(c.PYTHON), stdin=subprocess.PIPE,
                                            stdout=stream, stderr=subprocess.STDOUT, env=env, cwd=c.ROOT)
                proc.stdin.write((f'import os,sys\nos.sched_setaffinity(0,[{cpu}])\nsys.path.insert(0,"src")\n'+code+'\n').encode())
                proc.stdin.close()
                running[proc.pid] = proc, task, cpu, str(logfile)
                used.add(cpu)
            for pid, (proc, task, cpu, logfile) in list(running.items()):
                rc = proc.poll()
                if rc is not None:
                    receipt = {'task':task, 'pid':pid, 'cpu':cpu, 'returncode':rc, 'log':logfile, 'UTC':c.now()}
                    receipts.append(receipt)
                    del running[pid]
                    c.write_json(c.LOG / f'{name}.pool_receipts.json', receipts)
                    print(json.dumps(receipt), flush=True)
            c.write_json(c.LOG / f'{name}.live_workers.json',
                         {'UTC':c.now(), 'workers':[{'pid':pid,'task':v[1],'cpu':v[2]} for pid,v in running.items()]})
            if running:
                time.sleep(1)
    finally:
        # Never orphan compute children after a driver interruption.
        for proc, *_ in running.values():
            if proc.poll() is None:
                proc.terminate()
        for proc, *_ in running.values():
            proc.wait()
    return receipts
