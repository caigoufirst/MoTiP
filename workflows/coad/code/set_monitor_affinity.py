#!/usr/bin/env python3
"""Place existing CPU-only sidecars in the two reserved observation slots."""
from local_method.runtime import *
import psutil


def main():
    rows = []
    for pid, filename, cpus in [(1280274, 'audit_support_assets.py', [30]),
                                (1280275, 'monitor_integrity.py', [30, 31])]:
        p = psutil.Process(pid)
        expected = [str(WORK/'env/numeric/bin/python'), str(WORK/'code'/filename)]
        if p.cmdline()[:2] != expected or p.cwd() != str(WORK):
            raise ValueError('CPU sidecar identity changed; do not modify')
        threads = []
        for t in p.threads():
            before = sorted(os.sched_getaffinity(t.id))
            os.sched_setaffinity(t.id, set(cpus))
            threads.append(dict(tid=t.id, before=before, after=sorted(os.sched_getaffinity(t.id))))
        rows.append(dict(pid=pid, created=p.create_time(), command=p.cmdline(), threads=threads))
    record = dict(at=now(), passed=True, processes=rows, source=artifact(__file__),
                  GPU_processes_modified=False, processes_restarted=False,
                  policy=artifact(WORK/'locks/ENGINEERING_ERRATUM_MEASUREMENT_DEMAND_V1.json'))
    atomic_json(WORK/'audit/MONITOR_CPU_AFFINITY_20261104.json', record)
    print(json.dumps(dict(passed=True, CPU_only_monitor_processes=[r['pid'] for r in rows], cpus=[30, 31])))


if __name__ == '__main__':
    main()
