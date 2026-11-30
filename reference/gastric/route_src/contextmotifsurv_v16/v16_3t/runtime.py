"""Explicit task resource accounting and bounded live logs."""
from pathlib import Path
import json
import os
import threading
import time
import traceback

import psutil

from .budget import BoundedFile, atomic_json, now


class Monitor:
    def __init__(self, ctx, task):
        self.ctx, self.task = ctx, task
        self.p = psutil.Process()
        self.start = time.monotonic()
        self.done = threading.Event()
        self.path = ctx.log_dir / 'resources' / (task.replace('/', '__') + '.' + str(os.getpid()) + '.' + str(time.time_ns()) + '.jsonl')
        self.peak_cpu = self.peak_rss = self.samples = 0
        self.previous = None
        self.failure = None

    def sample(self):
        stamp = time.monotonic()
        cpu = sum(self.p.cpu_times()[:2])
        percent = None
        if self.previous and stamp - self.previous[0] >= .5:
            percent = 100 * (cpu - self.previous[1]) / (stamp - self.previous[0])
        self.previous = (stamp, cpu)
        row = {'UTC': now(), 'pid': self.p.pid, 'comm': self.p.name(), 'cmdline': self.p.cmdline(),
               'CPU_percent': percent, 'cpu_seconds': cpu, 'rss_bytes': self.p.memory_info().rss,
               'threads': self.p.num_threads(), 'affinity': self.p.cpu_affinity(),
               'GPU_UUID': os.environ.get('CUDA_VISIBLE_DEVICES', ''), 'task': self.task}
        self.stream.write((json.dumps(row) + '\n').encode())
        self.stream.flush()
        self.peak_cpu = max(self.peak_cpu, percent or 0)
        self.peak_rss = max(self.peak_rss, row['rss_bytes'])
        self.samples += 1
        if row['comm'] != 'python' or row['cmdline'] != ['python'] or len(row['affinity']) > 2 or (percent or 0) > 200:
            raise RuntimeError('process resource/identity violation: ' + str(row))

    def loop(self):
        while not self.done.wait(2):
            try:
                self.sample()
            except BaseException as exc:
                self.failure = repr(exc)
                atomic_json(self.path.with_suffix('.violation.json'), {'UTC': now(), 'error': self.failure})
                os.kill(os.getpid(), 15)
                return

    def __enter__(self):
        self.reservation = self.ctx.budget.acquire('monitor_' + self.task, 64_000_000)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = BoundedFile(self.path, 60_000_000)
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.done.set()
        self.thread.join()
        try:
            self.sample()
        finally:
            self.stream.close()
        atomic_json(self.path.with_suffix('.summary.json'), {'UTC': now(), 'task': self.task,
            'wall_seconds': time.monotonic() - self.start, 'peak_CPU_percent': self.peak_cpu,
            'peak_rss_bytes': self.peak_rss, 'samples': self.samples, 'failure': self.failure,
            'monitor_scope': 'this process sampled every 2s; source edits and reads outside monitor not covered'})
        self.ctx.budget.release(self.reservation, 'failed_retained' if args[0] else 'complete')


def execute(ctx, name, fn):
    from ..v16_3p.runtime import configure
    limits = configure()
    with ctx.budget.reserve('attempt_metadata_' + name, 2_000_000):
        record = {'UTC': now(), 'task': name, 'wsi_id': ctx.wsi_id, 'pid': os.getpid(),
                  'create_time': psutil.Process().create_time(), 'status': 'running'}
        path = ctx.log_dir / 'attempts' / (name + '.' + str(time.time_ns()) + '.json')
        atomic_json(path, record)
        try:
            with Monitor(ctx, name):
                result = fn()
            record.update(status='complete', ended_UTC=now())
            return result
        except BaseException as exc:
            record.update(status='failed', ended_UTC=now(), error=repr(exc), traceback=traceback.format_exc())
            raise
        finally:
            atomic_json(path, record)
            del limits
