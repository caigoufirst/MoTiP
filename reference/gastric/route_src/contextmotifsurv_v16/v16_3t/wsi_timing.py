"""Durable end-to-end timing; partial/resumed attempts are explicitly marked."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import time

from .budget import now
from .setup import json_artifact


class WSITiming:
    def __init__(self, ctx):
        self.ctx = ctx
        self.clock = time.monotonic()
        self.path = (ctx.provenance_dir / 'engineering/whole_wsi_timings' / ctx.wsi_id
                     / (str(time.time_ns()) + '.json'))
        self.value = {'schema': 'v16_3t_whole_wsi_wall_time.1', 'status': 'running',
                      'wsi_id': ctx.wsi_id, 'started_UTC': now(), 'controller_pid': os.getpid(),
                      'fresh_inference_config': not (ctx.manifest_dir / 'inference_config.json').exists(),
                      'development_order': ctx.task['development_order'], 'stages': [],
                      'source_launch_spec': os.environ.get('V16_3T_STREAMING_SPEC'),
                      'stage_intervals_may_nest_do_not_sum': True,
                      'scope': 'admission_through_independent_verification_delivery_cleanup_seal_and_summary'}
        self.save()

    def save(self):
        self.value['elapsed_seconds'] = time.monotonic() - self.clock
        json_artifact(self.ctx, self.path, self.value)

    @contextmanager
    def phase(self, name):
        start, stamp = time.monotonic(), now()
        status = 'complete'
        try:
            yield
        except BaseException:
            status = 'failed'
            raise
        finally:
            self.value['stages'].append({'name': name, 'started_UTC': stamp,
                'ended_UTC': now(), 'seconds': time.monotonic() - start, 'status': status})
            self.save()

    def finish(self, status, error=None):
        self.value.update(status=status, ended_UTC=now(), error=error)
        path = self.ctx.manifest_dir / 'inference_config.json'
        if path.exists():
            cfg = json.loads(path.read_text())
            self.value.update(tile_count=cfg.get('tile_count'), batch=cfg.get('batch'),
                              commit_policy=cfg.get('commit_policy'))
        self.save()
        print(json.dumps({'stage': 'whole_wsi_timing', **self.value, 'receipt': str(self.path)}), flush=True)
