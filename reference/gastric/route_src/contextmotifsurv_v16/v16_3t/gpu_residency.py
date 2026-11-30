"""Keep completed inference PIDs and their CUDA caches through CPU stages.

The selected frozen numerical worker runs exactly once. Its log writers and
budget reservations close before idle admission. No CUDA work or polling loop
runs while idle. A new detection round explicitly releases the previous round;
this is a cooperative reservation, not a system-wide exclusive GPU mode.
"""
from pathlib import Path
import ctypes
import fcntl
import importlib
import json
import os
import signal
import sys
import time
from multiprocessing import Pipe
from multiprocessing.connection import Connection, wait

import psutil

SCHEMA = 'v16_3t_gpu_cpu_stage_residency.1'
MESSAGE_BOUND = 64 << 10


def protect_parent(pid, created):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'PR_SET_PDEATHSIG failed')
    if os.getppid() != pid or psutil.Process(pid).create_time() != created:
        raise RuntimeError('resident controller identity changed during launch')


def block_until_release(connection, identity):
    payload = json.dumps(identity, allow_nan=False).encode()
    if len(payload) > MESSAGE_BOUND:
        raise ValueError('resident identity exceeds finite IPC bound')
    connection.send_bytes(payload)
    # EOF means the controller vanished. No keep-alive GPU/CPU workload.
    try:
        command = connection.recv_bytes(MESSAGE_BOUND)
    except EOFError:
        return
    if command != b'release':
        raise ValueError('unknown resident GPU command')


def worker(ctx, module_name, function_name, slot, descriptor, parent_pid, parent_created):
    from .execution_policy import apply_memory_policy
    from .budget import now
    from . import replay
    apply_memory_policy()
    protect_parent(parent_pid, parent_created)
    connection = Connection(descriptor)
    lock = None
    try:
        module = importlib.import_module('.' + module_name, __package__)
        result = getattr(module, function_name)(ctx, slot)
        if result.get('status') != 'complete' or result.get('cleanup_errors'):
            raise RuntimeError('only fully completed inference can become resident')
        cfg = json.loads((ctx.manifest_dir / 'inference_config.json').read_text())
        uuid = cfg['GPU_UUIDs'][slot]
        if os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
            raise ValueError('resident GPU differs from frozen slot')
        lock = (ctx.source_root.parents[1] / 'resource_reservations' / (uuid + '.lock')).open('r')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Numerical worker released its helper children and own lock. Reacquire
        # immediately, rejecting any foreign compute process rather than hiding it.
        snapshot = replay.gpu_snapshot(uuid, require_idle=False)
        import torch
        reserved = torch.cuda.memory_reserved()
        if reserved <= 0 or psutil.Process().children(recursive=True):
            raise RuntimeError('resident CUDA cache absent or inference helpers still alive')
        identity = {'schema': SCHEMA, 'status': 'idle_after_detection', 'UTC': now(),
                    'pid': os.getpid(), 'create_time': psutil.Process().create_time(),
                    'wsi_id': ctx.wsi_id, 'slot': slot, 'GPU_UUID': uuid,
                    'worker_module': module_name, 'worker_function': function_name,
                    'runner_sha256': result.get('runner_sha256'),
                    'tiles_completed_this_attempt': result.get('tiles_completed_this_attempt'),
                    'tiles_resumed': result.get('tiles_resumed'),
                    'torch_reserved_bytes': reserved, 'gpu_snapshot': snapshot,
                    'idle_policy': 'blocking_control_pipe_no_GPU_work',
                    'model_weights_cached_across_WSIs': False,
                    'all_scientific_writers_and_helpers_closed': True}
        sys.stdout.flush()
        sys.stderr.flush()
        # EOF lets the controller finish and unreserve this WSI's stdout log,
        # even though this exact CUDA process remains alive until handoff.
        with open(os.devnull, 'wb', buffering=0) as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
        block_until_release(connection, identity)
    finally:
        if lock is not None:
            lock.close()
        connection.close()


class ResidentGroup:
    def __init__(self, ctx, launch):
        self.ctx, self.launch = ctx, launch
        self.jobs = []
        self.identities = []
        self.closed = False

    def start(self, cfg, module_name, function_name):
        try:
            parent_created = psutil.Process().create_time()
            for slot, uuid in enumerate(cfg['GPU_UUIDs']):
                parent, child = Pipe(duplex=True)
                try:
                    code = ('from contextmotifsurv_v16.v16_3t.storage_context import TaskContext\n'
                            'from contextmotifsurv_v16.v16_3t.gpu_residency import worker\n'
                            f'worker(TaskContext.from_wsi({self.ctx.wsi_id!r}),{module_name!r},'
                            f'{function_name!r},{slot},{child.fileno()},{os.getpid()},{parent_created!r})')
                    job = self.launch(self.ctx, 'infer_slot' + str(slot), code, slot + 1, uuid,
                                      pass_fds=(child.fileno(),))
                    job.update(connection=parent, slot=slot, uuid=uuid, log_released=False)
                    self.jobs.append(job)
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
        except BaseException:
            self.close(abort=True)
            raise
        return self

    def check(self):
        if self.closed:
            raise RuntimeError('resident GPU group already closed')
        for job in self.jobs:
            rc = job['process'].poll()
            if rc is not None or job['errors']:
                raise RuntimeError('resident GPU process ended unexpectedly: ' + repr({
                    'pid': job['process'].pid, 'returncode': rc, 'errors': job['errors'],
                    'log': str(job['log'])}))

    def _finish_log(self, job, status):
        job['thread'].join(timeout=10)
        if job['thread'].is_alive():
            raise RuntimeError('resident stdout did not close before budget release')
        job['process'].stdout.close()
        if not job['log_released']:
            self.ctx.budget.release(job['reservation'], status)
            job['log_released'] = True

    def wait_detected(self):
        from .setup import json_artifact
        pending = {job['connection']: job for job in self.jobs}
        try:
            while pending:
                self.check()
                for connection in wait(list(pending), timeout=1):
                    job = pending[connection]
                    value = json.loads(connection.recv_bytes(MESSAGE_BOUND))
                    if (value.get('schema') != SCHEMA or value.get('status') != 'idle_after_detection'
                            or value.get('pid') != job['process'].pid
                            or value.get('create_time') != job['create_time']
                            or value.get('wsi_id') != self.ctx.wsi_id
                            or value.get('slot') != job['slot'] or value.get('GPU_UUID') != job['uuid']
                            or value.get('all_scientific_writers_and_helpers_closed') is not True):
                        raise ValueError('resident completion identity mismatch')
                    self._finish_log(job, 'complete')
                    if job['errors']:
                        raise RuntimeError('resident stdout failed: ' + repr(job['errors']))
                    self.identities.append(value)
                    del pending[connection]
            self.check()
            self.identities.sort(key=lambda value: value['slot'])
            path = self.ctx.provenance_dir / 'engineering/gpu_residency' / self.ctx.wsi_id / (str(time.time_ns()) + '.json')
            json_artifact(self.ctx, path, {'schema': SCHEMA, 'status': 'all_four_idle',
                          'workers': self.identities, 'no_active_stdout_reservations': True,
                          'all_task_python_limit': 48, 'CPU_workers_count_resident_GPUs': True})
            print(json.dumps({'stage': 'GPU_resident_during_CPU', 'wsi_id': self.ctx.wsi_id,
                              'workers': self.identities}), flush=True)
            return self.identities
        except BaseException:
            self.close(abort=True)
            raise

    def close(self, abort=False):
        if self.closed:
            return
        errors = []
        for job in self.jobs:
            try:
                if job['process'].poll() is None:
                    if not abort:
                        job['connection'].send_bytes(b'release')
                    else:
                        self._terminate(job)
            except (BrokenPipeError, EOFError, OSError):
                self._terminate(job)
        for job in self.jobs:
            try:
                try:
                    rc = job['process'].wait(timeout=15)
                except Exception:
                    self._terminate(job)
                    rc = job['process'].wait(timeout=15)
                self._finish_log(job, 'failed_retained' if abort or rc else 'complete')
                if not abort and rc != 0:
                    raise RuntimeError('resident GPU handoff failed: ' + str(rc))
            except BaseException as error:
                errors.append(repr(error))
            finally:
                job['connection'].close()
        self.closed = not errors
        if errors:
            raise RuntimeError('resident GPU cleanup errors: ' + repr(errors))

    @staticmethod
    def _terminate(job):
        from .runtime_efficient import stop_owned
        stop_owned(job['process'], job['create_time'])
