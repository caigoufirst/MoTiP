"""One owned CuPy actor per original GPU; finite batch IPC and exact identity."""
import os
from pathlib import Path
import pickle
import socket
import struct
import subprocess
import threading
import time

import numpy as np

from .official_cupy import upstream_binding, create_postprocessor, POLICY
from .budget import BoundedFile
from .storage_context import TaskContext

REQUEST_BOUND = 192 << 20
RESPONSE_BOUND = 512 << 20
TIMEOUT = 600
NAMES = ('nuclei_binary_map', 'nuclei_type_map', 'hv_map')
THREAD_VARS = ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
               'NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','VECLIB_MAXIMUM_THREADS',
               'OMP_THREAD_LIMIT','ARROW_NUM_THREADS')


def send(sock, value, maximum, deadline):
    payload = pickle.dumps(value, protocol=5)
    if len(payload) > maximum:
        raise ValueError('CuPy IPC message exceeds its finite bound')
    for data in (struct.pack('!Q',len(payload)), payload):
        view = memoryview(data)
        while view:
            left = deadline-time.monotonic()
            if left <= 0:
                raise TimeoutError('CuPy IPC deadline')
            sock.settimeout(left)
            size = sock.send(view[:1 << 20])
            if not size:
                raise EOFError('CuPy actor socket closed')
            view = view[size:]


def receive(sock, maximum, deadline):
    def exact(size):
        out = bytearray(size)
        view = memoryview(out)
        while view:
            left = deadline-time.monotonic()
            if left <= 0:
                raise TimeoutError('CuPy IPC deadline')
            sock.settimeout(left)
            n = sock.recv_into(view[:1 << 20])
            if not n:
                raise EOFError('CuPy actor socket closed')
            view = view[n:]
        return out
    size = struct.unpack('!Q',exact(8))[0]
    if size > maximum:
        raise ValueError('CuPy IPC declared message exceeds its bound')
    return pickle.loads(exact(size))  # Private socket to the exact owned child.


def validate_request(request):
    if set(request) != {'key','predictions'} or not isinstance(request['key'], list):
        raise ValueError('invalid CuPy batch envelope')
    keys, predictions = request['key'], request['predictions']
    if not 1 <= len(keys) <= 4 or len(set(keys)) != len(keys) or set(predictions) != set(NAMES):
        raise ValueError('one to four unique same-cohort tiles required')
    for name, channels in zip(NAMES, (2,6,2)):
        array = predictions[name]
        if not isinstance(array,np.ndarray) or array.dtype != np.float32 or array.shape != (len(keys),1024,1024,channels):
            raise ValueError('CuPy input must retain the original float32 maps')


def serve(fd, wsi_id, slot, uuid, expected, attempt):
    from .execution_policy import apply_memory_policy
    apply_memory_policy()
    if (os.sched_getaffinity(0) != {8+slot} or os.environ.get('CUDA_VISIBLE_DEVICES') != uuid
            or any(os.environ.get(name) != '1' for name in THREAD_VARS)
            or upstream_binding() != expected):
        raise ValueError('CuPy actor resources or official source identity changed')
    import torch
    import cv2
    import cupy as cp
    torch.set_num_threads(1); torch.set_num_interop_threads(1); cv2.setNumThreads(1)
    ctx = TaskContext.from_wsi(wsi_id)
    from .inference_parallel_batch4 import AbsoluteMonitor
    sock = socket.socket(fileno=fd)
    with AbsoluteMonitor(ctx,'official_cupy/'+wsi_id+'/'+Path(attempt).name,
                         Path(attempt)/'cupy_resources.jsonl'):
        post = create_postprocessor()
        send(sock, {'kind':'ready','pid':os.getpid(),'slot':slot,'GPU_UUID':uuid,'binding':expected},
             RESPONSE_BOUND,time.monotonic()+TIMEOUT)
        while True:
            request = receive(sock,REQUEST_BOUND,time.monotonic()+TIMEOUT)
            if request is None:
                break
            validate_request(request)
            begin = time.monotonic()
            instance,cells = post.post_process_batch(request['predictions'])
            cp.cuda.get_current_stream().synchronize()
            send(sock, {'kind':'result','key':request['key'],'instance':instance.numpy(),'cells':cells,
                        'compute_seconds':time.monotonic()-begin,
                        'cupy_pool_bytes':cp.get_default_memory_pool().total_bytes()},
                 RESPONSE_BOUND,time.monotonic()+TIMEOUT)
            del instance,cells,request
        if upstream_binding() != expected:
            raise ValueError('CuPy runtime changed during actor execution')
    sock.close()


class CupyPostprocessor:
    def __init__(self,ctx,slot,attempt):
        from ..v16_3p.runtime import PYTHON
        import json
        cfg = json.loads((ctx.manifest_dir/'inference_config.json').read_text())
        uuid = cfg['GPU_UUIDs'][slot]
        expected = upstream_binding()
        if cfg.get('official_cupy') != expected or cfg.get('execution_policy') != POLICY:
            raise ValueError('official CuPy requires its immutable configuration')
        self.ctx, self.closed, self.pending = ctx, False, None
        self.process = self.thread = self.stream = self.reservation = None
        self.output_failure = None
        self.compute_seconds, self.peak_pool_bytes = 0.,0
        self.socket,remote = socket.socketpair()
        try:
            self.reservation = ctx.budget.acquire(str(attempt/'cupy_stdout.log'),2_000_000)
            self.stream = BoundedFile(attempt/'cupy_stdout.log',1_000_000)
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=uuid,V16_3P_GPU_UUID=uuid,
                       CUPY_CACHE_DIR=str(ctx.scratch_dir/('slot'+str(slot))/'cupy_cache'))
            self.process = subprocess.Popen(['python'],executable=str(PYTHON),stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,pass_fds=[remote.fileno()],
                env=env,cwd=ctx.source_root)
            def drain():
                try:
                    while True:
                        data=self.process.stdout.read(4096)
                        if not data:break
                        self.stream.write(data);self.stream.flush()
                except BaseException as error:
                    self.output_failure=repr(error)
                    if self.process.poll() is None:self.process.terminate()
            self.thread=threading.Thread(target=drain,daemon=True)
            self.thread.start()
            code = ('import os,sys\nos.sched_setaffinity(0,['+str(8+slot)+'])\nsys.path.insert(0,"src")\n'
                    'from contextmotifsurv_v16.v16_3t.official_cupy_worker import serve\nserve('
                    + ','.join(repr(v) for v in (remote.fileno(),ctx.wsi_id,slot,uuid,expected,str(attempt)))+')\n')
            self.process.stdin.write(code.encode());self.process.stdin.close();remote.close()
            ready=receive(self.socket,RESPONSE_BOUND,time.monotonic()+TIMEOUT)
            if ready != {'kind':'ready','pid':self.process.pid,'slot':slot,'GPU_UUID':uuid,'binding':expected}:
                raise ValueError('CuPy actor did not acknowledge its exact identity')
        except BaseException:
            remote.close()
            self.close(abort=True)
            raise

    def submit_batch(self,keys,predictions):
        import torch
        if self.closed or self.pending is not None or self.process.poll() is not None:
            raise RuntimeError('only one CuPy batch may be in flight')
        deadline=time.monotonic()+TIMEOUT
        payload={name:torch.cat([p[name] for p in predictions]).detach().cpu().numpy() for name in NAMES}
        request={'key':list(keys),'predictions':payload}
        validate_request(request)
        self.pending=(list(keys),deadline)
        send(self.socket,request,REQUEST_BOUND,deadline)

    def receive_batch(self,keys):
        import torch
        if self.pending is None or list(keys)!=self.pending[0]:
            raise ValueError('CuPy reply must match the submitted cohort')
        response=receive(self.socket,RESPONSE_BOUND,self.pending[1])
        if (response.get('kind')!='result' or response.get('key')!=list(keys)
                or response['instance'].shape!=(len(keys),1024,1024)
                or len(response['cells'])!=len(keys)):
            raise ValueError('invalid CuPy batch response')
        self.pending=None
        self.compute_seconds+=response['compute_seconds']
        self.peak_pool_bytes=max(self.peak_pool_bytes,response['cupy_pool_bytes'])
        return torch.from_numpy(response['instance']),response['cells']

    def close(self,abort=False):
        if self.closed:return
        self.closed=True
        if self.process is not None:
            if not abort and self.process.poll() is None:
                try:send(self.socket,None,REQUEST_BOUND,time.monotonic()+10)
                except (OSError,EOFError,TimeoutError):abort=True
            if abort and self.process.poll() is None:self.process.terminate()
        self.socket.close()
        if self.process is not None:
            try:self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill();self.process.wait(timeout=10);abort=True
        if self.thread is not None and self.thread.ident is not None:self.thread.join(timeout=10)
        if self.thread is not None and self.thread.is_alive():
            raise RuntimeError('CuPy log drain still alive; retain its budget reservation')
        if self.process is not None:
            if self.process.stdin is not None and not self.process.stdin.closed:self.process.stdin.close()
            if self.process.stdout is not None:self.process.stdout.close()
        if self.stream is not None:self.stream.close()
        if self.reservation is not None:
            self.ctx.budget.release(self.reservation,'failed_retained' if abort or self.output_failure else 'complete')
            self.reservation=None
        if not abort and (self.output_failure or self.process.returncode!=0):
            raise RuntimeError('CuPy actor failed')
