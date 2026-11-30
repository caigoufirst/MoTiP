"""Bounded, ordered CPU map using fresh parameter-free, single-core workers.

Only this process's socketpairs carry trusted local task objects. Byte credits
bound out-of-order results, and only the parent publishes ordered results.
The stage lock is inherited so an orphan cannot overlap a replacement pool.
"""
from pathlib import Path
from multiprocessing.connection import Connection, wait
import fcntl
import importlib
import json
import os
import pickle
import socket
import select
import struct
import subprocess
import threading
import time
import traceback

import psutil

from .budget import BoundedFile, now
from .bounded_lifecycle import BoundedLifecycle, supported as lifecycle_supported
from .context import digest
from .storage_context import TaskContext, storage_binding
from .graph_parallel import GraphMonitor, route_processes, _allowed_cpus
from .setup import json_artifact
from .execution_policy import MAX_PROCESSES, MAX_COMPUTE_WORKERS, apply_memory_policy
from .efficiency_metrics import ProfiledContext, record, snapshot
from .efficient_worker_logs import WorkerLogGroup, GraphMonitor, adopt_ticket

SCHEMA = 'v16_3t_bounded_cpu_pool.efficient.1'
LOG_BOUND = 4_000_000
MESSAGE_BOUND = 256_000_000
LIGHT_STAGE_LIMITS = {'dedup_discovery':8, 'graph_reduce':8, 'graph_resume':8}
THREAD_VARS = ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
               'NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','VECLIB_MAXIMUM_THREADS',
               'OMP_THREAD_LIMIT','ARROW_NUM_THREADS')


def stage_capacity(stage, payloads, requested):
    """Bounded work-grain selection; the best size still needs measurement."""
    policies = {'raw_input': (32, 64), 'representative_digests': (16, 128),
        'independent_verify_raw': (32, 64), 'independent_verify_qualified': (16, 128),
        'independent_verify_graph_instances': (32, 4)}
    cap, grain = policies.get(stage, (LIGHT_STAGE_LIMITS.get(stage, 32), 1))
    count = len(payloads) if hasattr(payloads, '__len__') else None
    target = min(requested, cap)
    if count is not None and count > 0:
        useful = max(1, (count + grain - 1) // grain)
        bucket = next((n for n in (1, 2, 4, 8, 16, 32, 46) if n >= useful), 46)
        target = min(target, count, bucket)
    return target, {'policy': 'bounded_work_grain_v1', 'items': count,
        'items_per_worker_target': grain, 'requested': requested, 'stage_cap': cap,
        'selected_before_resource_admission': target}


def _function(name):
    module, function = name.split(':')
    if not module.startswith('contextmotifsurv_v16.v16_3t.') or '.' in function or function.startswith('__'):
        raise ValueError('CPU task must be an explicit function in this task namespace')
    return getattr(importlib.import_module(module), function)


def _send(connection, value, maximum=MESSAGE_BOUND):
    payload = pickle.dumps(value, protocol=5)
    if len(payload) > maximum:
        raise ValueError('CPU task message exceeds its explicit memory bound')
    fd = connection.fileno()
    previous = os.get_blocking(fd)
    deadline = time.monotonic()+120
    os.set_blocking(fd,False)
    try:
        # multiprocessing.Connection's bounded (<2 GiB) framing, with an
        # explicit deadline so a dead or non-reading child cannot block cleanup.
        for part in (struct.pack('!i',len(payload)),payload):
            pending=memoryview(part)
            while pending:
                remaining=deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('CPU socket write timed out')
                if not select.select([], [fd], [], min(remaining,1))[1]:continue
                try:count=os.write(fd,pending)
                except BlockingIOError:continue
                if count<=0:raise EOFError('CPU socket closed during write')
                pending=pending[count:]
    finally:os.set_blocking(fd,previous)


def _receive(connection, maximum=MESSAGE_BOUND, *, wait_for_message=False, raw=False):
    # This connection is an inherited private socket to an owned local process;
    # no file/network/untrusted client supplies pickle data to this channel.
    fd=connection.fileno()
    previous=os.get_blocking(fd)
    os.set_blocking(fd,False)
    if wait_for_message:
        # Idle workers may wait behind an earlier slow result or a consumer;
        # the parent owns stage liveness. A partially transmitted frame still
        # has a deadline once its first bytes arrive.
        while not select.select([fd],[],[],1)[0]:pass
    deadline=time.monotonic()+120
    def read_exact(length):
        result=bytearray(length);offset=0
        while offset<length:
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('CPU socket read timed out')
            if not select.select([fd],[],[],min(remaining,1))[0]:continue
            try:block=os.read(fd,min(length-offset,1<<20))
            except BlockingIOError:continue
            if not block:raise EOFError('CPU socket closed during framed message')
            result[offset:offset+len(block)]=block;offset+=len(block)
        return result
    try:
        length=struct.unpack('!i',read_exact(4))[0]
        if length<0 or length>maximum:raise ValueError('CPU message exceeds receive memory bound')
        payload = read_exact(length)
        return payload if raw else pickle.loads(payload)
    finally:os.set_blocking(fd,previous)


def _bindings(ctx, function, initializer, paths):
    sources = {Path(__file__), Path(__file__).with_name('storage_context.py'),
               Path(__file__).with_name('graph_parallel.py'),
               Path(__file__).with_name('bounded_lifecycle.py'),
               Path(__file__).with_name('execution_policy.py'),
               Path(__file__).with_name('budget_transaction.py'),
               Path(__file__).with_name('cpu_write_batch.py')}
    for name in (function, initializer):
        if name:
            _function(name)
            sources.add(Path(importlib.import_module(name.split(':')[0]).__file__))
    sources.update(Path(path) for path in paths)
    from .efficient_runtime import backend_bindings
    value = {'files': {str(p): digest(p) for p in sorted(sources)},
             'efficient_backend': backend_bindings()}
    if (ctx.manifest_dir/'storage_route.json').exists():
        value['storage'] = storage_binding(ctx)
    else:
        value['legacy_primary_root'] = str(ctx.data_root)
    return value


def worker(fd):
    apply_memory_policy()
    connection = Connection(fd)
    try:
        from ..v16_3p.runtime import configure
        limits = configure()
        specification = _receive(connection)
        cpu = specification['cpu']
        if (os.sched_getaffinity(0) != {cpu} or os.environ.get('CUDA_VISIBLE_DEVICES')
                or any(os.environ.get(name) != '1' for name in THREAD_VARS)):
            raise ValueError('CPU worker must be single-core, threads=1 and CPU-only')
        ctx = ProfiledContext(TaskContext.from_wsi(specification['wsi_id'], data_root=specification['data_root'],
                                   source_root=specification['source_root']))
        if specification.get('worker_log_ticket') is not None:
            adopt_ticket(specification['worker_log_ticket'])
        expected = _bindings(ctx, specification['function'], specification['initializer'], specification['bind_paths'])
        if expected != specification['bindings']:
            raise ValueError('CPU worker source or storage binding changed')
        attempt = Path(specification['attempt'])
        if not attempt.is_relative_to(ctx.log_dir/'cpu_pool'):
            raise ValueError('CPU attempt log outside current task')
        with GraphMonitor(ctx, attempt/'resources.jsonl', cpu):
            initialization_started = time.monotonic()
            if specification['initializer']:
                _function(specification['initializer'])(ctx, specification['init_payload'])
            function = _function(specification['function'])
            record('worker_initializer', time.monotonic() - initialization_started)
            _send(connection, {'kind':'ready','pid':os.getpid()})
            while True:
                wait_started = time.monotonic()
                request = _receive(connection,wait_for_message=True)
                record('worker_wait_task', time.monotonic() - wait_started)
                if request['kind'] == 'stop':
                    break
                if request['kind'] != 'task':
                    raise ValueError('invalid private CPU worker command')
                work_started, cpu_started = time.monotonic(), time.process_time()
                result = function(request['payload'])
                work_wall, work_cpu = time.monotonic() - work_started, time.process_time() - cpu_started
                record('task_wall', work_wall)
                record('task_cpu', work_cpu)
                send_started = time.monotonic()
                _send(connection, {'kind':'result','ordinal':request['ordinal'],'value':result,
                      'work_wall_seconds': work_wall, 'work_cpu_seconds': work_cpu},
                      specification['maximum_result_bytes'])
                record('result_send_wait', time.monotonic() - send_started)
            if _bindings(ctx, specification['function'], specification['initializer'], specification['bind_paths']) != expected:
                raise ValueError('CPU worker source binding changed during processing')
    except BaseException as error:
        try:
            _send(connection, {'kind':'error','error':repr(error),'traceback':traceback.format_exc()})
        except BaseException:
            pass
        raise
    finally:
        connection.close()


def parallel_map(ctx, stage, function, payloads, *, initializer=None, init_payload=None,
                 maximum_workers=MAX_COMPUTE_WORKERS, bind_paths=(), maximum_result_bytes=64_000_000,
                 pass_fds=()):
    if (not stage or not stage.replace('_','').isalnum() or type(maximum_workers) is not int
            or not 1 <= maximum_workers <= MAX_COMPUTE_WORKERS or not 0 < maximum_result_bytes <= MESSAGE_BOUND):
        raise ValueError('invalid bounded CPU stage configuration')
    memory_policy = apply_memory_policy()
    maximum_workers, capacity_policy = stage_capacity(stage, payloads, maximum_workers)
    from ..v16_3p.runtime import PYTHON
    iterator = iter(payloads)
    initial = []
    for _ in range(maximum_workers):
        try:initial.append(next(iterator))
        except StopIteration:break
    if not initial:
        return
    attempt = ctx.log_dir/'cpu_pool'/ctx.wsi_id/(stage+'_'+str(time.time_ns()))
    lock_path = ctx.manifest_dir/'cpu_pool.lock'
    jobs, completed, processed = [], {}, 0
    task_cpu_seconds = task_wall_seconds = 0.0
    stage_started = time.monotonic()
    peak_buffered_bytes = 0
    error = None
    bindings = _bindings(ctx,function,initializer,bind_paths)
    with ctx.budget.reserve(str(lock_path),16384):
        lock_path.parent.mkdir(parents=True,exist_ok=True)
        with lock_path.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            observed = route_processes(ctx.source_root)
            cpus = sorted(_allowed_cpus())
            occupied = {cpu for row in observed for cpu in row['affinity']}
            free = [cpu for cpu in cpus if cpu not in occupied]
            capacity = min(maximum_workers, MAX_PROCESSES-len(observed), len(initial), len(free))
            # A bounded result and module/runtime working set for each worker.
            extra_buffer = min(256_000_000, capacity * maximum_result_bytes)
            memory_capacity = max(0, int(psutil.virtual_memory().available*.5)-extra_buffer)//(maximum_result_bytes+512_000_000)
            capacity = min(capacity,memory_capacity)
            if capacity < 1:
                raise RuntimeError('no available route CPU worker capacity')
            extra_buffer = min(256_000_000, capacity * maximum_result_bytes)
            wire_budget = capacity * maximum_result_bytes + extra_buffer
            ordinal_window = capacity * 2
            # Initial payloads beyond the admitted pool stay in the parent.
            import itertools
            iterator = itertools.chain(initial[capacity:],iterator)
            json_artifact(ctx,attempt/'specification.json',{'schema':SCHEMA,'UTC':now(),
                'stage':stage,'wsi_id':ctx.wsi_id,'function':function,'initializer':initializer,
                'workers':capacity,'existing_route_processes':observed,'bindings':bindings,
                'maximum_result_bytes':maximum_result_bytes,'one_inflight_per_worker':True,
                'maximum_serialized_results_and_inflight_bytes':wire_budget,
                'maximum_unconsumed_ordinals':ordinal_window,
                'dispatch_on_completion':True,'memory_policy':memory_policy,
                'worker_capacity_policy':capacity_policy, 'dispatch_during_initialization':True,
                'maximum_all_route_processes':MAX_PROCESSES})
            stdout_lifecycle = None
            worker_logs = None
            ready = set()
            buffered_bytes = inflight_bytes = 0
            early_results = 0

            def accept_result(job, packet):
                nonlocal buffered_bytes, inflight_bytes, peak_buffered_bytes
                nonlocal task_cpu_seconds, task_wall_seconds
                message = pickle.loads(packet)
                if message.get('kind') != 'result' or message.get('ordinal') != job['ordinal']:
                    raise RuntimeError('CPU task failed: ' + repr(message))
                task_cpu_seconds += float(message.get('work_cpu_seconds', 0.0))
                task_wall_seconds += float(message.get('work_wall_seconds', 0.0))
                completed[job['ordinal']] = packet
                buffered_bytes += len(packet)
                inflight_bytes -= maximum_result_bytes
                peak_buffered_bytes = max(peak_buffered_bytes, buffered_bytes)
                job['ordinal'] = None
                if buffered_bytes + inflight_bytes > wire_budget:
                    raise RuntimeError('CPU result credit invariant violated')

            def prime_ready(timeout=0):
                nonlocal inflight_bytes, early_results
                waiting = [j for j in jobs if j['process'].pid not in ready or j['ordinal'] is not None]
                for connection in (wait([j['connection'] for j in waiting], timeout=timeout) if waiting else []):
                    job = next(j for j in waiting if j['connection'] is connection)
                    if job['process'].pid in ready:
                        # Drain early results while other children initialize;
                        # a large result must not time out on a full socket.
                        accept_result(job, _receive(connection, maximum_result_bytes, raw=True))
                        early_results += 1
                        continue
                    message = _receive(connection)
                    if message != {'kind':'ready','pid':job['process'].pid}:
                        raise RuntimeError('CPU initializer failed: '+repr(message))
                    ready.add(job['process'].pid)
                    index = job['initial_index']
                    _send(connection, {'kind':'task','ordinal':index,'payload':initial[index]})
                    job['ordinal'] = index
                    inflight_bytes += maximum_result_bytes
            planned_capacity = capacity
            launch_adjustments = []
            try:
                if lifecycle_supported(ctx):
                    worker_logs = WorkerLogGroup(ctx, attempt, capacity, stdout_bytes=LOG_BOUND, records=False)
                for index in range(capacity):
                    current = route_processes(ctx.source_root)
                    occupied_now = {cpu for row in current for cpu in row['affinity']}
                    occupied_now.update(job['cpu'] for job in jobs)
                    free_now = [cpu for cpu in cpus if cpu not in occupied_now]
                    allowed = min(capacity, index + MAX_PROCESSES - len(current), index + len(free_now))
                    if allowed < capacity:
                        launch_adjustments.append({'index':index,'previous_workers':capacity,
                            'admitted_workers':allowed,'observed_processes':len(current)})
                        capacity = allowed
                    if index >= capacity:
                        break
                    cpu = free[index] if free[index] in free_now else free_now[0]
                    worker_attempt = attempt/('worker'+str(index))
                    reservation = (None if worker_logs is not None else
                                   ctx.budget.acquire(str(worker_attempt),LOG_BOUND+65536))
                    job = {'reservation':reservation,'process':None,'connection':None,'stream':None,
                           'thread':None,'errors':[],'ordinal':None,'create_time':None,'remote':None,'cpu':cpu,
                           'initial_index':index}
                    jobs.append(job)
                    if worker_logs is not None:
                        worker_logs.register(job)
                    worker_attempt.mkdir(parents=True,exist_ok=True)
                    stream = (worker_logs.stdout(index)
                              if worker_logs is not None else
                              BoundedFile(worker_attempt/'stdout.log',LOG_BOUND))
                    job['stream'] = stream
                    local, remote = socket.socketpair()
                    job['remote']=remote
                    connection = Connection(local.detach())
                    job['connection'] = connection
                    env = os.environ.copy()
                    env.update({name:'1' for name in THREAD_VARS})
                    env.update(CUDA_VISIBLE_DEVICES='',V16_3P_GPU_UUID='',PYTHONDONTWRITEBYTECODE='1',
                               NUMPY_MADVISE_HUGEPAGE='0',
                               V16_3T_WSI=ctx.wsi_id,V16_3T_DATA_ROOT=str(ctx.data_root))
                    try:
                        ticket = worker_logs.ticket(index) if worker_logs is not None else None
                        log_fds = [row['fd'] for row in ticket['files'].values()] if ticket else []
                        process = subprocess.Popen(['python'],executable=str(PYTHON),stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=ctx.source_root,env=env,
                            pass_fds=tuple(set((*pass_fds,remote.fileno(),lock.fileno(),*log_fds))))
                    except BaseException:
                        remote.close()
                        raise
                    job['process'] = process
                    job['create_time'] = psutil.Process(process.pid).create_time()
                    def drain(job=job,process=process,stream=stream):
                        try:
                            while True:
                                block = process.stdout.read(65536)
                                if not block:break
                                stream.write(block);stream.flush()
                        except BaseException as caught:
                            job['errors'].append(repr(caught))
                            process.terminate()
                        finally:
                            try:stream.close()
                            except BaseException as caught:job['errors'].append('stdout close: '+repr(caught))
                    job['thread'] = threading.Thread(target=drain,daemon=True)
                    job['thread'].start()
                    from .efficient_runtime import bootstrap_code
                    code = ('import os,sys\nos.sched_setaffinity(0,['+str(cpu)+'])\n'
                            "sys.path.insert(0,'src')\n" + bootstrap_code() +
                            "from contextmotifsurv_v16.v16_3t.cpu_pool import worker\n"
                            'worker('+str(remote.fileno())+')\n')
                    process.stdin.write(code.encode());process.stdin.close();remote.close()
                    job['remote']=None
                    _send(connection,{'cpu':cpu,'wsi_id':ctx.wsi_id,'data_root':str(ctx.data_root),
                        'source_root':str(ctx.source_root),'function':function,'initializer':initializer,
                        'init_payload':init_payload,'bind_paths':list(map(str,bind_paths)),
                        'bindings':bindings,'attempt':str(worker_attempt),'maximum_result_bytes':maximum_result_bytes,
                        'worker_log_ticket':ticket})
                    prime_ready()
                capacity = len(jobs)
                if not capacity:
                    raise RuntimeError('route worker capacity changed before any child could be admitted')
                if launch_adjustments:
                    # Put every unassigned initial payload back before later work.
                    # Already running owned workers are kept; scientific order stays exact.
                    iterator = itertools.chain(initial[capacity:planned_capacity], iterator)
                    ordinal_window = capacity * 2
                    wire_budget = capacity * maximum_result_bytes + min(256_000_000, capacity * maximum_result_bytes)
                    json_artifact(ctx,attempt/'launch_admission.json',{'schema':SCHEMA,'UTC':now(),
                        'planned_workers':planned_capacity,'actual_workers':capacity,
                        'adjustments':launch_adjustments,'unassigned_payloads_requeued':planned_capacity-capacity,
                        'maximum_all_route_processes':MAX_PROCESSES})
                # Ready workers compute while remaining workers initialize.
                deadline = time.monotonic()+600
                next_resource_audit = time.monotonic()+5
                while len(ready)<len(jobs):
                    prime_ready(timeout=1)
                    if any(j['process'].poll() is not None for j in jobs) or time.monotonic()>deadline:
                        raise RuntimeError('CPU worker exited or timed out during initialization')
                    if time.monotonic() >= next_resource_audit:
                        route_processes(ctx.source_root)
                        next_resource_audit=time.monotonic()+5
                next_ordinal = capacity
                exhausted = False
                def refill():
                    nonlocal next_ordinal, inflight_bytes, exhausted
                    for idle in jobs:
                        if idle['ordinal'] is not None:
                            continue
                        if (exhausted or next_ordinal-processed >= ordinal_window
                                or buffered_bytes+inflight_bytes+maximum_result_bytes > wire_budget):
                            break
                        try:
                            payload = next(iterator)
                        except StopIteration:
                            exhausted = True
                            break
                        _send(idle['connection'],{'kind':'task','ordinal':next_ordinal,'payload':payload})
                        idle['ordinal']=next_ordinal
                        next_ordinal+=1
                        inflight_bytes+=maximum_result_bytes
                last_progress = time.monotonic()
                while any(j['ordinal'] is not None for j in jobs) or completed or not exhausted:
                    refill()
                    pending=[j for j in jobs if j['ordinal'] is not None]
                    for connection in (wait([j['connection'] for j in pending],timeout=1) if pending else []):
                        packet = _receive(connection,maximum_result_bytes,raw=True)
                        job = next(j for j in jobs if j['connection'] is connection)
                        accept_result(job, packet)
                        del packet
                        last_progress=time.monotonic()
                        refill()
                    while processed in completed:
                        packet=completed.pop(processed)
                        buffered_bytes-=len(packet)
                        result=pickle.loads(packet)['value']
                        del packet
                        refill()
                        yield result
                        del result
                        processed+=1
                        refill()
                    if not any(j['ordinal'] is not None for j in jobs) and completed:
                        raise RuntimeError('CPU ordered result sequence has a gap')
                    if any(j['process'].poll() is not None or j['errors'] for j in jobs):
                        raise RuntimeError('CPU worker exited before ordered pool completion')
                    if time.monotonic()-last_progress>3600:
                        raise RuntimeError('CPU stage made no task progress for one hour')
                    if time.monotonic() >= next_resource_audit:
                        route_processes(ctx.source_root)
                        next_resource_audit=time.monotonic()+5
                for job in jobs:_send(job['connection'],{'kind':'stop'})
                for job in jobs:
                    if job['process'].wait(timeout=60)!=0:
                        raise RuntimeError('CPU worker shutdown failed')
                if _bindings(ctx,function,initializer,bind_paths) != bindings:
                    raise ValueError('CPU pool source/storage changed during processing')
            except BaseException as caught:
                error=caught
                raise
            finally:
                cleanup_errors=[]
                for job in jobs:
                    process=job['process']
                    try:
                        if process is not None and process.poll() is None:
                            process.terminate()
                    except BaseException as caught:
                        cleanup_errors.append('CPU terminate: '+repr(caught))
                for job in jobs:
                    process=job['process']
                    try:
                        if process is not None:
                            try:process.wait(timeout=10)
                            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
                    except BaseException as caught:
                        cleanup_errors.append('CPU reap: '+repr(caught))
                    for stream in (process.stdin if process is not None else None,
                                   job['remote'],job['connection']):
                        try:
                            if stream is not None:stream.close()
                        except BaseException as caught:
                            cleanup_errors.append('CPU connection close: '+repr(caught))
                    thread=job['thread']
                    try:
                        if thread is not None and thread.ident is not None:
                            thread.join(timeout=10)
                            if thread.is_alive():cleanup_errors.append('CPU stdout thread did not stop')
                        elif job['stream'] is not None:job['stream'].close()
                    except BaseException as caught:
                        cleanup_errors.append('CPU stdout cleanup: '+repr(caught))
                    cleanup_errors.extend('CPU stdout drain: '+item for item in job['errors'])
                    if process is not None and process.stdout is not None and (thread is None or not thread.is_alive()):
                        try:process.stdout.close()
                        except BaseException as caught:cleanup_errors.append('CPU stdout close: '+repr(caught))
                # Reap every child before any budget operation can fail.
                for job in jobs:
                    if job['process'] is not None and job['process'].poll() is None:continue
                    if job['thread'] is not None and job['thread'].is_alive():continue
                    if job['reservation'] is None:continue
                    try:ctx.budget.release(job['reservation'],'failed_retained' if error else 'complete')
                    except BaseException as caught:cleanup_errors.append('reservation release: '+repr(caught))
                if stdout_lifecycle is not None and stdout_lifecycle.started and not stdout_lifecycle.closed:
                    try:
                        if any((job['process'] is not None and job['process'].poll() is None)
                               or (job['thread'] is not None and job['thread'].is_alive()) for job in jobs):
                            raise RuntimeError('CPU child/drain still alive; stdout reservation retained')
                        failure = error or (RuntimeError('; '.join(cleanup_errors)) if cleanup_errors else None)
                        stdout_lifecycle.__exit__(type(failure) if failure else None, failure,
                                                  failure.__traceback__ if failure else None)
                    except BaseException as caught:
                        cleanup_errors.append('stdout lifecycle release: '+repr(caught))
                if worker_logs is not None:
                    try:
                        failure = error or (RuntimeError('; '.join(cleanup_errors)) if cleanup_errors else None)
                        worker_logs.close(failure)
                    except BaseException as caught:
                        cleanup_errors.append('worker log group release: '+repr(caught))
                failed = error is not None or bool(cleanup_errors)
                json_artifact(ctx,attempt/('failure.json' if failed else 'complete.json'),{
                    'schema':SCHEMA,'UTC':now(),'stage':stage,'processed':processed,
                    'elapsed_seconds':time.monotonic()-stage_started,
                    'results_received_during_initialization':early_results,
                    'task_cpu_seconds':task_cpu_seconds, 'task_wall_seconds':task_wall_seconds,
                    'task_cpu_fraction':task_cpu_seconds/task_wall_seconds if task_wall_seconds else None,
                    'worker_capacity_policy':capacity_policy, 'engineering_timings':snapshot(),
                    'peak_buffered_serialized_result_bytes':peak_buffered_bytes,
                    'status':'failed' if failed else 'complete','error':repr(error) if error else None,
                    'cleanup_errors':cleanup_errors,'children':[{'pid':j['process'].pid,
                        'create_time':j['create_time'],'returncode':j['process'].returncode}
                        for j in jobs if j['process'] is not None]})
                if cleanup_errors:
                    raise RuntimeError('; '.join(cleanup_errors))
