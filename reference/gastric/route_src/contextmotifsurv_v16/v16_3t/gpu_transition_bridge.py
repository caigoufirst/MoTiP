"""A one-shot, idle CUDA bridge across the explicitly controlled version switch.

Four single-core holders plus one blocking manager; no ledger access by these
processes. All persistent records are preallocated and charged before launch.
The private socket lives in /tmp, outside regular-file-only data inventories.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pipe
from multiprocessing.connection import Client, Connection, Listener, wait

import psutil

from .gpu_continuity import SCHEMA, HOLD_BYTES, same_process, FIXED_GPUS
from .gpu_residency import MESSAGE_BOUND, protect_parent

BRIDGE_SCHEMA='v16_3t_one_shot_CUDA_transition_bridge.1'


def source_bindings():
    from . import gpu_residency
    paths=[Path(__file__),Path(__file__).with_name('gpu_continuity.py'),Path(gpu_residency.__file__)]
    return {str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def keeper(slot,uuid,descriptor,parent_pid,parent_created):
    from .execution_policy import apply_memory_policy
    apply_memory_policy()
    os.sched_setaffinity(0,[42+slot])
    protect_parent(parent_pid,parent_created)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=uuid:
        raise ValueError('CUDA bridge GPU identity mismatch')
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    allocation=torch.empty(HOLD_BYTES,dtype=torch.uint8,device='cuda')
    torch.cuda.synchronize()
    connection=Connection(descriptor)
    try:
        connection.send_bytes(json.dumps(dict(schema=SCHEMA,status='parked',pid=os.getpid(),
            create_time=psutil.Process().create_time(),slot=slot,GPU_UUID=uuid,
            hold_bytes=HOLD_BYTES,scientific_writers_closed=True,
            role='transition_holder_no_ledger_or_scientific_writes')).encode())
        command=connection.recv_bytes(MESSAGE_BOUND)
        if command!=b'release':raise ValueError('unknown CUDA bridge command')
    except EOFError:
        pass
    finally:
        connection.close()
        del allocation


def replacement_visible(value,uuid):
    if value.get('GPU_UUID')!=uuid or not same_process(value):
        raise ValueError('invalid replacement CUDA process')
    output=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,gpu_uuid',
        '--format=csv,noheader,nounits'],text=True,timeout=15)
    matches=[line.split(',') for line in output.splitlines()]
    if not any(len(row)==3 and [p.strip() for p in row]==[str(value['pid']),'python',uuid] for row in matches):
        raise ValueError('replacement CUDA context is not present on its exact GPU')


def manager(directory):
    from .execution_policy import apply_memory_policy
    from .runtime_efficient import PreallocatedOutput,RECORD_BOUND
    from ..v16_3p.runtime import PYTHON
    apply_memory_policy();os.sched_setaffinity(0,[46])
    directory=Path(directory)
    spec=json.loads((directory/'bridge_spec.json').read_text())
    if spec.get('schema')!=BRIDGE_SCHEMA or spec.get('source_sha256')!=source_bindings():
        raise ValueError('CUDA bridge source/specification changed')
    if tuple(spec['GPU_UUIDs']) != FIXED_GPUS:
        raise ValueError('CUDA bridge requires the exact four existing GPUs')
    socket=Path(spec['socket'])
    if socket.parent.parent!=Path('/tmp') or not socket.parent.name.startswith('v163t_gpu_bridge_'):
        raise ValueError('bridge IPC must be in its private /tmp directory')
    socket.parent.mkdir(mode=0o700,exist_ok=False)
    ready=PreallocatedOutput(directory/'ready.json',RECORD_BOUND)
    finished=PreallocatedOutput(directory/'finished.json',RECORD_BOUND)
    jobs=[];listener=None;error=None;transitions=[]
    identity=dict(pid=os.getpid(),create_time=psutil.Process().create_time())
    try:
        for slot,uuid in enumerate(spec['GPU_UUIDs']):
            parent,remote=Pipe(duplex=True)
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuid,V16_3P_GPU_UUID=uuid)
            process=subprocess.Popen(['python'],executable=str(PYTHON),stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=env,cwd=spec['source_root'],
                pass_fds=(remote.fileno(),))
            created=psutil.Process(process.pid).create_time()
            program=("import sys\nsys.path.insert(0,'src')\n"
                "from contextmotifsurv_v16.v16_3t.gpu_transition_bridge import keeper\n"
                f"keeper({slot},{uuid!r},{remote.fileno()},{identity['pid']},{identity['create_time']!r})\n")
            process.stdin.write(program.encode());process.stdin.close();remote.close()
            jobs.append(dict(process=process,create_time=created,connection=parent,slot=slot,uuid=uuid,retired=False))
        pending={job['connection']:job for job in jobs};identities=[]
        deadline=time.monotonic()+45
        while pending:
            if time.monotonic()>deadline:raise TimeoutError('CUDA bridge startup exceeded bound')
            if any(job['process'].poll() is not None for job in jobs):raise RuntimeError('CUDA bridge holder failed')
            for connection in wait(list(pending),timeout=1):
                job=pending[connection];row=json.loads(connection.recv_bytes(MESSAGE_BOUND))
                if (row.get('pid')!=job['process'].pid or row.get('create_time')!=job['create_time']
                        or row.get('GPU_UUID')!=job['uuid'] or row.get('slot')!=job['slot']
                        or row.get('schema')!=SCHEMA or row.get('status')!='parked' or not same_process(row)):
                    raise ValueError('CUDA bridge holder acknowledgement mismatch')
                replacement_visible(row,job['uuid'])
                identities.append(row);del pending[connection]
        identities.sort(key=lambda row:row['slot'])
        listener=Listener(str(socket),family='AF_UNIX',authkey=bytes.fromhex(spec['authkey']))
        ready.record(dict(schema=BRIDGE_SCHEMA,status='all_four_held',manager=identity,holders=identities,
            source_sha256=source_bindings(),scientific_or_ledger_access=False,UTC_epoch=time.time()))
        while not all(job['retired'] for job in jobs):
            with listener.accept() as connection:
                command=json.loads(connection.recv_bytes(MESSAGE_BOUND))
                if any(not job['retired'] and job['process'].poll() is not None for job in jobs):
                    raise RuntimeError('CUDA bridge holder unexpectedly exited')
                operation=command.get('operation')
                if operation=='status':
                    connection.send_bytes(json.dumps(dict(status='holding',manager=identity,
                        remaining=[job['slot'] for job in jobs if not job['retired']])).encode())
                    continue
                if operation not in ('retire','abort'):raise ValueError('unknown bridge control operation')
                selected=jobs if operation=='abort' else [job for job in jobs if job['uuid']==command.get('GPU_UUID')]
                if not selected:raise ValueError('unknown GPU bridge slot')
                for job in selected:
                    if job['retired']:
                        if operation=='abort':continue
                        raise ValueError('CUDA bridge slot retired twice')
                    if operation=='retire':replacement_visible(command['successor'],job['uuid'])
                    job['connection'].send_bytes(b'release')
                    if job['process'].wait(timeout=15)!=0:raise RuntimeError('CUDA bridge holder exit failed')
                    job['retired']=True;job['connection'].close()
                    transitions.append(dict(operation=operation,GPU_UUID=job['uuid'],
                        successor=command.get('successor'),old_pid=job['process'].pid,UTC_epoch=time.time()))
                connection.send_bytes(json.dumps(dict(status='acknowledged',closed=all(job['retired'] for job in jobs))).encode())
    except BaseException as caught:
        error=repr(caught);raise
    finally:
        for job in jobs:
            if job['process'].poll() is None:
                job['process'].terminate()
                try:job['process'].wait(timeout=10)
                except subprocess.TimeoutExpired:job['process'].kill();job['process'].wait(timeout=10)
            job['connection'].close()
        if listener is not None:listener.close()
        if socket.exists():socket.unlink()
        if socket.parent.exists():socket.parent.rmdir()
        finished.record(dict(schema=BRIDGE_SCHEMA,status='failed' if error else 'complete',error=error,
            manager=identity,transitions=transitions,all_own_holders_exited=all(job['process'].poll() is not None for job in jobs),
            automatic_restart=False,UTC_epoch=time.time()))
        ready.close();finished.close()


class RemoteBridge:
    def __init__(self,directory):
        self.directory=Path(directory)
        self.spec=json.loads((self.directory/'bridge_spec.json').read_text())
        self.ready=json.loads((self.directory/'ready.json').read_text())
        if (self.spec.get('schema')!=BRIDGE_SCHEMA or self.spec.get('source_sha256')!=source_bindings()
                or self.ready.get('schema')!=BRIDGE_SCHEMA or self.ready.get('status')!='all_four_held'
                or self.ready.get('source_sha256')!=source_bindings()
                or self.ready.get('scientific_or_ledger_access') is not False):
            raise ValueError('unbound or unready CUDA transition bridge')
        self.identities=self.ready['holders'];self.closed=False;self.retired=set()
        if (len(self.identities)!=4 or [r['GPU_UUID'] for r in self.identities]!=self.spec['GPU_UUIDs']
                or [r['slot'] for r in self.identities]!=list(range(4))):
            raise ValueError('bridge four-GPU assignment changed')
        self.check_parked()

    def _request(self,value):
        with Client(self.spec['socket'],family='AF_UNIX',authkey=bytes.fromhex(self.spec['authkey'])) as connection:
            connection.send_bytes(json.dumps(value,allow_nan=False).encode())
            if not connection.poll(30):raise TimeoutError('CUDA bridge control deadline')
            return json.loads(connection.recv_bytes(MESSAGE_BOUND))

    def nonallocators(self):
        self.check_parked()
        status=self._request({'operation':'status'})
        if status.get('remaining')!=list(range(4)) or status.get('manager')!=self.ready['manager']:
            raise ValueError('bridge is no longer at its all-held allocator cutover boundary')
        return [self.ready['manager'],*self.identities]

    def check_parked(self):
        if not same_process(self.ready['manager']):raise RuntimeError('GPU bridge manager identity changed')
        if any(row['GPU_UUID'] not in self.retired and not same_process(row) for row in self.identities):
            raise RuntimeError('GPU bridge holder ended before replacement')

    def retire(self,uuid,successor):
        if uuid in self.retired:raise ValueError('bridge slot already retired')
        result=self._request(dict(operation='retire',GPU_UUID=uuid,successor=successor))
        if result.get('status')!='acknowledged':raise ValueError('bridge did not acknowledge successor')
        self.retired.add(uuid);self.closed=result['closed']

    def close(self,abort=False):
        if self.closed:return
        result=self._request({'operation':'abort'})
        if result.get('closed') is not True:raise ValueError('bridge failed to release its own contexts')
        self.closed=True
