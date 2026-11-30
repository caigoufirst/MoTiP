"""Keep a verified CUDA holder until its exact successor has loaded CUDA.

Between WSIs the old resident empties only its unused Torch cache, keeps a
64 MiB CUDA allocation, unlocks the cooperative file and blocks on its pipe.
Its successor acknowledges a real GPU process before the old holder exits.
No numerical operator, precision setting or inference batch is changed.
"""
from pathlib import Path
import fcntl
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from multiprocessing.connection import Connection, wait

import psutil

from . import gpu_residency as resident

SCHEMA = 'v16_3t_GPU_continuous_ownership.1'
ENV = 'V16_3T_GPU_HANDOFF_HOLDERS'
HOLD_BYTES = 64 << 20
FIXED_GPUS = ('GPU-d238aaab-92aa-eb26-0087-5d3c9df1f5a1',
    'GPU-a16d770d-d592-376a-4049-4a9ff40750e9',
    'GPU-10b9c9f9-3b7b-e9a7-7c2f-d5dccab682f1',
    'GPU-b36e1e80-a05e-2063-0658-7b84a35ba2f2')
_OriginalGroup = resident.ResidentGroup
_original_worker = resident.worker
_INSTALLED = False
_PARKED = None
_NOTIFY = None
_NOTIFIED = False
_LOCK_PATH = None


def same_process(row):
    try:
        process = psutil.Process(row['pid'])
        return (process.create_time() == row['create_time'] and process.uids().real == os.getuid()
                and process.name() == 'python' and process.cmdline() == ['python']
                and process.status() != psutil.STATUS_ZOMBIE)
    except psutil.NoSuchProcess:
        return False


def holders():
    rows = json.loads(os.environ.get(ENV, '[]'))
    if (not isinstance(rows, list) or len(rows) > 4
            or len({r['GPU_UUID'] for r in rows}) != len(rows)
            or len({r['pid'] for r in rows}) != len(rows)):
        raise ValueError('GPU handoff requires at most four distinct exact holders')
    for row in rows:
        if (row.get('schema') != SCHEMA or row.get('status') != 'parked'
                or type(row.get('pid')) is not int or row['pid'] <= 0
                or not isinstance(row.get('create_time'), (int, float))
                or type(row.get('slot')) is not int or not 0 <= row['slot'] < 4
                or row.get('GPU_UUID') != FIXED_GPUS[row['slot']]
                or row.get('hold_bytes') != HOLD_BYTES
                or row.get('scientific_writers_closed') is not True):
            raise ValueError('invalid GPU holder identity')
    return rows


def parse_snapshot(xml, uuid, *, require_idle, expected, self_pid, validate_identity=same_process):
    """Original foreign-process and idle checks plus exact owned-holder proof."""
    from .replay import BAD_GPU, utc
    if uuid == BAD_GPU:
        raise RuntimeError('known_failed_GPU_quarantined')
    doc = ET.fromstring(xml)
    gpu = next((g for g in doc.findall('gpu') if g.findtext('uuid') == uuid), None)
    if gpu is None or gpu.find('processes') is None:
        raise RuntimeError('GPU process visibility unavailable')
    processes = [{'pid':p.findtext('pid'), 'name':p.findtext('process_name'), 'type':p.findtext('type')}
                 for p in gpu.findall('processes/process_info')]
    selected = [row for row in expected if row['GPU_UUID'] == uuid]
    admitted = []
    for row in selected:
        matches = [p for p in processes if p['pid'] == str(row['pid'])]
        if matches:
            if len(matches) != 1 or matches[0]['name'] != 'python' or matches[0]['type'] != 'C' or not validate_identity(row):
                raise RuntimeError('GPU holder identity changed')
            admitted.append(row)
    own = any(p['pid'] == str(self_pid) and p['name'] == 'python' and p['type'] == 'C' for p in processes)
    if selected and not admitted and not own:
        raise RuntimeError('previous CUDA holder disappeared before successor ownership')
    allowed = {str(row['pid']) for row in admitted}
    others = [p for p in processes if not (p['type'] == 'G' and p['name'] == '/usr/lib/xorg/Xorg')
              and not (p['pid'] in allowed and p['name'] == 'python')
              and not (not require_idle and p['pid'] == str(self_pid) and p['name'] == 'python')]
    util = gpu.findtext('utilization/gpu_util')
    if others or (require_idle and util != '0 %'):
        raise RuntimeError(('GPU_not_idle', uuid, util, others))
    return {'UTC':utc(), 'GPU_UUID':uuid, 'name':gpu.findtext('product_name'),
        'driver':doc.findtext('driver_version'), 'pci_bus':gpu.findtext('pci/pci_bus_id'),
        'utilization':util, 'processes':processes, 'resident_Xorg_exception':True,
        'known_bad_GPU_quarantined':BAD_GPU, 'owned_handoff_holders':admitted,
        'continuous_handoff_policy':SCHEMA}


def gpu_snapshot(uuid, *, require_idle=True):
    global _NOTIFIED
    import subprocess
    xml = subprocess.check_output(['nvidia-smi','-q','-x'],text=True,timeout=15)
    value = parse_snapshot(xml, uuid, require_idle=require_idle, expected=holders(), self_pid=os.getpid())
    if not require_idle and _NOTIFY is not None and not _NOTIFIED:
        if any(p['pid'] == str(os.getpid()) and p['name'] == 'python' for p in value['processes']):
            _NOTIFY(value)
            _NOTIFIED = True
    return value


def block_until_release(connection, identity):
    connection.send_bytes(json.dumps(identity,allow_nan=False).encode())
    allocation = None
    while True:
        try:
            command = connection.recv_bytes(resident.MESSAGE_BOUND)
        except EOFError:
            return
        if command == b'release':
            return
        if command != b'park' or allocation is not None:
            raise ValueError('unknown/repeated GPU handoff command')
        import torch
        import gc
        gc.collect()
        torch.cuda.synchronize()
        if torch.cuda.memory_allocated() != 0:
            raise RuntimeError('inference still owns live tensors at GPU handoff')
        torch.cuda.empty_cache()
        allocation = torch.empty(HOLD_BYTES, dtype=torch.uint8, device='cuda')
        torch.cuda.synchronize()
        descriptors = []
        for path in Path('/proc/self/fd').iterdir():
            try:
                if os.readlink(path) == str(_LOCK_PATH):
                    descriptors.append(int(path.name))
            except FileNotFoundError:
                continue
        if len(descriptors) != 1:
            raise RuntimeError('cannot identify exactly one owned cooperative GPU lock')
        fcntl.flock(descriptors[0], fcntl.LOCK_UN)
        parked = dict(schema=SCHEMA,status='parked',pid=os.getpid(),
            create_time=psutil.Process().create_time(),slot=identity['slot'],GPU_UUID=identity['GPU_UUID'],
            wsi_id=identity['wsi_id'],hold_bytes=HOLD_BYTES,scientific_writers_closed=True,
            torch_reserved_bytes=torch.cuda.memory_reserved(),UTC_epoch=time.time())
        connection.send_bytes(json.dumps(parked,allow_nan=False).encode())


def worker(ctx, module_name, function_name, slot, descriptor, parent_pid, parent_created):
    global _NOTIFY, _LOCK_PATH
    notify = Connection(os.dup(descriptor))
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    _LOCK_PATH = ctx.source_root.parents[1] / 'resource_reservations' / (uuid + '.lock')
    def loaded(snapshot):
        notify.send_bytes(json.dumps(dict(schema=SCHEMA,status='successor_CUDA_loaded',
            pid=os.getpid(),create_time=psutil.Process().create_time(),wsi_id=ctx.wsi_id,
            slot=slot,GPU_UUID=uuid,gpu_snapshot=snapshot),allow_nan=False).encode())
        # No forward or CuPy startup while the old context occupies memory;
        # keep the numerical worker's workspace availability unchanged.
        if not notify.poll(90):
            raise TimeoutError('controller did not complete predecessor GPU release')
        if notify.recv_bytes(resident.MESSAGE_BOUND) != b'predecessor_released':
            raise ValueError('invalid predecessor CUDA release acknowledgement')
    _NOTIFY = loaded
    try:
        return _original_worker(ctx,module_name,function_name,slot,descriptor,parent_pid,parent_created)
    finally:
        _NOTIFY = None
        notify.close()


def check_parked():
    if _PARKED is not None:
        _PARKED.check_parked()


def retire(uuid, successor):
    global _PARKED
    if _PARKED is not None:
        _PARKED.retire(uuid,successor)
        if _PARKED.closed:
            _PARKED = None
            os.environ.pop(ENV,None)


class ResidentGroup(_OriginalGroup):
    def check(self):
        super().check()
        check_parked()

    def check_parked(self):
        for job in self.jobs:
            if not job.get('retired') and (job['process'].poll() is not None or job['errors']):
                raise RuntimeError('old CUDA holder ended before verified successor')

    def park(self):
        if len(self.identities) != 4 or self.closed:
            raise ValueError('GPU handoff requires all four completed resident slots')
        for job in self.jobs:
            job['connection'].send_bytes(b'park')
        pending = {job['connection']:job for job in self.jobs}
        values=[]
        deadline=time.monotonic()+45
        while pending:
            self.check_parked()
            if time.monotonic()>deadline:
                raise TimeoutError('GPU holder did not acknowledge bounded parking')
            for connection in wait(list(pending),timeout=1):
                job=pending[connection]
                value=json.loads(connection.recv_bytes(resident.MESSAGE_BOUND))
                if (value.get('schema') != SCHEMA or value.get('status') != 'parked'
                        or value.get('pid') != job['process'].pid or value.get('create_time') != job['create_time']
                        or value.get('GPU_UUID') != job['uuid'] or value.get('slot') != job['slot']
                        or value.get('scientific_writers_closed') is not True or value.get('hold_bytes') != HOLD_BYTES
                        or not same_process(value)):
                    raise ValueError('GPU parking identity mismatch')
                values.append(value);del pending[connection]
        values.sort(key=lambda row:row['slot'])
        return values

    def retire(self, uuid, successor):
        job=next(job for job in self.jobs if job['uuid']==uuid)
        if job.get('retired'):
            raise ValueError('GPU holder retired twice')
        if not same_process(successor):
            raise ValueError('successor identity changed before GPU retirement')
        job['connection'].send_bytes(b'release')
        if job['process'].wait(timeout=15)!=0:
            raise RuntimeError('old CUDA holder failed during orderly retirement')
        self._finish_log(job,'complete')
        job['connection'].close();job['retired']=True
        self.closed=all(row.get('retired') for row in self.jobs)

    def wait_detected(self):
        from .setup import json_artifact
        pending={job['connection']:job for job in self.jobs}
        loaded=set(); transitions=[]
        try:
            while pending:
                self.check()
                for connection in wait(list(pending),timeout=1):
                    job=pending[connection]
                    value=json.loads(connection.recv_bytes(resident.MESSAGE_BOUND))
                    if (value.get('pid')!=job['process'].pid or value.get('create_time')!=job['create_time']
                            or value.get('wsi_id')!=self.ctx.wsi_id or value.get('slot')!=job['slot']
                            or value.get('GPU_UUID')!=job['uuid']):
                        raise ValueError('resident GPU message identity mismatch')
                    if value.get('schema')==SCHEMA and value.get('status')=='successor_CUDA_loaded':
                        if job['slot'] in loaded:
                            raise ValueError('duplicate successor CUDA acknowledgement')
                        snapshot=value.get('gpu_snapshot',{})
                        if (snapshot.get('GPU_UUID')!=job['uuid'] or not any(p.get('pid')==str(job['process'].pid)
                                and p.get('name')=='python' for p in snapshot.get('processes',[]))):
                            raise ValueError('successor did not prove actual CUDA presence')
                        retire(job['uuid'],value)
                        connection.send_bytes(b'predecessor_released')
                        loaded.add(job['slot']);transitions.append(value)
                        json_artifact(self.ctx,self.ctx.provenance_dir/'engineering/gpu_continuity'/self.ctx.wsi_id/
                            ('slot%d_%d.json'%(job['slot'],job['process'].pid)),value)
                        continue
                    if (value.get('schema')!=resident.SCHEMA or value.get('status')!='idle_after_detection'
                            or job['slot'] not in loaded or value.get('all_scientific_writers_and_helpers_closed') is not True):
                        raise ValueError('resident completion before verified CUDA ownership')
                    self._finish_log(job,'complete')
                    self.identities.append(value);del pending[connection]
            self.check()
            self.identities.sort(key=lambda row:row['slot'])
            path=self.ctx.provenance_dir/'engineering/gpu_residency'/self.ctx.wsi_id/(str(time.time_ns())+'.json')
            json_artifact(self.ctx,path,dict(schema=resident.SCHEMA,status='all_four_idle',workers=self.identities,
                no_active_stdout_reservations=True,all_task_python_limit=48,CPU_workers_count_resident_GPUs=True,
                continuous_handoff_policy=SCHEMA,successor_CUDA_acknowledgements=transitions))
            print(json.dumps(dict(stage='GPU_resident_during_CPU',wsi_id=self.ctx.wsi_id,workers=self.identities)),flush=True)
            return self.identities
        except BaseException:
            self.close(abort=True)
            raise


def install():
    global _INSTALLED
    if _INSTALLED:return
    from . import replay,inference
    replay.gpu_snapshot=inference.gpu_snapshot=gpu_snapshot
    resident.block_until_release=block_until_release
    resident.worker=worker
    resident.ResidentGroup=ResidentGroup
    _INSTALLED=True


def install_controller(initial_bridge=None):
    global _PARKED
    install()
    from . import controller_resident as controller,setup_efficient
    if initial_bridge is not None:
        _PARKED=initial_bridge
        os.environ[ENV]=json.dumps(initial_bridge.identities)
    original_release=controller.release_gpu_residents
    def release(abort=False):
        global _PARKED
        if abort:
            try:
                original_release(abort=True)
            finally:
                if _PARKED is not None:
                    _PARKED.close(abort=True);_PARKED=None
                os.environ.pop(ENV,None)
            return
        group=controller.GPU_RESIDENTS
        if group is not None:
            if _PARKED is not None:
                raise RuntimeError('previous GPU transfer is still in flight')
            values=group.park()
            _PARKED=group
            controller.GPU_RESIDENTS=None
            os.environ[ENV]=json.dumps(values)
    controller.release_gpu_residents=release
    def freeze(ctx,uuids):
        release()
        return setup_efficient.freeze_wsi(ctx,uuids)
    controller.freeze_wsi=freeze
