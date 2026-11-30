"""Transfer completed CUDA residents through a proved external idle bridge.

CPU stages retain the original numerical PIDs and caches. At a WSI boundary,
four small holders are proved visible before those PIDs exit. The unchanged
successor acknowledgement protocol then retires each holder. No old resident
is asked to introspect live tensors or discover its lock fd after logging ends.
"""
from pathlib import Path
import hashlib
import json
import os
import secrets
import subprocess
import time

import psutil

from . import gpu_continuity as continuity
from . import gpu_transition_bridge as bridge

POLICY = 'v16_3t_external_boundary_CUDA_bridge.1'
_INSTALLED = False


def source_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def prepare_bridge(ctx, directory):
    from .runtime_efficient import RECORD_BOUND
    from .setup import json_artifact
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError('one-shot GPU bridge already exists')
    for name, status in [('ready.json', 'not_started'), ('finished.json', 'not_finished'),
                         ('failure.json', 'not_failed')]:
        with ctx.budget.artifact(directory / name, RECORD_BOUND + 65536) as output:
            os.posix_fallocate(output.fileno(), 0, RECORD_BOUND)
            output.write(json.dumps({'status': status}).encode().ljust(RECORD_BOUND, b' '))
    token = secrets.token_hex(24)
    json_artifact(ctx, directory / 'bridge_spec.json', dict(schema=bridge.BRIDGE_SCHEMA,
        source_sha256=bridge.source_bindings(), source_root=str(ctx.source_root),
        GPU_UUIDs=list(continuity.FIXED_GPUS), authkey=secrets.token_hex(32),
        socket='/tmp/v163t_gpu_bridge_' + token + '/control.sock'))
    os.chmod(directory / 'bridge_spec.json', 0o600)


class BoundaryBridge(bridge.RemoteBridge):
    def __init__(self, directory, process):
        self.process = process
        super().__init__(directory)

    def _reap(self):
        if self.closed and self.process.wait(timeout=15) != 0:
            raise RuntimeError('boundary bridge manager failed during retirement')

    def retire(self, uuid, successor):
        super().retire(uuid, successor)
        self._reap()

    def close(self, abort=False):
        super().close(abort=abort)
        self._reap()


def start_bridge(ctx, directory, *, protect_controller=True):
    from . import runtime_efficient as runtime
    from ..v16_3p.runtime import PYTHON
    directory = Path(directory)
    # Five transient processes; all other task Python, including this caller,
    # count against the unchanged total of 48.
    if len(runtime.other_route_processes()) + 1 + 5 > 48:
        raise RuntimeError('insufficient task Python capacity for GPU handoff')
    if json.loads((directory / 'ready.json').read_text()) != {'status': 'not_started'}:
        raise ValueError('CUDA bridge is one-shot and has already started')
    parent = psutil.Process()
    program = "import sys,os,traceback,time\nsys.path.insert(0,'src')\n"
    if protect_controller:
        program += ('from contextmotifsurv_v16.v16_3t.gpu_residency import protect_parent\n'
                    f'protect_parent({parent.pid},{parent.create_time()!r})\n')
    program += ("from pathlib import Path\n"
        "from contextmotifsurv_v16.v16_3t.runtime_efficient import PreallocatedOutput,RECORD_BOUND\n"
        f"_failure=PreallocatedOutput(Path({str(directory/'failure.json')!r}),RECORD_BOUND)\n"
        "try:\n"
        "    from contextmotifsurv_v16.v16_3t.gpu_transition_bridge import manager\n"
        f"    manager({str(directory)!r})\n"
        "except BaseException as error:\n"
        "    _failure.record(dict(status='failed',error=repr(error)[:4096],"
        "traceback=traceback.format_exc()[-24000:],UTC_epoch=time.time()))\n"
        "    raise\n"
        "finally:\n    _failure.close()\n")
    process = subprocess.Popen(['python'], executable=str(PYTHON), stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=ctx.source_root,
        start_new_session=not protect_controller)
    created = psutil.Process(process.pid).create_time()
    try:
        process.stdin.write(program.encode())
        process.stdin.close()
        deadline = time.monotonic() + 55
        while True:
            ready = json.loads((directory / 'ready.json').read_text())
            if ready.get('status') == 'all_four_held':
                client = BoundaryBridge(directory, process)
                client.nonallocators()
                for row in client.identities:
                    bridge.replacement_visible(row, row['GPU_UUID'])
                return client
            if process.poll() is not None:
                raise RuntimeError('CUDA bridge failed before readiness; see ' + str(directory))
            if time.monotonic() > deadline:
                raise TimeoutError('CUDA bridge readiness exceeded bounded deadline')
            time.sleep(.1)
    except BaseException:
        runtime.stop_owned(process, created)
        raise


def require_completed(group):
    if group.closed or len(group.identities) != 4 or len(group.jobs) != 4:
        raise ValueError('handoff requires four completed GPU residents')
    group.check()
    expected = {(job['process'].pid, job['create_time'], job['slot'], job['uuid'])
                for job in group.jobs}
    actual = {(row['pid'], row['create_time'], row['slot'], row['GPU_UUID'])
              for row in group.identities}
    if (actual != expected or {row['GPU_UUID'] for row in group.identities} != set(continuity.FIXED_GPUS)
            or any(row.get('all_scientific_writers_and_helpers_closed') is not True
                   for row in group.identities)
            or any(not job.get('log_released') for job in group.jobs)):
        raise ValueError('GPU residents are not at the closed scientific writer boundary')
    for row in group.identities:
        bridge.replacement_visible(row, row['GPU_UUID'])
    # Foreign CUDA clients are never silently admitted alongside the old PIDs.
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
        '--format=csv,noheader,nounits'], text=True, timeout=15)
    allowed = {(row['GPU_UUID'], str(row['pid'])) for row in group.identities}
    for line in output.splitlines():
        uuid, pid = [value.strip() for value in line.split(',')]
        if uuid in continuity.FIXED_GPUS and (uuid, pid) not in allowed:
            raise RuntimeError('foreign CUDA process blocks boundary transfer')


def transfer(group, *, prepare=prepare_bridge, start=start_bridge, validate=require_completed):
    from .setup import json_artifact
    if continuity._PARKED is not None:
        raise RuntimeError('previous CUDA handoff is still in flight')
    validate(group)
    directory = (group.ctx.provenance_dir / 'engineering/gpu_boundary_bridges'
                 / group.ctx.wsi_id / str(time.time_ns()))
    prepare(group.ctx, directory)
    client = start(group.ctx, directory)
    # Register cleanup ownership before releasing any old resident. On failure
    # the controller's original abort path closes both sets of owned processes.
    continuity._PARKED = client
    os.environ[continuity.ENV] = json.dumps(client.identities)
    json_artifact(group.ctx, directory / 'before_old_release.json', dict(policy=POLICY,
        old_residents=group.identities, holders=client.identities,
        all_four_successors_visible_before_old_release=True, UTC_epoch=time.time()))
    group.close()
    client.check_parked()
    json_artifact(group.ctx, directory / 'transfer.json', dict(policy=POLICY,
        status='old_residents_closed_four_bridges_held', old_residents=group.identities,
        holders=client.identities, no_numerical_work_in_bridge=True, UTC_epoch=time.time()))
    return client


def install(expected_sha256):
    global _INSTALLED
    if source_sha256() != expected_sha256:
        raise ValueError('boundary GPU handoff source changed')
    if _INSTALLED:
        return
    original_install = continuity.install_controller

    def install_controller(initial_bridge=None):
        original_install(initial_bridge)
        from . import controller_resident as controller, setup_efficient
        original_release = controller.release_gpu_residents

        def release(abort=False):
            if abort:
                return original_release(abort=True)
            group = controller.GPU_RESIDENTS
            if group is not None:
                transfer(group)
                controller.GPU_RESIDENTS = None

        def freeze(ctx, uuids):
            release()
            return setup_efficient.freeze_wsi(ctx, uuids)

        controller.release_gpu_residents = release
        controller.freeze_wsi = freeze

    continuity.install_controller = install_controller
    _INSTALLED = True
