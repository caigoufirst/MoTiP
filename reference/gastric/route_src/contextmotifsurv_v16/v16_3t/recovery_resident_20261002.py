"""Restore the existing GPU resident controller for isolated batch4 reruns.

The original recovery adapter and scientific receipts remain byte-identical.
Use the existing resident worker, continuous ownership protocol, and external
boundary bridge. No busy GPU workload is used while the CPU stages run.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

from . import recovery_batch4_20261002 as base

BASE_SHA = '1c16119a45f0bfdbd26e7224d848408552fb57f76c23f29f7daee65f4f5b9c27'
_INSTALLED = False
_CONTROLLER_INSTALLED = False
_BASE_PROCESS = base.process


def bindings():
    names = ('recovery_resident_20261002.py', 'recovery_batch4_20261002.py',
             'controller_resident.py', 'gpu_residency.py', 'gpu_continuity.py',
             'gpu_boundary_bridge.py', 'gpu_transition_bridge.py')
    return {str(Path(__file__).with_name(name)): base.sha(Path(__file__).with_name(name)) for name in names}


def install(expected):
    global _INSTALLED
    if bindings() != expected or base.sha(base.__file__) != BASE_SHA:
        raise ValueError('GPU residency restoration source binding changed')
    if _INSTALLED:
        return
    base.install(BASE_SHA)
    from . import gpu_continuity
    gpu_continuity.install()
    from ..v16_3p.runtime import PYTHON
    original_popen = subprocess.Popen
    prefix = ("from contextmotifsurv_v16.v16_3t.recovery_resident_20261002 import install as _install_residency\n"
              f"_install_residency({expected!r})\n")
    class ResidentRecoveryPopen(original_popen):
        def __init__(self, args, *a, **kw):
            selected = args == ['python'] and kw.get('executable') == str(PYTHON)
            if selected and kw.get('stdin') != subprocess.PIPE:
                raise ValueError('resident child requires its bound stdin program')
            super().__init__(args, *a, **kw)
            if selected:
                try:
                    self.stdin.write(prefix if kw.get('text') else prefix.encode())
                    self.stdin.flush()
                except BaseException:
                    self.terminate(); self.wait(timeout=10)
                    raise
    subprocess.Popen = ResidentRecoveryPopen
    _INSTALLED = True


def resident_detect(ctx, slot):
    """Call the exact unchanged detector; acknowledge CUDA before its first forward."""
    from ..v16_3p.cells import SOURCE
    from . import gpu_continuity
    sys.path.insert(0, str(SOURCE))
    from cellvit.models.cell_segmentation.cellvit_sam import CellViTSAM
    original_to = CellViTSAM.to
    owned_to = CellViTSAM.__dict__.get('to')
    acknowledged = False
    def to(model, *args, **kwargs):
        nonlocal acknowledged
        result = original_to(model, *args, **kwargs)
        if not acknowledged and next(model.parameters()).is_cuda:
            gpu_continuity.gpu_snapshot(os.environ['CUDA_VISIBLE_DEVICES'], require_idle=False)
            acknowledged = True
        return result
    CellViTSAM.to = to
    try:
        base.detect(ctx, slot)
    finally:
        if owned_to is None:
            del CellViTSAM.to
        else:
            CellViTSAM.to = owned_to
    if not acknowledged:
        raise ValueError('completed detector never acknowledged a real CUDA model')
    row = base.read(ctx.manifest_dir / ('rerun_slot' + str(slot) + '.json'))
    if row['status'] != 'complete' or row['completed'] + row['resumed'] != row['total']:
        raise ValueError('resident admission requires all frozen slot tiles committed')
    return dict(status='complete', cleanup_errors=[], runner_sha256=BASE_SHA,
                tiles_completed_this_attempt=row['completed'], tiles_resumed=row['resumed'])


def _fixture_detect(ctx, slot):
    """Small CUDA allocation for resource-protocol testing; no WSI pixels/model."""
    import torch
    from . import gpu_continuity
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    x = torch.empty(64 << 20, dtype=torch.uint8, device='cuda')
    torch.cuda.synchronize()
    gpu_continuity.gpu_snapshot(os.environ['CUDA_VISIBLE_DEVICES'], require_idle=False)
    del x
    return dict(status='complete', cleanup_errors=[], runner_sha256='resource_fixture_only',
                tiles_completed_this_attempt=0, tiles_resumed=0)


def install_controller():
    global _CONTROLLER_INSTALLED
    if _CONTROLLER_INSTALLED:
        return
    from . import controller as old, controller_resident as controller
    from . import gpu_continuity, gpu_boundary_bridge, setup_efficient, setup_readbox_boundary
    # Existing wrapper calls setup_efficient at the admission boundary. Keep
    # the already adopted zero-support readbox handling and batch4 configuration.
    setup_efficient.freeze_wsi = setup_readbox_boundary.freeze_wsi
    gpu_boundary_bridge.install(gpu_boundary_bridge.source_sha256())
    gpu_continuity.install_controller()
    controller.WorkerFailure = old.WorkerFailure
    old.finish_workers = controller.finish_workers
    def detection_entry(ctx):
        controller.guard_inference_workers(ctx, 4)
        return 'recovery_resident_20261002', 'resident_detect', 4
    controller.detection_worker_entry = detection_entry
    def run_cpu(ctx, stage):
        if controller.GPU_RESIDENTS is not None:
            controller.GPU_RESIDENTS.check()
        if stage == 'atlas' and not (ctx.result_dir / 'cell_features/token1280_bounded_fp16_v1/complete.json').exists():
            run_cpu(ctx, 'features')
        program = ('from contextmotifsurv_v16.v16_3t.recovery_batch4_20261002 import RecoveryContext,cpu_stage\n'
                   f'cpu_stage(RecoveryContext.from_wsi({ctx.wsi_id!r}),{stage!r})\n')
        return controller.finish_workers(ctx, [controller.launch(ctx, stage, program, 5)])
    controller.run_cpu = run_cpu
    original_cleanup = controller.clean_verified_token_scratch
    def cleanup(ctx):
        if not (ctx.result_dir / 'cell_features/token1280_bounded_fp16_v1/complete.json').exists():
            run_cpu(ctx, 'features')
        return original_cleanup(ctx)
    controller.clean_verified_token_scratch = cleanup
    base.process = process
    _CONTROLLER_INSTALLED = True


def completed_record(ctx):
    return dict(wsi_id=ctx.wsi_id, batch=4, status='complete', result_dir=str(ctx.result_dir),
        complete_sha256=base.sha(ctx.result_dir / 'complete.json'),
        feature_complete_sha256=base.sha(ctx.result_dir / 'cell_features/token1280_bounded_fp16_v1/complete.json'),
        delivery_sha256=base.sha(ctx.result_dir / 'verification/delivery_complete.json'))


def process(ctx, redetect=True):
    from . import controller_resident as controller
    from .lifecycle import checkpoint, validate_completion, validate_cleanup
    if not redetect:
        return _BASE_PROCESS(ctx, redetect=False)
    path = ctx.manifest_dir / 'checkpoint.json'
    if not path.exists():
        base.write(path, dict(wsi_id=ctx.wsi_id, patient_id=ctx.patient_id,
            development_order=int(ctx.task['development_order']), status='registered', formal_Q=None))
    if base.read(path).get('batch4_recovery') == 'fully_verified':
        validate_completion(ctx, verify_fragments=True)
        validate_cleanup(ctx)
        return completed_record(ctx)
    base.write(ctx.manifest_dir / 'gpu_residency_restoration.json', dict(UTC=base.now(),
        policy='reuse_existing_GPU_residency_and_external_boundary_bridge', sources=bindings(),
        detector_source_sha256=BASE_SHA, original_raw_binding_unchanged=True,
        continuous_GPU_ownership_restored_from_this_attempt=True,
        prior_GPU_release_gaps_preserved_as_history=True))
    controller.process_wsi(ctx)
    validate_completion(ctx, verify_fragments=True)
    validate_cleanup(ctx)
    archive = base.read(ctx.result_dir / 'cell_features/token1280_bounded_fp16_v1/complete.json')
    if archive.get('passed') is not True or archive.get('dimensions') != 1280:
        raise ValueError('full independently verified feature archive required')
    checkpoint(ctx, status='complete', formal_Q='measured', batch4_recovery='fully_verified')
    return completed_record(ctx)


def close(success=False):
    from . import controller_resident as controller, gpu_continuity
    try:
        if controller.GPU_RESIDENTS is not None:
            controller.GPU_RESIDENTS.close(abort=not success)
            controller.GPU_RESIDENTS = None
    finally:
        if gpu_continuity._PARKED is not None:
            gpu_continuity._PARKED.close(abort=not success)
            gpu_continuity._PARKED = None
        os.environ.pop(gpu_continuity.ENV, None)
