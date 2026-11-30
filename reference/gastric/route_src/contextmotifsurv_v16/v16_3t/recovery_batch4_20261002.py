"""Isolated batch=4 reruns authorized 2026-10-02; original outputs stay read-only.

The frozen numerical functions are reused. This adapter changes output routing,
bounded disk accounting and orchestration only. Every owned stdin child binds
this source before loading a task. Scientific failures are never successes.
"""
from contextlib import contextmanager
from pathlib import Path
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import uuid

ROUTE = Path('/data/yixuandai/project/routes/contextmotifsurv_v1_6')
ORIGINAL = Path('/data01/yixuandai/project/routes/contextmotifsurv_v1_6')
WORK = Path('/data/yixuandai/contextmotifsurv_v16_3t_recovery_20261002')
ROOT = WORK / 'uniform_batch4'
NS = 'v16_3t_development_cell_graphs_2tb_v1'
GPUS = ['GPU-d238aaab-92aa-eb26-0087-5d3c9df1f5a1',
        'GPU-a16d770d-d592-376a-4049-4a9ff40750e9',
        'GPU-10b9c9f9-3b7b-e9a7-7c2f-d5dccab682f1',
        'GPU-b36e1e80-a05e-2063-0658-7b84a35ba2f2']
FLOOR = 50_000_000_000
_INSTALLED = False
_LIMITS = None


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path = Path(path)
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError('write outside isolated rerun root: ' + str(path))
    from .budget import atomic_json
    atomic_json(path, value)


class RecoveryBudget:
    """No project quota. Actual free space, finite reservations, 50 GB margin."""
    def __init__(self, data_root=ROOT, source_root=ROUTE):
        self.data_root, self.source_root = Path(data_root).resolve(), Path(source_root).resolve()
        if self.data_root != ROOT or self.source_root != ROUTE:
            raise ValueError('unexpected recovery budget root')
        self.scratch_root = ROOT / 'scratch' / NS
        self.directory = ROOT / 'accounting'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.directory / 'reservations.json'

    @contextmanager
    def locked(self):
        with (self.directory / 'writer.lock').open('a') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def _read(self):
        return read(self.ledger_path) if self.ledger_path.exists() else {'reservations': {}}

    def resolve_path(self, path, category='permanent'):
        path = Path(path)
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError('recovery cannot write original/external paths: ' + str(path))
        for p in (path, *path.parents):
            if p == ROOT:
                break
            if p.is_symlink():
                raise ValueError('symlink in recovery output')
        return path.resolve()

    def root_for(self, path):
        self.resolve_path(path)
        return ROOT

    def acquire(self, label, maximum_bytes, category='permanent'):
        import psutil
        from .budget import StorageBudgetBlock
        if category not in ('permanent', 'scratch') or int(maximum_bytes) <= 0:
            raise ValueError('invalid finite reservation')
        if str(label).startswith('/'):
            self.resolve_path(label, category)
        with self.locked():
            ledger = self._read()
            required = int(maximum_bytes) + 65536
            pending = sum(r['maximum_bytes'] for r in ledger['reservations'].values())
            if shutil.disk_usage(ROOT).free - pending - required < FLOOR:
                raise StorageBudgetBlock('actual recovery disk below 50GB margin')
            key = uuid.uuid4().hex
            ledger['reservations'][key] = dict(label=str(label), maximum_bytes=required,
                category=category, pid=os.getpid(), process_create_time=psutil.Process().create_time(),
                filesystem_device=ROOT.stat().st_dev, UTC=now())
            write(self.ledger_path, ledger)
            return key

    def release(self, key, status='complete'):
        with self.locked():
            ledger = self._read()
            row = ledger['reservations'].pop(key)
            write(self.directory / 'released' / (key + '.json'), dict(reservation=row, status=status, UTC=now()))
            write(self.ledger_path, ledger)

    @contextmanager
    def reserve(self, label, maximum_bytes, category='permanent'):
        key = self.acquire(label, maximum_bytes, category)
        try:
            yield key
        except BaseException:
            self.release(key, 'failed_retained')
            raise
        else:
            self.release(key)

    @contextmanager
    def artifact(self, path, maximum_bytes, category='permanent'):
        from .budget import BoundedFile
        path = self.resolve_path(path, category)
        if path.is_relative_to(self.scratch_root) != (category == 'scratch'):
            raise ValueError('artifact category/path mismatch')
        with self.reserve(str(path), maximum_bytes, category):
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
            if temp.exists():
                raise ValueError('incomplete writer evidence retained: ' + str(temp))
            with BoundedFile(temp, maximum_bytes) as stream:
                yield stream
                stream.flush()
                os.fsync(stream.fileno())
            temp.replace(path)

    def rename(self, source, target):
        source, target = self.resolve_path(source), self.resolve_path(target)
        if target.exists():
            raise ValueError('archive destination already exists')
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)

    def snapshot(self):
        from .disk_available_budget import POLICY
        with self.locked():
            ledger = self._read()
            ledger['usage'] = {'measurement': POLICY, 'project_quota_enforced': False,
                'filesystem_available_by_device': {str(ROOT.stat().st_dev): {
                    'available_bytes': shutil.disk_usage(ROOT).free}}}
            return ledger


from .context import TaskContext as FrozenContext


class RecoveryContext(FrozenContext):
    def __post_init__(self):
        from .context import DICTIONARY, ASSIGNMENT
        if (Path(self.data_root).resolve() != ROOT or Path(self.source_root).resolve() != ROUTE
                or self.task['kind'] != 'baseline' or self.task['dictionary_id'] != DICTIONARY
                or self.task['assignment_contract_id'] != ASSIGNMENT):
            raise ValueError('expected isolated frozen development baseline')
        object.__setattr__(self, 'data_root', ROOT)
        object.__setattr__(self, 'source_root', ROUTE)

    @classmethod
    def from_wsi(cls, wsi_id, data_root=None, source_root=ROUTE):
        return super().from_wsi(wsi_id, data_root or ROOT, source_root)

    @property
    def budget(self):
        return RecoveryBudget()


def install(expected):
    global _INSTALLED, _LIMITS
    if sha(__file__) != expected:
        raise ValueError('recovery adapter changed while its job was active')
    if _INSTALLED:
        return
    from .execution_policy import apply_memory_policy
    apply_memory_policy()
    original_affinity = os.sched_setaffinity
    def affinity(pid, cpus):
        original_affinity(pid, cpus)
        if pid in (0, os.getpid()):
            for thread in Path('/proc/self/task').iterdir():
                try:
                    original_affinity(int(thread.name), cpus)
                except ProcessLookupError:
                    pass
    os.sched_setaffinity = affinity
    affinity(0, os.sched_getaffinity(0))
    from . import context, storage_context
    context.TaskContext = storage_context.TaskContext = RecoveryContext
    def recovery_storage_binding(ctx):
        if not isinstance(ctx, RecoveryContext) or ctx.data_root != ROOT:
            raise ValueError('unexpected storage context')
        return dict(policy='isolated_actual_capacity_with_50GB_margin', root=str(ROOT),
                    wsi_id=ctx.wsi_id, recovery_adapter_sha256=expected)
    storage_context.storage_binding = recovery_storage_binding
    from . import graph_parallel, instances_parallel
    from .disk_capacity import capacity
    for module, name in ((graph_parallel, 'compute_edge_shard'), (instances_parallel, 'compute_instance_shard')):
        original = getattr(module, name)
        def finite_writes(*args, _original=original, **kwargs):
            kwargs['use_batch'] = False
            return _original(*args, **kwargs)
        setattr(module, name, finite_writes)
    instances_parallel._capacity = capacity
    from . import pipeline
    original_graph = pipeline.graph
    def bound_graph(ctx, ids, points, oracle, dedup_receipt, *args, **kwargs):
        repair = ctx.result_dir / 'topology_repair.json'
        if repair.exists():
            dedup_receipt = {**dedup_receipt, 'binding': {**dedup_receipt['binding'],
                'subsequent_exact_topology_repair_sha256': sha(repair)}}
        return original_graph(ctx, ids, points, oracle, dedup_receipt, *args, **kwargs)
    pipeline.graph = bound_graph
    from ..v16_3p.runtime import PYTHON, configure
    _LIMITS = configure()
    original_popen = subprocess.Popen
    prefix = ("import sys\nsys.path.insert(0,'src')\n"
              "from contextmotifsurv_v16.v16_3t.recovery_batch4_20261002 import install as _recovery_install\n"
              f"_recovery_install({expected!r})\n")
    class RecoveryPopen(original_popen):
        def __init__(self, args, *a, **kw):
            selected = args == ['python'] and kw.get('executable') == str(PYTHON)
            if selected and kw.get('stdin') != subprocess.PIPE:
                raise ValueError('owned recovery Python must use its bound stdin program')
            super().__init__(args, *a, **kw)
            if selected:
                try:
                    self.stdin.write(prefix if kw.get('text') else prefix.encode())
                    self.stdin.flush()
                except BaseException:
                    self.terminate(); self.wait(timeout=10)
                    raise
    subprocess.Popen = RecoveryPopen
    os.environ['V16_3T_DATA_ROOT'] = str(ROOT)
    _INSTALLED = True


def copy_bound(source, target):
    source, target = Path(source), Path(target)
    expected = sha(source)
    if target.exists():
        if sha(target) != expected:
            raise ValueError('copied frozen input changed: ' + str(target))
    else:
        category = 'scratch' if target.is_relative_to(ROOT / 'scratch') else 'permanent'
        with RecoveryBudget().artifact(target, source.stat().st_size + 65536, category) as out, source.open('rb') as inp:
            shutil.copyfileobj(inp, out, 8 << 20)
        if sha(target) != expected:
            raise ValueError('copy checksum mismatch')
    return {'source': str(source), 'copy': str(target), 'sha256': expected}


def initialize(plan):
    manifests = ROOT / 'manifests' / NS
    copy_bound(ORIGINAL / 'manifests' / NS / 'frozen_inputs.json', manifests / 'frozen_inputs.json')
    frozen_sha = sha(manifests / 'frozen_inputs.json')
    record = dict(schema='v16_3t_isolated_uniform_batch4.1', frozen_inputs_sha256=frozen_sha,
        scope=plan.get('full_rerun_scope', plan['batch1_requires_full_batch4_rerun']), batch=4,
        authorization='2026-10-02 user: 将batch1改成batch4配置重跑，使所有WSI配置统一',
        original_results_read_only=True, original_batch1_equivalence_claimed=False,
        pipeline_source_binding=sha(__file__), first_tile_actual_batch4_replay_required=True)
    path = manifests / 'registration.json'
    if path.exists() and read(path) != record:
        raise ValueError('rerun registration changed')
    if not path.exists():
        write(path, record)
    replay_source = ORIGINAL / 'results' / NS / 'replay' / 'TCGA-BR-7703-01Z-00-DX1'
    copied = []
    for gpu in GPUS:
        candidates = sorted((replay_source / gpu).glob('attempt_*/receipt.json'))
        valid = [p for p in candidates if read(p).get('passed')]
        if not valid:
            raise ValueError('missing original full replay GPU proof: ' + gpu)
        p = valid[-1]
        copied.append(copy_bound(p, ROOT / 'results' / NS / 'replay' / replay_source.name / gpu / p.parent.name / p.name))
    write(manifests / 'inherited_gpu_replay_provenance.json', dict(copied=copied,
        scope='original GPU/runtime calibration, not a new run; each WSI also requires a new batch4 first-tile replay'))


def detect(ctx, slot):
    """Same batch4 forward, official CuPy class and independent raw verifier."""
    import gc
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import cv2
    import openslide
    import cupy as cp
    from . import inference as science
    from .batch4_compute import cohorts, padded_rgbs, replay_first
    from .throughput_compute import forward_rgb_batch, extract_assets_bulk
    from .official_cupy import create_postprocessor, upstream_binding
    from .inference_parallel_batch4 import scientific_binding
    from .context import PatchStateOracle
    from .verification import IndependentPatchD, verify_detection_tile
    from .replay import gpu_snapshot
    from ..v16_3p.runtime_identity import require_runtime
    from ..v16_3p.cells import SOURCE, CHECKPOINT, MODEL_HASH
    from .runtime import Monitor
    torch.set_num_threads(1); torch.set_num_interop_threads(1); cv2.setNumThreads(1)
    cfg = read(ctx.manifest_dir / 'inference_config.json')
    gpu = cfg['GPU_UUIDs'][slot]
    if cfg['batch'] != 4 or gpu != os.environ.get('CUDA_VISIBLE_DEVICES') or gpu != GPUS[slot]:
        raise ValueError('frozen four-slot batch4 required')
    runtime = require_runtime()
    if runtime != cfg['runtime_id'] or upstream_binding() != cfg['official_cupy']:
        raise ValueError('frozen runtime or official postprocessor changed')
    if sha(CHECKPOINT) != MODEL_HASH or sha(ctx.manifest_dir / 'tiles.parquet') != cfg['tiles_sha256']:
        raise ValueError('checkpoint or tile grid changed')
    binding = scientific_binding(ctx, cfg, gpu, runtime)
    binding['recovery_adapter_sha256'] = sha(__file__)
    tiles = [t for t in pq.read_table(ctx.manifest_dir / 'tiles.parquet').to_pylist() if t['gpu_slot'] == slot]
    header = read(ctx.manifest_dir / 'wsi_header.json')
    stat = Path(header['path']).stat()
    if (stat.st_size, stat.st_mtime_ns) != (header['size_bytes'], header['mtime_ns']):
        raise ValueError('frozen WSI changed')
    with (ROUTE.parents[1] / 'resource_reservations' / (gpu + '.lock')).open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight = gpu_snapshot(gpu)
        with Monitor(ctx, 'rerun_detection/' + ctx.wsi_id + '/slot' + str(slot)):
            sys.path.insert(0, str(SOURCE))
            from cellvit.models.cell_segmentation.cellvit_sam import CellViTSAM
            checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
            c = checkpoint['config']
            assert c['transformations.normalize.mean'] == c['transformations.normalize.std'] == [.5, .5, .5]
            model = CellViTSAM(model_path=None, num_nuclei_classes=int(c['data.num_nuclei_classes']),
                num_tissue_classes=int(c['data.num_tissue_classes']), vit_structure=c['model.backbone'])
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            assert model.patch_size == 16
            model.eval().to('cuda')
            del checkpoint
            gc.collect()
            post = create_postprocessor()
            oracle, independent = PatchStateOracle(ctx), IndependentPatchD(ctx.task)
            completed = resumed = 0
            with openslide.OpenSlide(header['path']) as slide:
                for group in cohorts(tiles):
                    pending = []
                    for tile in group:
                        if science.resume_tile(ctx, tile, binding) is not None:
                            resumed += 1
                        else:
                            pending.append(tile)
                    if not pending:
                        continue
                    if int(group[0]['tile_ordinal']) != 0:
                        gate = ctx.result_dir / 'first_tile_replay.json'
                        deadline = time.monotonic() + 900
                        while not gate.exists():
                            if time.monotonic() > deadline:
                                raise RuntimeError('first batch4 replay gate unavailable')
                            time.sleep(1)
                        first = read(gate)
                        assert first['passed'] and first['binding']['config_sha256'] == binding['config_sha256']
                    rgbs = [science.reconstruct_rgb(slide, t) for t in group]
                    predictions = forward_rgb_batch(model, padded_rgbs(rgbs))
                    host = {name: torch.cat([p[name] for p in predictions[:len(group)]]).detach().cpu().numpy()
                            for name in ('nuclei_binary_map', 'nuclei_type_map', 'hv_map')}
                    instance, cells = post.post_process_batch(host)
                    cp.cuda.get_current_stream().synchronize()
                    for i, tile in enumerate(group):
                        if tile not in pending:
                            continue
                        rows, arrays = extract_assets_bulk(ctx, oracle, tile, rgbs[i], predictions[i], instance[i:i+1], cells[i], 16)
                        table = science.raw_table(rows)
                        verified = verify_detection_tile(ctx, tile, table.to_pandas(), arrays, independent)
                        assert verified['passed']
                        replay = replay_first(ctx, slide, model, group, dict(tile=tile, table=table, arrays=arrays), gpu, runtime) if tile['tile_ordinal'] == 0 else None
                        science.save_tile(ctx, tile, table, arrays, binding, verified, replay)
                        completed += 1
                        del table, arrays, rows, replay
                    write(ctx.manifest_dir / ('rerun_slot' + str(slot) + '.json'), dict(UTC=now(), slot=slot,
                        status='running', completed=completed, resumed=resumed, total=len(tiles), last_ordinal=group[-1]['tile_ordinal'],
                        binding=binding, preflight_GPU=preflight))
                    del predictions, host, instance, cells, rgbs
            stat = Path(header['path']).stat()
            assert (stat.st_size, stat.st_mtime_ns) == (header['size_bytes'], header['mtime_ns'])
            write(ctx.manifest_dir / ('rerun_slot' + str(slot) + '.json'), dict(UTC=now(), slot=slot,
                status='complete', completed=completed, resumed=resumed, total=len(tiles), binding=binding))


def cpu_stage(ctx, stage):
    from .runtime import execute
    from .setup import json_artifact
    def run():
        if stage == 'pipeline':
            from .pipeline import run_compact_graph_pipeline
            return run_compact_graph_pipeline(ctx, parallel_cpu=True)
        if stage == 'verify':
            from .verification_parallel import verify_wsi
            return verify_wsi(ctx, lambda name, value: json_artifact(ctx, ctx.result_dir / 'verification' / (name + '.json'), value))
        if stage == 'features':
            from .token_archive import retain, binding_for
            from .token_archive_verify import verify
            value = retain(ctx)
            check = verify(ctx, ctx.result_dir / 'cell_features/token1280_bounded_fp16_v1', binding_for(ctx))
            if not check['passed']:
                raise ValueError('independent full feature archive verification failed')
            return value
        if stage == 'atlas':
            from .atlas_parallel import render_atlas
            return render_atlas(ctx)
        if stage == 'verify_delivery':
            from .verify_delivery import verify_wsi_delivery
            return verify_wsi_delivery(ctx)
        raise ValueError(stage)
    return execute(ctx, stage, run)


def process(ctx, redetect=True):
    from .setup_readbox_boundary import freeze_wsi
    from .setup import json_artifact
    from .verification import verify_tile_coverage
    from .controller import launch, finish_workers
    from .lifecycle import checkpoint, publish_wsi, require_delivery, validate_completion, validate_cleanup
    from .lifecycle import clean_verified_token_scratch, clean_verified_graph_scratch
    manifest = ctx.manifest_dir / 'checkpoint.json'
    if not manifest.exists():
        write(manifest, dict(wsi_id=ctx.wsi_id, patient_id=ctx.patient_id,
            development_order=int(ctx.task['development_order']), status='registered', formal_Q=None))
    if not (ctx.result_dir / 'complete.json').exists():
        cfg = freeze_wsi(ctx, GPUS)
        assert cfg['batch'] == 4
        coverage = verify_tile_coverage(ctx)
        assert coverage['passed']
        json_artifact(ctx, ctx.result_dir / 'verification/coverage.json', coverage)
        if redetect:
            checkpoint(ctx, status='detection_running', detection='running', formal_Q=None)
            jobs = []
            try:
                for slot, gpu in enumerate(GPUS):
                    code = ('from contextmotifsurv_v16.v16_3t.recovery_batch4_20261002 import RecoveryContext,detect\n'
                            f'detect(RecoveryContext.from_wsi({ctx.wsi_id!r}),{slot})\n')
                    jobs.append(launch(ctx, 'rerun_gpu' + str(slot), code, slot + 1, gpu))
                finish_workers(ctx, jobs)
            finally:
                for job in jobs:
                    if job['process'].poll() is None:
                        job['process'].terminate(); job['process'].wait(timeout=30)
        elif not (ctx.result_dir / 'topology_repair.json').exists():
            raise ValueError('skipping detection requires a bound repaired existing batch4 result')
        for stage in ('pipeline', 'verify'):
            checkpoint(ctx, status=stage + '_running', detection='complete')
            code = ('from contextmotifsurv_v16.v16_3t.recovery_batch4_20261002 import RecoveryContext,cpu_stage\n'
                    f'cpu_stage(RecoveryContext.from_wsi({ctx.wsi_id!r}),{stage!r})\n')
            finish_workers(ctx, [launch(ctx, stage, code, 5)])
        publish_wsi(ctx, ctx.result_dir / 'verification/wsi_complete.json')
    for stage in ('features', 'atlas', 'verify_delivery'):
        code = ('from contextmotifsurv_v16.v16_3t.recovery_batch4_20261002 import RecoveryContext,cpu_stage\n'
                f'cpu_stage(RecoveryContext.from_wsi({ctx.wsi_id!r}),{stage!r})\n')
        finish_workers(ctx, [launch(ctx, stage, code, 5)])
    require_delivery(ctx)
    if not (ctx.manifest_dir / 'token_cleanup_receipt.json').exists():
        clean_verified_token_scratch(ctx)
    if not (ctx.manifest_dir / 'graph_cleanup_receipt.json').exists():
        clean_verified_graph_scratch(ctx)
    validate_completion(ctx, verify_fragments=True)
    validate_cleanup(ctx)
    checkpoint(ctx, status='complete', formal_Q='measured', batch4_recovery='fully_verified')
    return dict(wsi_id=ctx.wsi_id, batch=4, status='complete', result_dir=str(ctx.result_dir),
        complete_sha256=sha(ctx.result_dir / 'complete.json'),
        feature_complete_sha256=sha(ctx.result_dir / 'cell_features/token1280_bounded_fp16_v1/complete.json'),
        delivery_sha256=sha(ctx.result_dir / 'verification/delivery_complete.json'))


def original_paths(wsi):
    manifest = ORIGINAL / 'manifests' / NS / 'wsis' / wsi
    route = read(manifest / 'storage_route.json') if (manifest / 'storage_route.json').exists() else None
    result = Path(route['result_dir']) if route else ORIGINAL / 'results' / NS / 'wsis' / wsi
    return manifest, result


def copy_failed_batch4(ctx):
    """Copy exact raw/feature source bytes; record path-only receipt relocation."""
    import pyarrow.parquet as pq
    manifest, result = original_paths(ctx.wsi_id)
    cfg = read(manifest / 'inference_config.json')
    if cfg['batch'] != 4 or read(manifest / 'checkpoint.json')['status'] != 'graph_failed':
        raise ValueError('repair source must be a failed original batch4 WSI')
    done = ctx.result_dir / 'repair_input_copy.json'
    if done.exists():
        record = read(done)
        for row in record['copies']:
            if sha(row['source']) != row['sha256'] or sha(row['copy']) != row['sha256']:
                raise ValueError('repair source or copy changed')
        return record
    copies, relocated = [], []
    for name in ('inference_config.json', 'tiles.parquet', 'tile_grid_all.parquet', 'wsi_header.json', 'runtime.json'):
        if (manifest / name).exists():
            copies.append(copy_bound(manifest / name, ctx.manifest_dir / name))
    for name in ('raw', 'dedup'):
        for path in sorted((result / 'compact' / name).rglob('*')):
            if path.is_file() and not path.name.endswith('.tmp') and not path.name.endswith('.complete.json'):
                copies.append(copy_bound(path, ctx.result_dir / path.relative_to(result)))
    # Dedup complete.json is numerical provenance, without absolute token paths.
    copies.append(copy_bound(result / 'compact/dedup/complete.json', ctx.result_dir / 'compact/dedup/complete.json'))
    tiles = pq.read_table(ctx.manifest_dir / 'tiles.parquet').to_pylist()
    for tile in tiles:
        tid = tile['tile_id']
        source_receipt = result / 'compact/raw' / (tid + '.complete.json')
        receipt = read(source_receipt)
        token = Path(receipt['scratch_tokens']['path'])
        if sha(token) != receipt['scratch_tokens']['file_sha256']:
            raise ValueError('original failed token source changed')
        target = ctx.scratch_dir / 'raw_tokens' / (tid + '.npy')
        copies.append(copy_bound(token, target))
        translated = {**receipt, 'scratch_tokens': {**receipt['scratch_tokens'], 'path': str(target)}}
        new_receipt = ctx.result_dir / 'compact/raw' / source_receipt.name
        if new_receipt.exists() and read(new_receipt) != translated:
            raise ValueError('relocated raw receipt differs')
        if not new_receipt.exists():
            write(new_receipt, translated)
        relocated.append(dict(source=str(source_receipt), source_sha256=sha(source_receipt),
                              copy=str(new_receipt), copy_sha256=sha(new_receipt), changed_fields=['scratch_tokens.path']))
    gate = read(result / 'first_tile_replay.json')
    gate['tile_receipt_sha256'] = sha(ctx.result_dir / 'compact/raw' / (gate['tile_id'] + '.complete.json'))
    write(ctx.result_dir / 'first_tile_replay.json', gate)
    record = dict(UTC=now(), status='complete', wsi_id=ctx.wsi_id, original_result=str(result),
        original_config_sha256=sha(manifest / 'inference_config.json'), copies=copies,
        relocated_receipts=relocated, raw_masks_tokens_dedup_bytes_unchanged=True,
        first_replay_source=dict(path=str(result / 'first_tile_replay.json'), sha256=sha(result / 'first_tile_replay.json')),
        original_failure=read(manifest / 'failure_isolation.json'))
    write(done, record)
    return record


def flip_exact(points, tri, near, violation):
    """Exact predicate on both diagonals, preserving vertices and adjacency."""
    import numpy as np
    from .delaunay_diagnostic import exact_predicate
    from .early_delaunay_review import exact_lifted_sign
    a, b, c, d = map(int, violation['vertices'])
    r, s = map(int, violation['simplex_rows'])
    assert set(tri[r]) == {a, b, c} and set(tri[s]) == {a, b, d}
    before = exact_predicate(points, [a, b, c, d])
    independent = exact_lifted_sign(points[[a, b, c, d]])
    assert before['sign'] > 0 and before['opposite_sides'] and independent['strict_positive']
    outside = {}
    for row in (r, s):
        for k in range(3):
            edge = tuple(sorted(int(tri[row, j]) for j in range(3) if j != k))
            if edge != tuple(sorted((a, b))):
                outside[edge] = (int(near[row, k]), row)
    assert len(outside) == 4
    for row, vertices in zip((r, s), ([a, c, d], [b, d, c])):
        p = points[vertices].astype(np.longdouble)
        orientation = np.cross(p[1] - p[0], p[2] - p[0])
        assert orientation != 0
        if orientation < 0:
            vertices[1], vertices[2] = vertices[2], vertices[1]
        tri[row] = vertices
    for row, other in ((r, s), (s, r)):
        for k in range(3):
            edge = tuple(sorted(int(tri[row, j]) for j in range(3) if j != k))
            if edge == tuple(sorted((c, d))):
                near[row, k] = other
                continue
            neighbor, previous = outside[edge]
            near[row, k] = neighbor
            if neighbor >= 0:
                slots = [j for j in range(3) if tuple(sorted(int(tri[neighbor, l]) for l in range(3) if l != j)) == edge]
                assert len(slots) == 1 and near[neighbor, slots[0]] == previous
                near[neighbor, slots[0]] = row
    after = exact_predicate(points, [c, d, a, b])
    independent_after = exact_lifted_sign(points[[c, d, a, b]])
    assert after['opposite_sides'] and after['sign'] <= 0
    assert independent_after['opposite_sides'] and not independent_after['strict_positive']
    return dict(simplex_rows=[r, s], removed_candidate=sorted((a, b)), added_candidate=sorted((c, d)),
                new_triangles=tri[[r, s]].tolist(), exact_before=before,
                independent_before=independent, exact_after=after, independent_after=independent_after)


def repair_triangulation(ctx, source_graph):
    """Correct diagnosed floating-point Qhull violations in a new result only."""
    import numpy as np
    import pyarrow.parquet as pq
    from .delaunay_diagnostic import scan_shared_edges
    from ..v16_3p.verification import independent_local_delaunay
    from ..v16_3p.graph_opportunities import cocircular_diagnostics
    from .pipeline import bounded_npy
    from .compact import checked_index
    source_graph = Path(source_graph)
    dest = ctx.result_dir / 'compact/graph'
    proof = ctx.result_dir / 'topology_repair.json'
    if proof.exists():
        value = read(proof)
        for name, expected in value['repaired_arrays'].items():
            assert sha(dest / name) == expected
        return value
    raw = ctx.result_dir / 'compact/raw'
    index = pq.read_table(raw / 'tile_index.parquet').to_pylist()
    all_points = np.concatenate([pq.read_table(raw / (t['tile_id'] + '.parquet'), columns=['x_um', 'y_um']).to_pandas().to_numpy(np.float64) for t in index])
    nodes = np.load(ctx.result_dir / 'compact/dedup/node_raw_index.npy', allow_pickle=False)
    points = np.ascontiguousarray(all_points[nodes]); del all_points
    point_sha = hashlib.sha256(points.tobytes()).hexdigest()
    tri_receipt = read(source_graph / 'triangulation_complete.json')
    assert tri_receipt['binding']['points_sha256'] == point_sha
    assert tri_receipt['construction'] == 'single_whole_WSI_Delaunay'
    assert tri_receipt['global_delaunay_calls'] == 1 and tri_receipt['binding']['qhull_options'] == 'Qbb Qc Qz Q12'
    original_files = {str(source_graph / name): expected for name, expected in tri_receipt['files'].items()}
    original_files[str(source_graph / 'triangulation_complete.json')] = sha(source_graph / 'triangulation_complete.json')
    assert all(sha(p) == expected for p, expected in original_files.items())
    tri = np.load(source_graph / 'triangulation_simplices.npy').astype(np.int64)
    near = np.load(source_graph / 'triangulation_neighbors.npy').astype(np.int64)
    try:
        independent_local_delaunay(points, tri, near)
    except AssertionError as error:
        if 'empty-circle violation' not in str(error):
            raise
        original_error = repr(error)
    else:
        raise ValueError('repair requires a currently reproducible strict circle failure')
    initial_scan = scan_shared_edges(points, tri, near)
    if not initial_scan['violations']:
        raise ValueError('independent exact diagnosis did not confirm a violation')
    edits, scan = [], initial_scan
    # Diagnose again after each flip, so interacting edges cannot use stale rows.
    for _ in range(100):
        if not scan['violations']:
            break
        edits.append(flip_exact(points, tri, near, scan['violations'][0]))
        scan = scan_shared_edges(points, tri, near)
    if scan['violations']:
        raise ValueError('bounded exact repair did not converge; preserve original failure')
    verified = independent_local_delaunay(points, tri, near)
    assert verified['all_strict_local_empty_circles_pass']
    assert np.array_equal(np.unique(tri), np.arange(len(points)))
    assert point_sha == hashlib.sha256(points.tobytes()).hexdigest()
    # Any existing failed local graph is retained in an explicit evidence tree.
    retained = None
    if dest.exists():
        retained = ctx.result_dir / 'failed_topology_before_repair'
        if retained.exists():
            raise ValueError('ambiguous prior repair archive; investigate instead of overwriting')
        ctx.budget.rename(dest, retained)
    if ctx.scratch_dir.joinpath('graph/delaunay_candidates.npy').exists():
        p = ctx.scratch_dir / 'graph/delaunay_candidates.npy'
        ctx.budget.rename(p, ctx.scratch_dir / ('original_failed_delaunay_candidates.' + sha(p) + '.npy'))
    for key, array in (('simplices', tri), ('neighbors', near)):
        bounded_npy(ctx, dest / ('triangulation_' + key + '.npy'), checked_index(array))
    read_source = retained if source_graph == dest else source_graph
    for key in ('coplanar', 'omitted'):
        copy_bound(read_source / ('triangulation_' + key + '.npy'), dest / ('triangulation_' + key + '.npy'))
    candidates = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [0, 2]], tri[:, [1, 2]]]), axis=1), axis=0)
    candidate_path = ctx.scratch_dir / 'graph/delaunay_candidates.npy'
    bounded_npy(ctx, candidate_path, checked_index(candidates, count=len(points)), 'scratch')
    cocircular_rows, cocircular = cocircular_diagnostics(points, tri, near)
    write(dest / 'cocircular_diagnostics.json', dict(summary=cocircular, pairs=cocircular_rows))
    repaired_files = {name: sha(dest / name) for name in tri_receipt['files']}
    value = dict(schema='v16_3t_exact_topology_repair.1', UTC=now(), status='triangulation_verified',
        wsi_id=ctx.wsi_id, source_graph=str(source_graph), retained_local_graph=str(retained) if retained else None,
        original_failure=original_error, source_files=original_files, points_sha256=point_sha,
        node_raw_index_sha256=sha(ctx.result_dir / 'compact/dedup/node_raw_index.npy'),
        diagnosis=initial_scan, flips=edits, final_scan=scan, full_original_strict_verifier=verified,
        repaired_arrays=repaired_files, new_Delaunay_calls=0, coordinates_changed=False,
        original_production_files_changed=False, corrected_new_topology=True,
        graph_edges_instances_Q_features_require_fresh_independent_verification=True)
    write(proof, value)
    receipt = {**tri_receipt, 'UTC': now(), 'files': repaired_files,
        'candidate_path': str(candidate_path), 'candidate_sha256': sha(candidate_path),
        'candidate_count': len(candidates), 'cocircular': cocircular,
        'post_construction_exact_repair': {'path': str(proof), 'sha256': sha(proof), 'flips': len(edits),
            'construction_field_describes_original_Qhull_call': True, 'saved_topology_is_exactly_repaired': True}}
    write(dest / 'triangulation_complete.json', receipt)
    for path, expected in original_files.items():
        actual = retained / Path(path).name if retained and Path(path).parent == dest else Path(path)
        assert sha(actual) == expected
    return value
