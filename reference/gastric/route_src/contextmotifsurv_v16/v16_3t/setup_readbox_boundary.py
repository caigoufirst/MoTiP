"""Original tiling with batch=4 only at first configuration creation.
Existing configurations, including batch=1, are returned unchanged.
"""
from pathlib import Path
import json
import math
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .context import TaskContext, PatchStateOracle, digest
from .budget import NS, atomic_json, now
from .official_cupy import POLICY, upstream_binding
from .efficient_commit import POLICY as COMMIT_POLICY


def json_artifact(ctx, path, value):
    content = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                          default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n').encode()
    with ctx.budget.artifact(path, len(content) + 4096) as stream:
        stream.write(content)


def freeze_wsi(ctx, gpu_uuids):
    from ..v16_3p.cells import MODEL_HASH
    from .readbox_boundary import make_grid_tile as make_tile, require_empty_readbox_unselected, POLICY as EDGE_POLICY
    from ..v16_3p.runtime_identity import require_runtime
    from .replay import gpu_snapshot, BAD_GPU
    import openslide
    out = ctx.manifest_dir
    result = ctx.result_dir
    cfg_path = out / 'inference_config.json'
    previous = json.loads(cfg_path.read_text()) if cfg_path.exists() else None
    if not 1 <= len(gpu_uuids) <= 4 or len(set(gpu_uuids)) != len(gpu_uuids) or BAD_GPU in gpu_uuids:
        raise ValueError('invalid per-WSI GPU allocation')
    manifests = ctx.data_root / 'manifests' / NS
    frozen_path = manifests / 'frozen_inputs.json'
    registration = json.loads((manifests / 'registration.json').read_text())
    if digest(frozen_path) != registration['frozen_inputs_sha256']:
        raise ValueError('global input binding changed')
    row = next(r for r in json.loads(frozen_path.read_text())['tasks'] if r['wsi_id'] == ctx.wsi_id)
    for binding in row['input_files'].values():
        if digest(binding['path']) != binding['sha256']:
            raise ValueError('frozen input changed: ' + binding['path'])
    packed = Path(row['packed_D_path'])
    stat = packed.stat()
    if (stat.st_size, stat.st_mtime_ns) != (row['packed_D_size_bytes'], row['packed_D_mtime_ns']):
        raise ValueError('PackedD stat changed')
    if row['packed_D_registered_sha256'] and digest(packed) != row['packed_D_registered_sha256']:
        raise ValueError('PackedD digest mismatch before processing')
    wsi = Path(row['wsi_path'])
    stat = wsi.stat()
    if (stat.st_size, stat.st_mtime_ns) != (row['wsi_size_bytes'], row['wsi_mtime_ns']):
        raise ValueError('frozen WSI changed')
    runtime_id = require_runtime()
    if previous is not None:
        if (previous['wsi_id'] != ctx.wsi_id or previous['patient_id'] != ctx.patient_id
                or previous['tiles_sha256'] != digest(out / 'tiles.parquet')
                or previous['header_sha256'] != digest(out / 'wsi_header.json')
                or previous['frozen_inputs_sha256'] != digest(frozen_path)):
            raise ValueError('completed tiling/config/input binding corrupted')
        if runtime_id != previous['runtime_id']:
            raise ValueError('runtime changed since per-WSI freeze')
        return previous
    for gpu in gpu_uuids:
        receipts = list((ctx.results_dir / 'replay/TCGA-BR-7703-01Z-00-DX1' / gpu).glob('attempt_*/receipt.json'))
        passed = [json.loads(p.read_text()) for p in receipts]
        if not any(r.get('passed') and r.get('runtime_id') == runtime_id and
                   sorted(r.get('required_ordinals', [])) == [0, 1, 214, 429, 644, 859, 1074] for r in passed):
            raise ValueError('GPU/runtime lacks full BR replay: ' + gpu)
    snapshots = [gpu_snapshot(gpu) for gpu in gpu_uuids]
    with openslide.OpenSlide(str(wsi)) as slide:
        width, height = slide.dimensions
        mx = float(slide.properties[openslide.PROPERTY_NAME_MPP_X])
        my = float(slide.properties[openslide.PROPERTY_NAME_MPP_Y])
        expected = json.loads(Path(row['input_files']['acquisition_summary']['path']).read_text())['header']
        if list(slide.dimensions) != expected['dimensions_level0'] or mx != expected['mpp_x'] or my != expected['mpp_y']:
            raise ValueError('WSI header differs from frozen optical acquisition')
        header = {'path': str(wsi), 'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                  'dimensions_level0': [width, height], 'mpp_x': mx, 'mpp_y': my,
                  'native20x': row['native20x'], 'properties': dict(slide.properties),
                  'level_dimensions': slide.level_dimensions, 'level_downsamples': slide.level_downsamples,
                  'upsampling_is_not_native40x': bool(row['native20x'])}
    oracle = PatchStateOracle(ctx)
    ox, oy = map(int, oracle.origin_px)
    grid = []
    for rr in range(math.ceil(math.ceil(height * my / .25) / 960)):
        for cc in range(math.ceil(math.ceil(width * mx / .25) / 960)):
            tile = make_tile(rr, cc, width, height, mx, my)
            x0 = max(0, math.floor(tile['actual_x0_um'] * 2) - ox)
            x1 = min(oracle.shape[1], math.ceil(tile['actual_x1_um'] * 2) - ox)
            y0 = max(0, math.floor(tile['actual_y0_um'] * 2) - oy)
            y1 = min(oracle.shape[0], math.ceil(tile['actual_y1_um'] * 2) - oy)
            count = 0
            if x1 > x0 and y1 > y0:
                block = np.unpackbits(oracle.packed[y0:y1, x0 // 8:(x1 + 7) // 8], axis=1, bitorder='little')
                count = int(block[:, x0 % 8:x0 % 8 + x1 - x0].sum())
            require_empty_readbox_unselected(tile, count)
            tile['actual_intersection_D_pixels'] = count
            tile['selected'] = bool(count)
            grid.append(tile)
    all_tiles = pd.DataFrame(grid)
    selected = all_tiles[all_tiles.selected].copy().reset_index(drop=True)
    selected['tile_ordinal'] = np.arange(len(selected), dtype=np.int64)
    selected['gpu_slot'] = selected.tile_ordinal % len(gpu_uuids)
    if len(selected) == 0:
        raise ValueError('positive D baseline has no selected tile')
    for name, frame in [('tile_grid_all.parquet', all_tiles), ('tiles.parquet', selected)]:
        table = pa.Table.from_pandas(frame, preserve_index=False)
        with ctx.budget.artifact(out / name, table.nbytes * 3 + 8_000_000) as stream:
            pq.write_table(table, stream, compression='zstd')
    json_artifact(ctx, out / 'wsi_header.json', header)
    source_runtime = ctx.source_root / 'manifests/v16_3p_br_uncolored_opportunity_v1/runtime.json'
    if not source_runtime.exists():
        source_runtime = ctx.source_root / 'manifests/v16_3p_br_uncolored_opportunity_v1/runtime_identity.json'
    json_artifact(ctx, out / 'runtime.json', {'runtime_id': runtime_id, 'inherited_S_runtime': True,
        'original_runtime_manifest': str(source_runtime), 'source_python_launcher': str(ctx.source_root / 'scripts/run_python_v16_3p.sh')})
    cfg = {'schema': 'v16_3t_inference_config.1', 'UTC': now(), 'wsi_id': ctx.wsi_id,
           'patient_id': ctx.patient_id, 'development_order': ctx.task['development_order'],
           'GPU_UUIDs': gpu_uuids, 'batch': 4, 'runtime_id': runtime_id,
           'execution_policy': POLICY, 'official_cupy': upstream_binding(),
           'commit_policy': COMMIT_POLICY,
           'commit_authorization': 'user_remove_immediate_readback_and_amortize_commit_20260919',
           'postprocessor_authorization': 'user_explicit_official_high_throughput_20260919',
           'old_CPU_postprocessor_bitwise_equivalence_claimed': False,
           'batch_grouping_policy': 'four_consecutive_tiles_in_original_GPU_slot_repeat_last_to_four_v1',
           'batch_authorization': 'user_explicit_batch4_20260919',
           'batch1_numerical_equivalence_claimed': False,
           'batch4_compute_sha256': digest(Path(__file__).with_name('batch4_compute.py')),
           'tiles_sha256': digest(out / 'tiles.parquet'), 'header_sha256': digest(out / 'wsi_header.json'),
           'frozen_inputs_sha256': digest(frozen_path), 'checkpoint_sha256': MODEL_HASH,
           'source_revision': '463c5c44bfdebfbe3943597eaa84daf3f5e26a5f',
           'tile_count': len(selected), 'first_positive_D_tile_id': selected.iloc[0].tile_id,
           'first_positive_D_tile_ordinal': 0, 'first_tile_replay_required': True,
           'GPU_snapshot_before_freeze': snapshots, 'allow_resident_Xorg': True,
           'bad_GPU_excluded': BAD_GPU, 'batch_mapping': 'tile_ordinal modulo GPU count; frozen before inference',
           'target_mpp': .25, 'tile_size': 1024, 'overlap': 64, 'stride': 960,
           'normalization': [.5, .5, .5], 'resize': 'PIL BILINEAR full integer tile readbox then white padding',
           'token_roi': 'saved original token_grid_bbox; torch mean(dim=(1,2)).float()',
           'raw_token_retention': 'replay_source_digest_bounded_witnesses',
           'T_inference_implementation_sha256': digest(Path(__file__).with_name('inference.py'))}
    cfg['empty_edge_grid_policy'] = EDGE_POLICY
    cfg['audit_only_empty_edge_tiles'] = int(((all_tiles.actual_read_width == 0) | (all_tiles.actual_read_height == 0)).sum())
    json_artifact(ctx, cfg_path, cfg)
    checkpoint = json.loads((out / 'checkpoint.json').read_text())
    checkpoint.update(status='tiling_frozen', tiling='complete', tile_count=len(selected),
                      inference_config_sha256=digest(cfg_path), UTC=now())
    json_artifact(ctx, out / 'checkpoint.json', checkpoint)
    return cfg
