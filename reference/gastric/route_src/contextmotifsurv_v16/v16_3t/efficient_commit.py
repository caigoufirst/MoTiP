"""Ordered four-tile commits without immediate full-file readback.

Scientific values, on-disk schemas, independent verification and resume checks
are unchanged.  File SHA256 is accumulated on the sequential write stream;
the original independent persisted-data audit still checks those hashes later.
"""
from contextlib import nullcontext
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import inference as science
from . import inference_parallel_lean as primary
from . import inference_parallel_spill_lean as spill

POLICY = 'verified_streaming_four_tile_shared_guard_v1'
MAX_COMMIT_TILES = 4


def measure(timings, label):
    return nullcontext() if timings is None else timings.measure(label)


class HashingWriter:
    """Sequential byte writer; no fileno/tofile bypass or seeking is allowed.

    The allocator retains ownership of flush/fsync/close/atomic replacement.
    Hash only bytes actually accepted by its bounded writer, including partial
    writes.  This object deliberately is not a native NumPy file object.
    """
    def __init__(self, stream):
        if stream.tell() != 0:
            raise ValueError('streaming SHA requires a new empty artifact')
        self._stream = stream
        self._sha = hashlib.sha256()
        self._position = 0

    @property
    def closed(self):
        return self._stream.closed

    def writable(self):
        return True

    def readable(self):
        return False

    def seekable(self):
        return False

    def tell(self):
        return self._position

    def flush(self):
        self._stream.flush()

    def write(self, data):
        view = memoryview(data).cast('B')
        total = len(view)
        while view:
            count = self._stream.write(view)
            if type(count) is not int or not 0 < count <= len(view):
                raise OSError('invalid or short streaming artifact write')
            self._sha.update(view[:count])
            self._position += count
            view = view[count:]
        return total

    def seek(self, *args):
        raise io.UnsupportedOperation('streaming SHA writer cannot seek')

    def fileno(self):
        raise io.UnsupportedOperation('streaming SHA forbids bypassing write')

    def hexdigest(self):
        return self._sha.hexdigest()


def route_module(ctx):
    return spill if Path(getattr(ctx, 'bulk_root', ctx.data_root)) != Path(ctx.data_root) else primary


def prepare_payload(item):
    """One compact conversion, lossless geometry check and digest computation."""
    tile, table, arrays = item['tile'], item['table'], item['arrays']
    compact = science.compact_raw_table(table, 0)
    restored = science.restore_raw_table(compact, tile).select(table.column_names)
    if not restored.equals(table):
        raise RuntimeError('compact raw serialization is not lossless')
    frame = table.to_pandas()
    return {'compact': compact, 'D_raw': int(np.sum(frame.in_D)),
        'raw_token_digest': science.canonical_token_digest(frame, arrays['tokens']),
        'tile_RGB_digest': science.numeric_digest(arrays['rgb']),
        'token_map_digest': science.numeric_digest(arrays['token_map']),
        'packed_mask_digest': science.numeric_digest(arrays['masks'])}


def verified_intent(ctx, item, payload, binding, runner_sha, verified, first_replay):
    return {'schema': primary.INTENT_SCHEMA, 'wsi_id': ctx.wsi_id, 'tile': item['tile'],
        'runner_sha256': runner_sha, 'scientific_binding': binding, 'raw_rows': len(item['table']),
        **{key: payload[key] for key in ('raw_token_digest', 'tile_RGB_digest', 'token_map_digest', 'packed_mask_digest')},
        'independent_raw_verification': verified, 'immediate_first_tile_replay': first_replay,
        'status': 'verified_before_scientific_commit', 'science_receipt_modified': False}


def write_hashed(ctx, path, maximum_bytes, callback, category='permanent'):
    with ctx.budget.artifact(path, maximum_bytes, category=category) as stream:
        writer = HashingWriter(stream)
        callback(writer)
        digest = writer.hexdigest()
        count = writer.tell()
    # Reached only after successful flush/fsync, byte-bound check and rename.
    return digest, count


def json_hashed(ctx, path, value):
    content = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                         default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n').encode()
    return write_hashed(ctx, path, len(content) + 4096, lambda stream: stream.write(content))[0]


def save_tile(ctx, item, payload, binding, independent, first_replay=None):
    tile, table, arrays = item['tile'], item['table'], item['arrays']
    tid = tile['tile_id']
    dest = ctx.result_dir / 'compact/raw' / tid
    compact = payload['compact']
    raw_sha, _ = write_hashed(ctx, dest.with_suffix('.parquet'), compact.nbytes * 3 + 8_000_000,
        lambda stream: pq.write_table(compact, stream, compression='zstd', compression_level=3))
    mask_sha, _ = write_hashed(ctx, dest.with_suffix('.masks.npy'), arrays['masks'].nbytes + 8192,
        lambda stream: np.save(stream, arrays['masks'], allow_pickle=False))
    token_path = ctx.scratch_dir / 'raw_tokens' / (tid + '.npy')
    token_sha, _ = write_hashed(ctx, token_path, arrays['tokens'].nbytes + 8192,
        lambda stream: np.save(stream, arrays['tokens'], allow_pickle=False), category='scratch')
    receipt = {'status': 'complete', 'schema': science.SCHEMA, 'UTC': science.utc(), 'binding': binding,
        'tile': tile, 'raw_rows': len(table), 'raw_start': 0, 'raw_stop': len(table),
        'index_pending_global': True, 'D_raw': payload['D_raw'],
        'files': {tid + '.parquet': raw_sha, tid + '.masks.npy': mask_sha},
        'raw_token_digest': payload['raw_token_digest'], 'qualified_token_digest': None,
        'qualified_digest_status': 'pending_global_deduplication',
        **{key: payload[key] for key in ('tile_RGB_digest', 'token_map_digest', 'packed_mask_digest')},
        'scratch_tokens': {'path': str(token_path), 'file_sha256': token_sha,
                          'retention': 'current_WSI_until_verified_representative_digest'},
        'independent_raw_verification': independent, 'immediate_first_tile_replay': first_replay,
        'high_dimensional_assets_written': 'raw_float32_tokens_current_WSI_scratch_only',
        'whole_tile_RGB_token_map_retained': False,
        'raw_token_retention': 'replay_source_digest_bounded_witnesses',
        'raw_fields_change_from_P': 'O_atom_id_not_applicable; direct_source_patch_index'}
    receipt_sha = json_hashed(ctx, dest.with_suffix('.complete.json'), receipt)
    if first_replay is not None:
        json_hashed(ctx, ctx.result_dir / 'first_tile_replay.json',
            {'status': 'complete', 'passed': True, 'tile_id': tid, 'binding': binding,
             'tile_receipt_sha256': receipt_sha, **first_replay})
    return receipt


def validate_group(ctx, items, binding, runner_sha, verified, attempt, checkpoint, first_replay):
    if not 1 <= len(items) <= MAX_COMMIT_TILES or len(verified) != len(items):
        raise ValueError('one to four independently verified tiles required')
    ordinals = [item['tile']['tile_ordinal'] for item in items]
    if (any(type(n) is not int or n < 0 for n in ordinals)
            or any(b != a + 4 for a, b in zip(ordinals, ordinals[1:]))
            or len({item['tile']['tile_id'] for item in items}) != len(items)
            or any(value.get('passed') is not True for value in verified)):
        raise ValueError('verification, unique tiles and original consecutive slot order required')
    if first_replay is not None and (len(items) != 1 or ordinals[0] != 0 or first_replay.get('passed') is not True):
        raise ValueError('first-tile replay requires its separate synchronous commit')
    if ordinals[0] == 0 and first_replay is None:
        raise ValueError('first tile requires successful original replay')
    if (checkpoint.get('wsi_id') != ctx.wsi_id or checkpoint.get('slot') != ordinals[0] % 4
            or checkpoint.get('runner_sha256') != runner_sha
            or checkpoint.get('last_tile_id') != items[-1]['tile']['tile_id']):
        raise ValueError('progress does not describe the exact committed group')
    module = route_module(ctx)
    for item in items:
        module.tile_checkpoint_path(ctx, item['tile'], attempt)
    return module


def tile_write_plan(ctx, item, payload, first_replay, attempt):
    module = route_module(ctx)
    tile, arrays = item['tile'], item['arrays']
    tid = tile['tile_id']
    dest = ctx.result_dir / 'compact/raw' / tid
    plan = {
        module.intent_path(ctx, tile): ('permanent', 4_000_000),
        dest.with_suffix('.parquet'): ('permanent', payload['compact'].nbytes * 3 + 8_000_000),
        dest.with_suffix('.masks.npy'): ('permanent', arrays['masks'].nbytes + 8192),
        ctx.scratch_dir / 'raw_tokens' / (tid + '.npy'): ('scratch', arrays['tokens'].nbytes + 8192),
        dest.with_suffix('.complete.json'): ('permanent', 4_000_000),
        module.tile_checkpoint_path(ctx, tile, attempt): ('permanent', 4_000_000)}
    if first_replay is not None:
        plan[ctx.result_dir / 'first_tile_replay.json'] = ('permanent', 4_000_000)
    return plan


class _GroupPlan:
    def __init__(self, ctx, items, payloads, first_replay, *, attempt):
        module = route_module(ctx)
        if not 1 <= len(items) <= MAX_COMMIT_TILES or len(items) != len(payloads):
            raise ValueError('finite four-tile allocation required')
        plans = [module.TileWriteBudget(ctx,
            tile_write_plan(ctx, item, payload, first_replay if index == 0 else None, attempt),
            tile=item['tile'], attempt=attempt) for index, (item, payload) in enumerate(zip(items, payloads))]
        first = plans[0]
        self.__dict__.update(first.__dict__)
        self.plan = dict(first.plan)
        if hasattr(first, 'groups'):
            self.groups = dict(first.groups)
        progress = module.tile_checkpoint_path(ctx, items[0]['tile'], attempt)
        for plan in plans[1:]:
            if (plan.owner_pid, plan.owner_create_time) != (self.owner_pid, self.owner_create_time):
                raise ValueError('group owner changed')
            for path, value in plan.plan.items():
                if path in self.plan:
                    if path != progress or value != self.plan[path]:
                        raise ValueError('overlapping scientific destinations')
                else:
                    self.plan[path] = value
            for group, definition in getattr(plan, 'groups', {}).items():
                if group in self.groups and self.groups[group] != definition:
                    raise ValueError('physical root/category changed within group')
                self.groups[group] = definition
        self.maxima = {key: 0 for key in first.maxima}
        for value in self.plan.values():
            key = value.get('group', value['category'])
            self.maxima[key] = self.maxima.get(key, 0) + value['charged_bound']


from .efficient_tile_budget import PrimaryTileBudget, SpillTileBudget
from .efficiency_metrics import ProfiledContext


class PrimaryGroupBudget(_GroupPlan, PrimaryTileBudget):
    pass


class SpillGroupBudget(_GroupPlan, SpillTileBudget):
    pass


def commit_group(ctx, items, binding, runner_sha, verified, *, attempt, checkpoint,
                 first_replay=None, timings=None):
    ctx = ProfiledContext(ctx)
    module = validate_group(ctx, items, binding, runner_sha, verified, attempt, checkpoint, first_replay)
    with measure(timings, 'commit_prepare_geometry_and_digests'):
        payloads = [prepare_payload(item) for item in items]
        intents = [verified_intent(ctx, item, payload, binding, runner_sha, checked,
                    first_replay if index == 0 else None)
            for index, (item, payload, checked) in enumerate(zip(items, payloads, verified))]
    cls = SpillGroupBudget if module is spill else PrimaryGroupBudget
    with measure(timings, 'commit_budget_plan_and_acquire'):
        allocation = cls(ctx, items, payloads, first_replay, attempt=attempt)
        writer = allocation.__enter__()
    receipts = []
    try:
        for index, (item, payload, checked, intent) in enumerate(zip(items, payloads, verified, intents)):
            with measure(timings, 'commit_intent_write'):
                json_hashed(writer, module.intent_path(ctx, item['tile']), intent)
            with measure(timings, 'commit_serialize_write_sync_and_receipt'):
                receipts.append(save_tile(writer, item, payload, binding, checked,
                                          first_replay if index == 0 else None))
        with measure(timings, 'commit_checkpoint_write'):
            json_hashed(writer, module.tile_checkpoint_path(ctx, items[-1]['tile'], attempt), checkpoint)
    except BaseException as error:
        with measure(timings, 'commit_budget_release'):
            allocation.__exit__(type(error), error, error.__traceback__)
        raise
    else:
        with measure(timings, 'commit_budget_release'):
            allocation.__exit__(None, None, None)
    return receipts
