"""User-authorized batch=4 with immutable slot cohorts and exact replay.

Batch=4 deliberately is not the old batch=1 numerical contract. The same
four inputs, positions and padding must be used again after any interruption.
At most four uncommitted tiles exist; no extra worker/thread or next WSI.
"""
import math
import time

import numpy as np

from . import inference as science
from .throughput_compute import TwoTileCompute, PendingPrediction, forward_rgb_batch

BATCH = 4
COHORT_POLICY = 'four_consecutive_tiles_in_original_GPU_slot_repeat_last_to_four_v1'


def cohorts(tiles):
    tiles = list(tiles)
    ordinals = [int(tile['tile_ordinal']) for tile in tiles]
    if ordinals and (ordinals[0] not in range(4) or
                     any(b != a + 4 for a, b in zip(ordinals, ordinals[1:]))):
        raise ValueError('cohorts require the complete original slot, including committed tiles')
    return [tiles[first:first + BATCH] for first in range(0, len(tiles), BATCH)]


def padded_rgbs(rgbs):
    if not 1 <= len(rgbs) <= BATCH:
        raise ValueError('a batch cohort contains one to four actual tiles')
    return [*rgbs, *([rgbs[-1]] * (BATCH - len(rgbs)))]


def cohort_binding(group):
    ids = [tile['tile_id'] for tile in group]
    ordinals = [int(tile['tile_ordinal']) for tile in group]
    if (not 1 <= len(group) <= BATCH or (ordinals[0] // 4) % BATCH != 0
            or any(b != a + 4 for a, b in zip(ordinals, ordinals[1:]))
            or len(set(ids)) != len(ids)):
        raise ValueError('batch membership/position differs from the fixed slot cohort')
    return {'policy': COHORT_POLICY, 'tile_ids': ids,
            'forward_tile_ids': ids + [ids[-1]] * (BATCH - len(ids)),
            'tile_ordinals': ordinals, 'batch': BATCH}


class FourTileCompute(TwoTileCompute):
    def fill_group(self, group, committed_ordinals=()):
        if self.pending:
            raise ValueError('previous cohort must be committed before another forward')
        cohort_binding(group)
        committed = set(committed_ordinals)
        todo = [tile for tile in group if int(tile['tile_ordinal']) not in committed]
        if not todo:
            return
        if int(todo[0]['tile_ordinal']) <= self.last_ordinal:
            raise ValueError('batch forward order changed')
        started = time.monotonic()
        # Retain reconstructed inputs if the forward or output extraction fails.
        items = {tile['tile_id']: PendingPrediction(tile, None, {}, started) for tile in todo}
        self.pending.extend(items.values())
        self.last_ordinal = int(todo[-1]['tile_ordinal'])
        self.peak_predictions = max(self.peak_predictions, len(self.pending))
        rgbs = []
        with self.timings.measure('RGB_read'):
            for tile in group:
                rgb = science.reconstruct_rgb(self.slide, tile)
                rgbs.append(rgb)
                if tile['tile_id'] in items:
                    items[tile['tile_id']].rgb = rgb
        with self.timings.measure('batch4_forward_and_softmax_enqueue'):
            predictions = forward_rgb_batch(self.model, padded_rgbs(rgbs))
        for tile, prediction in zip(group, predictions):
            if tile['tile_id'] in items:
                items[tile['tile_id']].prediction = prediction
        self.start_head()


def replay_first(ctx, slide, model, group, item, gpu_uuid, runtime):
    """A second actual batch=4 forward; saved ROIs, original mean and exact bits.

    No postprocessing is called by replay, and no batch=1 tolerance is used.
    """
    binding = cohort_binding(group)
    if item['tile'] != group[0] or int(group[0]['tile_ordinal']) != 0:
        raise ValueError('only the first positive-D tile opens the original replay gate')
    rgbs = [science.reconstruct_rgb(slide, tile) for tile in group]
    prediction = forward_rgb_batch(model, padded_rgbs(rgbs))[0]
    token_map = prediction['tokens'][0]
    vectors = []
    for row in item['table'].to_pandas().itertuples(index=False):
        r0, c0, r1, c1 = map(int, row.token_grid_bbox)
        if not (0 <= r0 < r1 <= token_map.shape[1] and 0 <= c0 < c1 <= token_map.shape[2]):
            raise ValueError('saved ROI outside replay map')
        vectors.append(token_map[:, r0:r1, c0:c1].mean(dim=(1, 2)).float().cpu().numpy())
    tokens = np.asarray(vectors, np.float32).reshape(len(vectors), token_map.shape[0])
    replay_map = token_map.detach().cpu().numpy()
    arrays = item['arrays']
    result = {'RGB': science.compare_bits(arrays['rgb'], rgbs[0]),
              'tokens': science.compare_bits(arrays['tokens'], tokens),
              'token_map': science.compare_bits(arrays['token_map'], replay_map),
              'GPU_UUID': gpu_uuid, 'runtime_id': runtime, 'cohort': binding,
              'forward': {'batch': BATCH, 'eval': not model.training, 'autocast': 'cuda_float16',
                          'postprocessing_called': False, 'saved_ROIs_used': True,
                          'batch1_equivalence_claimed': False, 'cohort': binding}}
    if not all(result[name]['equal'] for name in ('RGB', 'tokens', 'token_map')):
        arrays['replayed_tokens'], arrays['replayed_token_map'] = tokens, replay_map
        raise RuntimeError('token_replay_mismatch_batch4')
    result['passed'] = True
    return result
