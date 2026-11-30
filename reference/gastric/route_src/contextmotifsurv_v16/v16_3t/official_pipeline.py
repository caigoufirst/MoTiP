"""Two fixed four-tile cohorts: GPU next batch overlaps the CuPy actor.

The caller owns verified/committing tiles and must include that credit when
prefetching. No extra worker or compute thread is created by this module.
"""
from collections import deque
import time

from .batch4_compute import cohort_binding, padded_rgbs
from .throughput_compute import (TwoTileCompute, PendingPrediction,
                                forward_rgb_batch, extract_assets_bulk)
from . import inference as science

MAX_PENDING = 8


class OfficialBatchCompute(TwoTileCompute):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.groups = deque()

    def enqueue(self,group,committed_ordinals=(),*,outstanding_elsewhere=0):
        cohort_binding(group)
        committed=set(committed_ordinals)
        todo=[tile for tile in group if int(tile['tile_ordinal']) not in committed]
        if not todo:return
        if (type(outstanding_elsewhere) is not int or outstanding_elsewhere<0
                or len(todo)+len(self.pending)+outstanding_elsewhere>MAX_PENDING
                or len(self.groups)>=2 or int(todo[0]['tile_ordinal'])<=self.last_ordinal):
            raise ValueError('two-cohort credit or ordered forward violated')
        started=time.monotonic()
        items=[PendingPrediction(tile,None,{},started) for tile in todo]
        self.groups.append(items)
        self.pending.extend(items)
        self.last_ordinal=int(todo[-1]['tile_ordinal'])
        self.peak_predictions=max(self.peak_predictions,len(self.pending)+outstanding_elsewhere)
        by_id={item.tile['tile_id']:item for item in items}
        rgbs=[]
        with self.timings.measure('RGB_read'):
            for tile in group:
                rgb=science.reconstruct_rgb(self.slide,tile)
                rgbs.append(rgb)
                if tile['tile_id'] in by_id:by_id[tile['tile_id']].rgb=rgb
        with self.timings.measure('batch4_forward_and_softmax_enqueue'):
            predictions=forward_rgb_batch(self.model,padded_rgbs(rgbs))
        for tile,prediction in zip(group,predictions):
            if tile['tile_id'] in by_id:by_id[tile['tile_id']].prediction=prediction
        self.start_head()

    def start_head(self):
        if not self.groups or self.post.pending is not None:return
        items=self.groups[0]
        if any(item.post_submitted for item in items):
            raise ValueError('CuPy cohort cannot be submitted twice')
        with self.timings.measure('cupy_batch_send_and_copy_wait'):
            self.post.submit_batch([item.tile['tile_id'] for item in items],
                                   [item.prediction for item in items])
        for item in items:item.post_submitted=True

    def finish_group(self,ctx,oracle):
        if not self.groups or not all(item.post_submitted for item in self.groups[0]):
            raise ValueError('no complete CuPy cohort is pending')
        items=self.groups[0]
        with self.timings.measure('cupy_batch_receive_wait'):
            instance,cells=self.post.receive_batch([item.tile['tile_id'] for item in items])
        result=[]
        for index,item in enumerate(items):
            item.instance,item.cells=instance[index:index+1],cells[index]
        # Keep every source prediction/partial extraction until all output rows
        # have transferred to the caller; exceptions retain all group evidence.
        with self.timings.measure('extract_assets'):
            for item in items:
                rows,arrays=extract_assets_bulk(ctx,oracle,item.tile,item.rgb,item.prediction,
                                                item.instance,item.cells,int(self.model.patch_size))
                result.append({'tile':item.tile,'table':science.raw_table(rows),
                               'arrays':arrays,'started':item.started})
        self.groups.popleft()
        del self.pending[:len(items)]
        return result
