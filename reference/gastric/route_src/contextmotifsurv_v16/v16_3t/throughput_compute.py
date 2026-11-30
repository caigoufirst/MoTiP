"""Bounded inference overlap, with the frozen RGB and instance algorithms.

The active runner does not import this module. Production forward remains
batch=1 until a separately bound numerical acceptance exists. Larger batches
are exposed to the engineering comparison only. No workers start at import.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import time

import numpy as np

from . import inference as science

MAX_FORWARD_BATCH = 4
POOL_COPY_ROWS = 256
MAX_IN_FLIGHT = 2


class PhaseTimes:
    """Finite aggregate timings; no sampling thread or per-cell log."""
    def __init__(self):
        self.seconds = {}
        self.calls = {}

    @contextmanager
    def measure(self, name):
        start = time.monotonic()
        try:
            yield
        finally:
            self.seconds[name] = self.seconds.get(name, 0.) + time.monotonic() - start
            self.calls[name] = self.calls.get(name, 0) + 1

    def record(self):
        return {"wall_seconds_by_call": dict(self.seconds), "calls": dict(self.calls),
                "overlapping_child_work_not_additive": True,
                "GPU_async_completion_included_in_later_copy_waits": True}


def forward_rgb_batch(model, rgbs):
    """Same normalization/AMP; a 1-element call preserves the original shape.

    Batches 2/4 are experimental: mathematical equivalence does not imply
    bitwise equivalence. They must never silently enter the batch=1 runner.
    """
    import torch
    import torch.nn.functional as F
    if not isinstance(rgbs, (list, tuple)) or len(rgbs) not in (1, 2, 4):
        raise ValueError("explicit forward batch of 1, 2 or 4 required")
    for rgb in rgbs:
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (1024, 1024, 3):
            raise ValueError("original uint8 1024-square RGB tile required")
    normalized = [np.ascontiguousarray(((rgb.astype(np.float32) / 255 - .5) / .5)
                                      .transpose(2, 0, 1)) for rgb in rgbs]
    tensor = (torch.from_numpy(normalized[0]).unsqueeze(0) if len(rgbs) == 1
              else torch.from_numpy(np.stack(normalized))).to("cuda")
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        pred = model(tensor, retrieve_tokens=True)
    pred["nuclei_binary_map"] = F.softmax(pred["nuclei_binary_map"], dim=1).permute(0, 2, 3, 1).float()
    pred["nuclei_type_map"] = F.softmax(pred["nuclei_type_map"], dim=1).permute(0, 2, 3, 1).float()
    pred["hv_map"] = pred["hv_map"].permute(0, 2, 3, 1).float()
    required = ("nuclei_binary_map", "nuclei_type_map", "hv_map", "tokens")
    if any(name not in pred or pred[name].shape[0] != len(rgbs) for name in required):
        raise ValueError("model output batch is incomplete")
    # Slices keep the original layout and GPU reduction; no CPU recomputation.
    return [{name: pred[name][i:i + 1] for name in required} for i in range(len(rgbs))]


def pooled_vectors(token_map, cells, patch_size):
    """One original GPU mean per ROI, followed by bounded bulk host copies.

    No integral image, alternate reduction, changed dtype, or ROI coalescing.
    Stacking already-converted float32 vectors only copies their values.
    """
    import torch
    if patch_size != 16 or len(token_map.shape) != 3:
        raise ValueError("frozen patch size and token-map layout required")
    entries = sorted(cells.items())
    result = np.empty((len(entries), int(token_map.shape[0])), np.float32)
    for first in range(0, len(entries), POOL_COPY_ROWS):
        batch = []
        for _, cell in entries[first:first + POOL_COPY_ROWS]:
            y0, x0, y1, x1 = map(int, np.asarray(cell["bbox"], np.int64).ravel())
            r0, c0 = max(0, math.floor(y0 / patch_size)), max(0, math.floor(x0 / patch_size))
            r1, c1 = min(token_map.shape[1], math.ceil(y1 / patch_size)), min(token_map.shape[2], math.ceil(x1 / patch_size))
            if not (r1 > r0 and c1 > c0):
                raise ValueError("empty saved token ROI")
            batch.append(token_map[:, r0:r1, c0:c1].mean(dim=(1, 2)).float())
        result[first:first + len(batch)] = torch.stack(batch).cpu().numpy()
    return result


def extract_assets_bulk(ctx, oracle, tile, rgb, predictions, instance_map, cells, patch_size):
    """Frozen extraction algebra; only ROI-vector host transfer is grouped.

    A differential fixture compares every field and array against the frozen
    function. Keeping a separate function avoids changing active scientific
    source or installing a global monkeypatch in another process.
    """
    from shapely.geometry import Polygon
    from ..v16_3p.cells import affine_points
    token_map = predictions["tokens"][0]
    host_vectors = pooled_vectors(token_map, cells, patch_size)
    inst = instance_map[0].cpu().numpy().astype(np.int32)
    rows, vectors, mask_bits, crops = [], [], [], []
    mask_offset = crop_offset = 0
    for local_id, cell in sorted(cells.items()):
        bbox = np.asarray(cell["bbox"], np.int64)
        y0, x0, y1, x1 = map(int, bbox.ravel())
        mask = inst[y0:y1, x0:x1] == int(local_id)
        assert mask.any()
        packed = np.packbits(mask.ravel(), bitorder="little")
        crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        r0, c0 = max(0, math.floor(y0 / patch_size)), max(0, math.floor(x0 / patch_size))
        r1 = min(token_map.shape[1], math.ceil(y1 / patch_size))
        c1 = min(token_map.shape[2], math.ceil(x1 / patch_size))
        assert r1 > r0 and c1 > c0
        vector = host_vectors[len(vectors)]
        assert vector.dtype == np.float32 and np.isfinite(vector).all()
        centroid = np.asarray(cell["centroid"], np.float64)
        contour = np.asarray(cell["contour"], np.float64)
        xy, global_contour = affine_points(centroid, tile), affine_points(contour, tile)
        poly = Polygon(global_contour)
        repair = not poly.is_valid
        if repair:
            poly = poly.buffer(0)
        if poly.is_empty or not math.isfinite(poly.area) or poly.area <= 0:
            raise RuntimeError("unrecoverable contour")
        raw_id = f'{ctx.wsi_id}:{tile["tile_id"]}:n{int(local_id):06d}'
        patch, status = oracle.query_points(xy[0], xy[1])
        assert int(status) != 2
        boxxy = affine_points(np.array([[x0, y0], [x1, y1]]), tile, centers=False)
        truncated = bool(mask[0, :].any() and y0 == 0 or mask[-1, :].any() and y1 == 1024
                         or mask[:, 0].any() and x0 == 0 or mask[:, -1].any() and x1 == 1024)
        edge = bool(x1 >= tile["resize_width"] and tile["pad_right"] > 0
                    or y1 >= tile["resize_height"] and tile["pad_bottom"] > 0)
        rows.append(dict(raw_id=raw_id, tile_id=tile["tile_id"], tile_ordinal=int(tile["tile_ordinal"]),
                         local_instance_id=int(local_id), x_um=float(xy[0]), y_um=float(xy[1]),
                         centroid_local=centroid.tolist(), bbox_local=bbox.ravel().tolist(),
                         contour_local_json=json.dumps(contour.tolist(), separators=(",", ":")),
                         contour_global_json=json.dumps(global_contour.tolist(), separators=(",", ":")),
                         bbox_global_um=boxxy.ravel().tolist(), contour_wkb=poly.wkb,
                         contour_area_um2=float(poly.area), contour_repaired=repair,
                         raw_type=int(cell["type"]), type_prob=float(cell["type_prob"]),
                         type_prob_semantics="instance_type_pixel_vote_count_divided_by_mask_count_plus_1e-6",
                         in_D=int(status) == 0, source_patch_index=int(patch), tile_truncated=truncated,
                         wsi_edge=edge, intersects_padding=bool(x1 > tile["resize_width"] or y1 > tile["resize_height"]),
                         token_row=len(vectors), token_grid_bbox=[r0, c0, r1, c1], mask_offset=mask_offset,
                         mask_bytes=len(packed), crop_offset=crop_offset, crop_bytes=crop.size,
                         mask_height=y1 - y0, mask_width=x1 - x0, raw_mask_pixels=int(mask.sum()),
                         affine_version="actual_readbox_pixel_center_v1", morphology_texture_status="not_computed"))
        vectors.append(vector)
        mask_bits.append(packed)
        crops.append(crop.ravel())
        mask_offset += len(packed)
        crop_offset += crop.size
    padding = np.indices((1024, 1024))[1] >= int(tile["resize_width"])
    padding |= np.indices((1024, 1024))[0] >= int(tile["resize_height"])
    arrays = dict(instance_map=inst, rgb=rgb, padding_mask=padding,
                  tokens=np.asarray(vectors, np.float32).reshape(len(vectors), token_map.shape[0]),
                  masks=np.concatenate(mask_bits) if mask_bits else np.empty(0, np.uint8),
                  crops=np.concatenate(crops) if crops else np.empty(0, np.uint8),
                  token_map=token_map.detach().cpu().numpy())
    return rows, arrays


class SplitPostprocessor:
    """Submit/receive on the unchanged owned CPU postprocessor socket.

    Only one CPU request exists at a time. The parent can run the next forward
    while that CPU works. There are no additional threads or child processes.
    """
    def __init__(self, original, timeout=600.):
        if timeout <= 0 or timeout > 600:
            raise ValueError("original 600-second maximum must be retained")
        self.original, self.timeout = original, float(timeout)
        self.pending = None

    def submit(self, key, predictions):
        from ..v16_3p.cpu_postprocess import send
        if self.pending is not None or self.original.closed or self.original.process.poll() is not None:
            raise RuntimeError("postprocessor must be alive with no pending request")
        start = time.monotonic()
        names = ("nuclei_binary_map", "nuclei_type_map", "hv_map")
        payload = {name: predictions[name].detach().cpu().numpy() for name in names}
        if any(value.shape[0] != 1 for value in payload.values()):
            raise ValueError("production CPU postprocessing keeps one tile per request")
        self.pending = (key, start + self.timeout)
        self.original.socket.settimeout(max(.001, start + self.timeout - time.monotonic()))
        send(self.original.socket, payload)

    def receive(self, key):
        import torch
        from ..v16_3p.cpu_postprocess import receive
        if self.pending is None or self.pending[0] != key:
            raise ValueError("postprocessor reply must match its exact pending tile")
        left = self.pending[1] - time.monotonic()
        if left <= 0:
            raise TimeoutError("CPU postprocessor exceeded original 600-second deadline")
        self.original.socket.settimeout(left)
        result = receive(self.original.socket)
        if "error" in result:
            raise RuntimeError(result["error"])
        if set(result) != {"instance", "cells"} or len(result["cells"]) != 1:
            raise ValueError("CPU postprocessor returned an invalid single-tile response")
        self.pending = None
        return torch.from_numpy(result["instance"]), result["cells"][0]


@dataclass
class PendingPrediction:
    tile: dict
    rgb: object
    prediction: object
    started: float
    post_submitted: bool = False
    instance: object = None
    cells: object = None


class TwoTileCompute:
    """Explicit bounded producer, never an unbounded generator prefetch.

    Caller credit includes tiles already transferred to verification/commit.
    fill() cannot create an unseen third tile behind an outstanding receipt.
    """
    def __init__(self, model, slide, post, timings=None):
        self.model, self.slide, self.post = model, slide, post
        self.timings = timings or PhaseTimes()
        self.pending = []
        self.last_ordinal = -1
        self.peak_predictions = 0

    def fill(self, tile, *, outstanding_elsewhere=0):
        ordinal = int(tile["tile_ordinal"])
        if (type(outstanding_elsewhere) is not int or outstanding_elsewhere < 0
                or len(self.pending) + outstanding_elsewhere >= MAX_IN_FLIGHT
                or ordinal <= self.last_ordinal):
            raise ValueError("two-tile credit or ordered forward violated")
        start = time.monotonic()
        item = PendingPrediction(tile, None, {}, start)
        self.pending.append(item)
        self.last_ordinal = ordinal
        self.peak_predictions = max(self.peak_predictions, len(self.pending))
        with self.timings.measure("RGB_read"):
            item.rgb = science.reconstruct_rgb(self.slide, tile)
        with self.timings.measure("forward_and_softmax_enqueue"):
            item.prediction = forward_rgb_batch(self.model, [item.rgb])[0]
        if len(self.pending) == 1:
            self._submit(item)
        return item

    def _submit(self, item):
        with self.timings.measure("post_send_and_GPU_copy_wait"):
            self.post.submit(item.tile["tile_id"], item.prediction)
        item.post_submitted = True

    def start_head(self):
        """Call after transferring the previous result to the caller's queue.

        A failed send must not strand an extracted result between owners.
        """
        if self.pending and not self.pending[0].post_submitted:
            self._submit(self.pending[0])

    def finish_head(self, ctx, oracle):
        if not self.pending or not self.pending[0].post_submitted:
            raise ValueError("no ordered CPU postprocessing result is pending")
        item = self.pending[0]
        with self.timings.measure("post_receive_wait"):
            instance, cells = self.post.receive(item.tile["tile_id"])
        item.instance, item.cells = instance, cells
        with self.timings.measure("extract_assets"):
            rows, arrays = extract_assets_bulk(ctx, oracle, item.tile, item.rgb,
                                              item.prediction, instance, cells, int(self.model.patch_size))
            table = science.raw_table(rows)
        self.pending.pop(0)
        return {"tile": item.tile, "table": table, "arrays": arrays, "started": item.started}

    def failed_predictions(self):
        """Retain pending RGB/predictions when a caller records a failure."""
        for item in self.pending:
            arrays = {name: value.detach().cpu().numpy() for name, value in item.prediction.items()}
            if item.rgb is not None:
                arrays["rgb"] = item.rgb
            if item.instance is not None:
                arrays["instance_map"] = item.instance.cpu().numpy()
            yield item.tile, arrays

    def retain_failure(self, ctx, attempt, error):
        """Keep original predictions, instance map and native-cell evidence."""
        for tile, arrays in self.failed_predictions():
            science._diagnostic(ctx, attempt, tile['tile_id'], arrays, error)
        def numpy_json(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(type(value).__name__)
        for item in self.pending:
            if item.cells is not None:
                content = json.dumps({'tile': item.tile, 'native_cells': [item.cells], 'error': repr(error)},
                                     default=numpy_json, allow_nan=False).encode()
                path = ctx.scratch_dir / 'failures' / attempt.name / (item.tile['tile_id'] + '.native_cells.json')
                with ctx.budget.artifact(path, len(content) + 4096, category='scratch') as stream:
                    stream.write(content)
