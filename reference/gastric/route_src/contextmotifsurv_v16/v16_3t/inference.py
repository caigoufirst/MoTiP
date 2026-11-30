"""Frozen P CellViT inference with explicit T inputs, storage and verification.

All raw nuclei and masks are retained. A tile's RGB/token map are held in RAM
until independent verification. Raw float32 vectors stay in current-WSI scratch
until the separate deduplication/representative-digest stage verifies them.
"""
from pathlib import Path
import fcntl
import gc
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .context import TaskContext, PatchStateOracle
from .replay import (ROOT, BAD_GPU, canonical_json, file_hash, configure_process,
                     reconstruct_rgb, forward_saved_rois, canonical_token_digest,
                     numeric_digest, compare_bits, gpu_snapshot, ReplayMonitor, utc)
from .compact import compact_raw_table, restore_raw_table, SCHEMA
from .setup import json_artifact
from .runtime import Monitor
from .budget import BoundedFile
from ..v16_3p.cpu_postprocess import send, receive, serve


class IsolatedPostprocessor:
    """Same unchanged CPU postprocessor server; new explicit T log destination."""
    def __init__(self, ctx, slot, attempt):
        from ..v16_3p.runtime import PYTHON
        local, remote = socket.socketpair()
        self.socket = local
        self.socket.settimeout(600)
        self.closed = False
        self.output_failure = None
        self.ctx = ctx
        allowed = []
        for part in os.environ.get("V16_ORIGINAL_ALLOWED_CPUS", "0-31").split(","):
            pair = part.split("-")
            allowed.extend(range(int(pair[0]), int(pair[-1]) + 1))
        cpu = allowed[min(8 + slot, len(allowed) - 1)]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = env["V16_3P_GPU_UUID"] = ""
        self.output_reservation = ctx.budget.acquire("postprocessor_stdout_" + attempt.name, 2_000_000)
        self.output_stream = BoundedFile(attempt / "postprocess_stdout.log", 1_000_000)
        self.process = subprocess.Popen(["python"], executable=str(PYTHON), stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        pass_fds=[remote.fileno()], env=env, cwd=ctx.source_root)
        code = (f"import os\nos.sched_setaffinity(0,[{cpu}])\n"
                "from contextmotifsurv_v16.v16_3t.replay import configure_process\n"
                "from contextmotifsurv_v16.v16_3t.runtime import Monitor\n"
                "from contextmotifsurv_v16.v16_3t.context import TaskContext\n"
                "from contextmotifsurv_v16.v16_3p.cpu_postprocess import serve\n"
                "limits=configure_process()\n"
                f"ctx=TaskContext.from_wsi({ctx.wsi_id!r},data_root={str(ctx.data_root)!r})\n"
                f"with Monitor(ctx,{'postprocess/'+ctx.wsi_id+'/'+attempt.name!r}):\n    serve({remote.fileno()})\n")
        def drain_output():
            try:
                while True:
                    block = self.process.stdout.read(4096)
                    if not block:
                        break
                    self.output_stream.write(block)
                    self.output_stream.flush()
            except BaseException as error:
                self.output_failure = repr(error)
                if self.process.poll() is None:
                    self.process.terminate()
        self.output_thread = threading.Thread(target=drain_output, daemon=True)
        self.output_thread.start()
        try:
            self.process.stdin.write(code.encode())
            self.process.stdin.close()
        except BaseException:
            self.close(abort=True)
            raise
        finally:
            remote.close()

    def post_process_batch(self, predictions):
        import torch
        if self.process.poll() is not None:
            raise RuntimeError(("postprocessor_exited", self.process.returncode, self.output_failure))
        names = ("nuclei_binary_map", "nuclei_type_map", "hv_map")
        send(self.socket, {k: predictions[k].detach().cpu().numpy() for k in names})
        try:
            result = receive(self.socket)
        except (TimeoutError, OSError, EOFError) as error:
            self.close(abort=True)
            raise RuntimeError("CPU postprocessor failed or exceeded 600s; tile uncommitted") from error
        if "error" in result:
            raise RuntimeError(result["error"])
        return torch.from_numpy(result["instance"]), result["cells"]

    def close(self, abort=False):
        if self.closed:
            return
        self.closed = True
        if not abort:
            try:
                send(self.socket, None)
            except OSError:
                pass
        self.socket.close()
        if abort and self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)
            if not abort:
                raise RuntimeError("owned CPU postprocessor failed to stop")
        self.output_thread.join(timeout=10)
        self.output_stream.close()
        self.ctx.budget.release(self.output_reservation,
                                "failed_retained" if abort or self.output_failure else "complete")
        if not abort and (self.process.returncode != 0 or self.output_failure):
            raise RuntimeError("CPU postprocessor failed")


def extract_assets(ctx, oracle, tile, rgb, predictions, instance_map, cells, patch_size):
    """Original P extraction algebra, TaskContext and direct D membership only."""
    from shapely.geometry import Polygon
    from ..v16_3p.cells import affine_points
    token_map = predictions["tokens"][0]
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
        vector = token_map[:, r0:r1, c0:c1].mean(dim=(1, 2)).float().cpu().numpy()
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


def raw_table(rows):
    if rows:
        return pa.Table.from_pylist(rows)
    # Preserve usable column schema for an exactly empty model tile.
    example = {"raw_id": pa.string(), "tile_id": pa.string(), "tile_ordinal": pa.int64(),
               "local_instance_id": pa.int64(), "x_um": pa.float64(), "y_um": pa.float64(),
               "centroid_local": pa.list_(pa.float64()), "bbox_local": pa.list_(pa.int64()),
               "contour_local_json": pa.string(), "contour_global_json": pa.string(),
               "bbox_global_um": pa.list_(pa.float64()), "contour_wkb": pa.binary(),
               "contour_area_um2": pa.float64(), "contour_repaired": pa.bool_(), "raw_type": pa.int64(),
               "type_prob": pa.float64(), "type_prob_semantics": pa.string(), "in_D": pa.bool_(),
               "source_patch_index": pa.int64(), "tile_truncated": pa.bool_(), "wsi_edge": pa.bool_(),
               "intersects_padding": pa.bool_(), "token_row": pa.int64(), "token_grid_bbox": pa.list_(pa.int64()),
               "mask_offset": pa.int64(), "mask_bytes": pa.int64(), "crop_offset": pa.int64(),
               "crop_bytes": pa.int64(), "mask_height": pa.int64(), "mask_width": pa.int64(),
               "raw_mask_pixels": pa.int64(), "affine_version": pa.string(), "morphology_texture_status": pa.string()}
    return pa.table({k: pa.array([], type=v) for k, v in example.items()})


def process_tile(ctx, oracle, slide, model, post, tile, attempt=None):
    import torch
    import torch.nn.functional as F
    rgb = reconstruct_rgb(slide, tile)
    norm = ((rgb.astype(np.float32) / 255 - .5) / .5).transpose(2, 0, 1)
    tensor = torch.from_numpy(np.ascontiguousarray(norm)).unsqueeze(0).to("cuda")
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        pred = model(tensor, retrieve_tokens=True)
    pred["nuclei_binary_map"] = F.softmax(pred["nuclei_binary_map"], dim=1).permute(0, 2, 3, 1).float()
    pred["nuclei_type_map"] = F.softmax(pred["nuclei_type_map"], dim=1).permute(0, 2, 3, 1).float()
    pred["hv_map"] = pred["hv_map"].permute(0, 2, 3, 1).float()
    try:
        instance, cells = post.post_process_batch(pred)
        rows, arrays = extract_assets(ctx, oracle, tile, rgb, pred, instance, cells[0], int(model.patch_size))
    except BaseException as error:
        if attempt is not None:
            diagnostic = {"rgb": rgb, **{k: v.detach().cpu().numpy() for k, v in pred.items()}}
            if "instance" in locals():
                diagnostic["instance_map"] = instance.cpu().numpy()
            _diagnostic(ctx, attempt, tile["tile_id"], diagnostic, error)
            if "cells" in locals():
                def numpy_json(value):
                    if isinstance(value, np.ndarray):
                        return value.tolist()
                    if isinstance(value, np.generic):
                        return value.item()
                    raise TypeError(type(value).__name__)
                content = json.dumps({"tile": tile, "native_cells": cells, "error": repr(error)},
                                     default=numpy_json, allow_nan=False).encode()
                path = ctx.scratch_dir / "failures" / attempt.name / (tile["tile_id"] + ".native_cells.json")
                with ctx.budget.artifact(path, len(content) + 4096, category="scratch") as stream:
                    stream.write(content)
        raise
    return raw_table(rows), arrays


def _array_artifact(ctx, path, array, category="permanent"):
    with ctx.budget.artifact(path, array.nbytes + 8192, category=category) as stream:
        np.save(stream, array, allow_pickle=False)


def save_tile(ctx, tile, table, arrays, binding, independent, first_replay=None):
    tid = tile["tile_id"]
    dest = ctx.result_dir / "compact/raw" / tid
    compact = compact_raw_table(table, 0)
    # Verify reconstructible geometry before omitting its duplicate representation.
    restored = restore_raw_table(compact, tile).select(table.column_names)
    if not restored.equals(table):
        raise RuntimeError("compact raw serialization is not lossless")
    with ctx.budget.artifact(dest.with_suffix(".parquet"), compact.nbytes * 3 + 8_000_000) as stream:
        pq.write_table(compact, stream, compression="zstd", compression_level=3)
    _array_artifact(ctx, dest.with_suffix(".masks.npy"), arrays["masks"])
    token_path = ctx.scratch_dir / "raw_tokens" / (tid + ".npy")
    _array_artifact(ctx, token_path, arrays["tokens"], category="scratch")
    frame = table.to_pandas()
    digest = canonical_token_digest(frame, arrays["tokens"])
    check_tokens = np.load(token_path, mmap_mode="r", allow_pickle=False)
    assert canonical_token_digest(frame, check_tokens) == digest
    check_raw = restore_raw_table(pq.read_table(dest.with_suffix(".parquet")), tile).select(table.column_names)
    assert check_raw.equals(table)
    assert np.array_equal(np.load(dest.with_suffix(".masks.npy")), arrays["masks"])
    receipt = {"status": "complete", "schema": SCHEMA, "UTC": utc(), "binding": binding,
               "tile": tile, "raw_rows": len(table), "raw_start": 0, "raw_stop": len(table),
               "index_pending_global": True, "D_raw": int(np.sum(frame.in_D)),
               "files": {tid + suffix: file_hash(dest.with_suffix(suffix)) for suffix in (".parquet", ".masks.npy")},
               "raw_token_digest": digest, "qualified_token_digest": None,
               "qualified_digest_status": "pending_global_deduplication",
               "tile_RGB_digest": numeric_digest(arrays["rgb"]),
               "token_map_digest": numeric_digest(arrays["token_map"]),
               "packed_mask_digest": numeric_digest(arrays["masks"]),
               "scratch_tokens": {"path": str(token_path), "file_sha256": file_hash(token_path),
                                  "retention": "current_WSI_until_verified_representative_digest"},
               "independent_raw_verification": independent, "immediate_first_tile_replay": first_replay,
               "high_dimensional_assets_written": "raw_float32_tokens_current_WSI_scratch_only",
               "whole_tile_RGB_token_map_retained": False,
               "raw_token_retention": "replay_source_digest_bounded_witnesses",
               "raw_fields_change_from_P": "O_atom_id_not_applicable; direct_source_patch_index"}
    json_artifact(ctx, dest.with_suffix(".complete.json"), receipt)
    if first_replay is not None:
        json_artifact(ctx, ctx.result_dir / "first_tile_replay.json",
                      {"status": "complete", "passed": True, "tile_id": tid, "binding": binding,
                       "tile_receipt_sha256": file_hash(dest.with_suffix(".complete.json")), **first_replay})
    return receipt


def resume_tile(ctx, tile, binding):
    dest = ctx.result_dir / "compact/raw" / tile["tile_id"]
    path = dest.with_suffix(".complete.json")
    if not path.exists():
        return None
    receipt = json.loads(path.read_text())
    assert receipt["status"] == "complete" and receipt["binding"] == binding
    assert receipt["tile"] == tile and receipt["independent_raw_verification"]["passed"] is True
    for filename, digest in receipt["files"].items():
        assert file_hash(path.parent / filename) == digest, ("resume corrupt", filename)
    token = Path(receipt["scratch_tokens"]["path"])
    if not token.exists():
        raise RuntimeError("scratch token released: use frozen replay recovery, never redetect")
    assert file_hash(token) == receipt["scratch_tokens"]["file_sha256"]
    raw = pq.read_table(dest.with_suffix(".parquet")).to_pandas()
    assert canonical_token_digest(raw, np.load(token, mmap_mode="r")) == receipt["raw_token_digest"]
    if int(tile["tile_ordinal"]) == 0:
        replay = receipt["immediate_first_tile_replay"]
        assert replay and replay["passed"] and replay["tokens"]["equal"] and replay["RGB"]["equal"]
        gate = ctx.result_dir / "first_tile_replay.json"
        if not gate.exists():
            json_artifact(ctx, gate, {"status": "complete", "passed": True, "tile_id": tile["tile_id"],
                                     "binding": binding, "tile_receipt_sha256": file_hash(path), **replay})
        else:
            existing = json.loads(gate.read_text())
            assert existing["passed"] and existing["tile_receipt_sha256"] == file_hash(path)
    return receipt


def _diagnostic(ctx, attempt, tid, arrays, error):
    # Only failed new T tile arrays are retained; write bound includes all source
    # bytes plus ZIP overhead before opening the file. Never delete old P/S data.
    path = ctx.scratch_dir / "failures" / attempt.name / (tid + ".npz")
    bound = sum(a.nbytes for a in arrays.values()) * 2 + 8_000_000
    with ctx.budget.artifact(path, bound, category="scratch") as stream:
        np.savez_compressed(stream, **arrays)
    json_artifact(ctx, attempt / (tid + ".failure.json"),
                  {"status": "failed", "error": repr(error), "diagnostic": str(path),
                   "diagnostic_sha256": file_hash(path), "old_assets_touched": False})


def gpu_worker(ctx, slot=0):
    """One frozen per-WSI slot. Controller gates and schedules the 355 WSIs."""
    configure_process()
    cfg_path = ctx.manifest_dir / "inference_config.json"
    cfg = json.loads(cfg_path.read_text())
    assert cfg["wsi_id"] == ctx.wsi_id and cfg["batch"] == 1
    assert file_hash(ctx.manifest_dir / "tiles.parquet") == cfg["tiles_sha256"]
    uuid = cfg["GPU_UUIDs"][slot]
    assert uuid != BAD_GPU and os.environ.get("CUDA_VISIBLE_DEVICES") == uuid
    tiles = pd.read_parquet(ctx.manifest_dir / "tiles.parquet")
    selected = tiles[tiles.gpu_slot.eq(slot)].sort_values("tile_ordinal")
    stamp = "slot" + str(slot) + "_" + str(time.time_ns())
    attempt = ctx.log_dir / "inference" / ctx.wsi_id / stamp
    attempt.mkdir(parents=True, exist_ok=False)
    temporary = ctx.scratch_dir / ("slot" + str(slot))
    temporary.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(temporary)
    tempfile.tempdir = str(temporary)
    result = {"status": "running", "wsi_id": ctx.wsi_id, "slot": slot, "GPU_UUID": uuid,
              "started_UTC": utc(), "tiles_completed_this_attempt": 0, "tiles_resumed": 0}
    lock = None
    post = None
    # Bounded metadata and library temp reservations cover monitor/postprocess
    # logs; each scientific artifact additionally owns an exact write bound.
    with ctx.budget.reserve(stamp + "_logs", 64_000_000):
        with ctx.budget.reserve(stamp + "_runtime_temp", 1_000_000_000, category="scratch"):
            with Monitor(ctx, "inference/" + ctx.wsi_id + "/" + stamp):
                try:
                    lock_path = ctx.source_root.parents[1] / "resource_reservations" / (uuid + ".lock")
                    lock = lock_path.open("r")
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    result["preflight_GPU"] = gpu_snapshot(uuid)
                    import torch
                    import openslide
                    import cv2
                    torch.set_num_threads(1)
                    torch.set_num_interop_threads(1)
                    cv2.setNumThreads(1)
                    from ..v16_3p.runtime_identity import require_runtime
                    runtime = require_runtime()
                    assert runtime == cfg["runtime_id"]
                    code = {str(p.relative_to(ctx.source_root)): file_hash(p) for p in
                            [Path(__file__), Path(__file__).with_name("replay.py"),
                             Path(__file__).with_name("context.py"), Path(__file__).with_name("verification.py")]}
                    binding = {"config_sha256": file_hash(cfg_path), "runtime_id": runtime,
                               "GPU_UUID": uuid, "batch": 1, "implementation_sha256": code,
                               "checkpoint_sha256": cfg["checkpoint_sha256"], "schema": SCHEMA}
                    result["binding"] = binding
                    json_artifact(ctx, attempt / "checkpoint.json", result)
                    from ..v16_3p.cells import SOURCE, CHECKPOINT, MODEL_HASH
                    assert cfg["checkpoint_sha256"] == MODEL_HASH
                    sys.path.insert(0, str(SOURCE))
                    from cellvit.models.cell_segmentation.cellvit_sam import CellViTSAM
                    cp = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
                    c = cp["config"]
                    assert c["transformations.normalize.mean"] == c["transformations.normalize.std"] == [.5, .5, .5]
                    model = CellViTSAM(model_path=None, num_nuclei_classes=int(c["data.num_nuclei_classes"]),
                                       num_tissue_classes=int(c["data.num_tissue_classes"]), vit_structure=c["model.backbone"])
                    msg = model.load_state_dict(cp["model_state_dict"], strict=True)
                    assert not msg.missing_keys and not msg.unexpected_keys and model.patch_size == 16
                    result["pre_CUDA_GPU"] = gpu_snapshot(uuid)
                    model.eval().to("cuda")
                    del cp
                    gc.collect()
                    result["loaded_GPU"] = gpu_snapshot(uuid, require_idle=False)
                    assert any(p["pid"] == str(os.getpid()) and p["name"] == "python" for p in result["loaded_GPU"]["processes"])
                    post = IsolatedPostprocessor(ctx, slot, attempt)
                    oracle = PatchStateOracle(ctx)
                    from .verification import IndependentPatchD, verify_detection_tile
                    independent_oracle = IndependentPatchD(ctx.task)
                    header = json.loads((ctx.manifest_dir / "wsi_header.json").read_text())
                    stat = Path(header["path"]).stat()
                    assert (stat.st_size, stat.st_mtime_ns) == (header["size_bytes"], header["mtime_ns"])
                    with openslide.OpenSlide(header["path"]) as slide:
                        for tile in selected.to_dict("records"):
                            if resume_tile(ctx, tile, binding) is not None:
                                result["tiles_resumed"] += 1
                                continue
                            # Other slots must not get ahead of this WSI's first
                            # exact same-device replay and independent raw check.
                            if int(tile["tile_ordinal"]) != 0:
                                gate = ctx.result_dir / "first_tile_replay.json"
                                deadline = time.monotonic() + 600
                                while not gate.exists():
                                    if time.monotonic() > deadline:
                                        raise RuntimeError("first tile replay gate unavailable")
                                    time.sleep(1)
                                first = json.loads(gate.read_text())
                                assert first["passed"] and first["binding"]["config_sha256"] == binding["config_sha256"]
                            started = time.monotonic()
                            table, arrays = process_tile(ctx, oracle, slide, model, post, tile, attempt=attempt)
                            try:
                                first_replay = None
                                if int(tile["tile_ordinal"]) == 0:
                                    rgb = reconstruct_rgb(slide, tile)
                                    replay_tokens, replay_map, forward = forward_saved_rois(model, rgb, table.to_pandas())
                                    first_replay = {"RGB": compare_bits(arrays["rgb"], rgb),
                                                    "tokens": compare_bits(arrays["tokens"], replay_tokens),
                                                    "token_map": compare_bits(arrays["token_map"], replay_map),
                                                    "forward": forward, "GPU_UUID": uuid, "runtime_id": runtime}
                                    equal = first_replay["RGB"]["equal"] and first_replay["tokens"]["equal"]
                                    if not len(table):
                                        equal = equal and first_replay["token_map"]["equal"]
                                    if not equal:
                                        arrays["replayed_tokens"] = replay_tokens
                                        arrays["replayed_token_map"] = replay_map
                                        raise RuntimeError("token_replay_mismatch")
                                    first_replay["passed"] = True
                                    del replay_tokens, replay_map, rgb
                                verified = verify_detection_tile(ctx, tile, table, arrays, oracle=independent_oracle)
                                save_tile(ctx, tile, table, arrays, binding, verified, first_replay)
                            except BaseException as error:
                                _diagnostic(ctx, attempt, tile["tile_id"], arrays, error)
                                raise
                            result["tiles_completed_this_attempt"] += 1
                            result["last_tile_id"] = tile["tile_id"]
                            json_artifact(ctx, attempt / "checkpoint.json", result)
                            print(json.dumps({"wsi_id": ctx.wsi_id, "slot": slot, "tile": tile["tile_id"],
                                              "ordinal": int(tile["tile_ordinal"]), "raw": len(table),
                                              "seconds": time.monotonic() - started}), flush=True)
                            del table, arrays
                            gc.collect()
                    post.close()
                    post = None
                    result["status"] = "complete"
                except BaseException as error:
                    result["status"] = "failed"
                    result["error"], result["traceback"] = repr(error), traceback.format_exc()
                    raise
                finally:
                    if post is not None:
                        post.close(abort=True)
                    if lock is not None:
                        lock.close()
                    result["ended_UTC"] = utc()
                    json_artifact(ctx, attempt / "checkpoint.json", result)
                    json_artifact(ctx, attempt / "receipt.json", result)
    return result
