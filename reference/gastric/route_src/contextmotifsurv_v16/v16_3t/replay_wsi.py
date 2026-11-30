"""On-demand frozen tile/cell feature recovery after bounded token cleanup.

No cell detector/postprocessor, graph builder or old digest writer is invoked.
The original raw table and original digests must already exist. Returned or
restored float32 values are accepted only after exact canonical digest matching.
"""
from pathlib import Path
import fcntl
import gc
import json
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from .replay import (file_hash, configure_process, reconstruct_rgb, forward_saved_rois,
                     canonical_token_digest, numeric_digest, gpu_snapshot, BAD_GPU)
from .setup import json_artifact
from .runtime import Monitor


def replay_tiles(ctx, tile_ids, *, restore_scratch=False, consume=None):
    """Verify requested original tiles and optionally stream or restore tokens.

    ``consume(tile_id, original_frame, tokens, rgb)`` runs only after the old
    reference digest has matched. Returned arrays are per-tile and bounded;
    this function does not fit a dictionary or cache cohort-wide features.
    """
    configure_process()
    ids = list(tile_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("explicit unique tile IDs required")
    cfg_path = ctx.manifest_dir / "inference_config.json"
    cfg = json.loads(cfg_path.read_text())
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES")
    if uuid not in cfg["GPU_UUIDs"] or uuid == BAD_GPU:
        raise ValueError("frozen BR-tested production GPU UUID required")
    tiles = pd.read_parquet(ctx.manifest_dir / "tiles.parquet")
    selected = tiles[tiles.tile_id.isin(ids)].sort_values("tile_ordinal")
    if set(selected.tile_id) != set(ids):
        raise ValueError("tile ID outside this frozen WSI")
    if file_hash(ctx.manifest_dir / "tiles.parquet") != cfg["tiles_sha256"]:
        raise ValueError("frozen tile manifest changed")
    stamp = "replay_" + str(time.time_ns())
    # Completed WSI results are sealed; later feature recovery has its own
    # append-only provenance, never mutating that scientific result subtree.
    out = ctx.provenance_dir / "replay" / ctx.wsi_id / stamp
    temporary = ctx.scratch_dir / "replay_runtime" / stamp
    summary = {"status": "running", "passed": False, "GPU_UUID": uuid, "tile_ids": ids,
               "restore_scratch": restore_scratch, "new_postprocessing": False,
               "old_digests_replaced": False, "tiles": []}
    with ctx.budget.reserve(str(out), 8_000_000):
        with ctx.budget.reserve(str(temporary), 1_000_000_000, category="scratch"):
            out.mkdir(parents=True, exist_ok=False)
            temporary.mkdir(parents=True, exist_ok=True)
            tempfile.tempdir = os.environ["TMPDIR"] = str(temporary)
            with Monitor(ctx, ctx.wsi_id + "/" + stamp):
                lock = (ctx.source_root.parents[1] / "resource_reservations" / (uuid + ".lock")).open("r")
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    summary["preflight_GPU"] = gpu_snapshot(uuid)
                    import torch
                    import openslide
                    import cv2
                    torch.set_num_threads(1)
                    torch.set_num_interop_threads(1)
                    cv2.setNumThreads(1)
                    from ..v16_3p.runtime_identity import require_runtime
                    runtime = require_runtime()
                    assert runtime == cfg["runtime_id"]
                    summary["runtime_id"] = runtime
                    from ..v16_3p.cells import SOURCE, CHECKPOINT, MODEL_HASH
                    assert file_hash(CHECKPOINT) == MODEL_HASH == cfg["checkpoint_sha256"]
                    sys.path.insert(0, str(SOURCE))
                    from cellvit.models.cell_segmentation.cellvit_sam import CellViTSAM
                    cp = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
                    c = cp["config"]
                    assert c["transformations.normalize.mean"] == c["transformations.normalize.std"] == [.5, .5, .5]
                    model = CellViTSAM(model_path=None, num_nuclei_classes=int(c["data.num_nuclei_classes"]),
                                       num_tissue_classes=int(c["data.num_tissue_classes"]), vit_structure=c["model.backbone"])
                    msg = model.load_state_dict(cp["model_state_dict"], strict=True)
                    assert not msg.missing_keys and not msg.unexpected_keys
                    gpu_snapshot(uuid)
                    model.eval().to("cuda")
                    del cp
                    gc.collect()
                    summary["loaded_GPU"] = gpu_snapshot(uuid, require_idle=False)
                    header = json.loads((ctx.manifest_dir / "wsi_header.json").read_text())
                    stat = Path(header["path"]).stat()
                    assert (stat.st_size, stat.st_mtime_ns) == (header["size_bytes"], header["mtime_ns"])
                    with openslide.OpenSlide(header["path"]) as slide:
                        for tile in selected.to_dict("records"):
                            tid = tile["tile_id"]
                            path = ctx.result_dir / "compact/raw" / (tid + ".complete.json")
                            reference = json.loads(path.read_text())
                            assert reference["status"] == "complete" and reference["tile"] == tile
                            assert reference["binding"]["runtime_id"] == runtime
                            assert reference["binding"]["config_sha256"] == file_hash(cfg_path)
                            for name, digest in reference["files"].items():
                                assert file_hash(path.parent / name) == digest
                            frame = pd.read_parquet(path.with_name(tid + ".parquet"))
                            rgb = reconstruct_rgb(slide, tile)
                            assert numeric_digest(rgb) == reference["tile_RGB_digest"], "RGB_replay_mismatch"
                            tokens, token_map, forward = forward_saved_rois(model, rgb, frame)
                            digest = canonical_token_digest(frame, tokens)
                            passed = digest == reference["raw_token_digest"]
                            if not len(frame):
                                passed = passed and numeric_digest(token_map) == reference["token_map_digest"]
                            if not passed:
                                diagnostic = ctx.scratch_dir / "replay_failures" / stamp / (tid + ".npz")
                                with ctx.budget.artifact(diagnostic, 2 * (tokens.nbytes + token_map.nbytes) + 8_000_000,
                                                         category="scratch") as stream:
                                    np.savez_compressed(stream, observed_tokens=tokens, observed_token_map=token_map)
                                raise RuntimeError("token_replay_mismatch; old digest retained")
                            if restore_scratch:
                                dest = ctx.scratch_dir / "raw_tokens" / (tid + ".npy")
                                if dest.exists():
                                    assert canonical_token_digest(frame, np.load(dest, mmap_mode="r")) == digest
                                else:
                                    with ctx.budget.artifact(dest, tokens.nbytes + 8192, category="scratch") as stream:
                                        np.save(stream, tokens, allow_pickle=False)
                                    assert canonical_token_digest(frame, np.load(dest, mmap_mode="r")) == digest
                            if consume is not None:
                                consume(tid, frame, tokens, rgb)
                            summary["tiles"].append({"tile_id": tid, "passed": True, "rows": len(frame),
                                                     "reference_receipt_sha256": file_hash(path),
                                                     "original_token_digest": reference["raw_token_digest"],
                                                     "observed_token_digest": digest, "forward": forward})
                            json_artifact(ctx, out / "checkpoint.json", summary)
                            del tokens, token_map, rgb, frame
                            gc.collect()
                    summary["status"], summary["passed"] = "complete", True
                except BaseException as error:
                    summary["status"], summary["error"] = "failed", repr(error)
                    raise
                finally:
                    json_artifact(ctx, out / "receipt.json", summary)
                    lock.close()
    return summary


def replay_cell(ctx, raw_id, consume):
    """Stream one cell's verified original token, exact full-tile RGB crop and raw row."""
    parts = raw_id.split(":")
    if len(parts) != 3 or parts[0] != ctx.wsi_id:
        raise ValueError("raw_id must identify this frozen WSI")
    def select(tid, frame, tokens, rgb):
        selected = frame[frame.raw_id.eq(raw_id)]
        if len(selected) != 1:
            raise ValueError("raw_id absent/duplicated in immutable original raw table")
        row = selected.iloc[0]
        y0, x0, y1, x1 = map(int, row.bbox_local)
        consume(row, tokens[int(row.token_row)].copy(), np.ascontiguousarray(rgb[y0:y1, x0:x1]))
    return replay_tiles(ctx, [parts[1]], consume=select)
