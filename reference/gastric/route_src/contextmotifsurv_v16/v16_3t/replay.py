"""Exact frozen CellViT feature replay, without detection or postprocessing.

The reference digest is made from the original float32 values, their ordered
raw IDs and saved ROIs. A new forward can verify that reference but never
replace it. The old P/S directories are only opened for reading.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import gc
import hashlib
import json
import os
import struct
import subprocess
import sys
import threading
import time
import traceback
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

NS = "v16_3t_development_cell_graphs_2tb_v1"
OLD_NS = "v16_3p_br_uncolored_opportunity_v1"
BR = "TCGA-BR-7703-01Z-00-DX1"
BAD_GPU = "GPU-9b9d70f0-cf68-eb21-1b20-f97d13b84476"
FIXED_ORDINALS = [0, 214, 429, 644, 859, 1074]
ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = Path("/data01/yixuandai/project/routes/contextmotifsurv_v1_6")


def utc():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(canonical_json(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def numeric_digest(array):
    """Bind dtype, shape, byte order and C-order numerical bytes, not NPZ bytes."""
    a = np.ascontiguousarray(array)
    meta = {"dtype": a.dtype.str, "shape": list(a.shape), "order": "C"}
    header = canonical_json(meta)
    h = hashlib.sha256(struct.pack("<Q", len(header)) + header)
    h.update(memoryview(a.reshape(-1)).cast("B"))
    return {**meta, "sha256": h.hexdigest(), "payload_sha256": hashlib.sha256(a.tobytes()).hexdigest()}


def canonical_token_digest(frame, tokens, ordered_ids=None):
    """Hash original raw IDs, bboxes, saved pooling ROIs and float32 values.

    ``tokens`` retains original token_row indexing. Default order is lexicographic
    raw_id; ordered_ids allows the qualified representatives' frozen node order.
    """
    tokens = np.asarray(tokens)
    if tokens.dtype.str != "<f4" or tokens.ndim != 2 or not np.isfinite(tokens).all():
        raise ValueError("tokens must be finite little-endian float32 [raw, feature]")
    if len(frame) != len(tokens) or not frame.raw_id.is_unique:
        raise ValueError("raw ID and token length/uniqueness mismatch")
    if len(frame):
        indices = frame.token_row.to_numpy(np.int64)
        if not np.array_equal(np.sort(indices), np.arange(len(tokens))):
            raise ValueError("token_row must be a full permutation")
    indexed = frame.set_index("raw_id", drop=False)
    ids = sorted(frame.raw_id.astype(str).tolist()) if ordered_ids is None else list(ordered_ids)
    if len(ids) != len(set(ids)) or not set(ids).issubset(set(indexed.index)):
        raise ValueError("invalid canonical/subset raw ID order")
    selected = indexed.loc[ids] if ids else frame.iloc[:0]
    rows = [int(v) for v in selected.token_row] if ids else []
    values = np.ascontiguousarray(tokens[rows])
    meta = {"schema": "T_canonical_raw_tokens.1", "raw_ids": ids,
            "bbox_local": [[int(v) for v in a] for a in selected.bbox_local] if ids else [],
            "token_grid_bbox": [[int(v) for v in a] for a in selected.token_grid_bbox] if ids else [],
            "shape": list(values.shape), "dtype": "<f4", "order": "C",
            "row_order": "raw_id_lexicographic" if ordered_ids is None else "explicit_frozen_representative_order"}
    header = canonical_json(meta)
    h = hashlib.sha256(struct.pack("<Q", len(header)) + header)
    h.update(values.tobytes())
    return {"schema": meta["schema"], "sha256": h.hexdigest(),
            "metadata_sha256": hashlib.sha256(header).hexdigest(),
            "raw_id_order_sha256": hashlib.sha256(canonical_json(ids)).hexdigest(),
            "payload_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
            "rows": len(ids), "shape": list(values.shape), "dtype": "<f4",
            "byte_order": "little", "array_order": "C", "row_order": meta["row_order"]}


def reconstruct_rgb(slide, tile):
    """Read the *full saved integer tile*, RGB, BILINEAR, then white padding."""
    from PIL import Image
    image = slide.read_region((int(tile["read_x0_level0"]), int(tile["read_y0_level0"])),
                              int(tile["read_level"]),
                              (int(tile["actual_read_width"]), int(tile["actual_read_height"]))).convert("RGB")
    image = image.resize((int(tile["resize_width"]), int(tile["resize_height"])),
                         Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (int(tile["tile_size"]), int(tile["tile_size"])), (255, 255, 255))
    canvas.paste(image, (int(tile["content_offset_x"]), int(tile["content_offset_y"])))
    return np.asarray(canvas)


def compare_bits(expected, observed):
    a, b = np.asarray(expected), np.asarray(observed)
    if a.dtype != b.dtype or a.shape != b.shape:
        return {"equal": False, "expected_shape": list(a.shape), "observed_shape": list(b.shape),
                "expected_dtype": str(a.dtype), "observed_dtype": str(b.dtype)}
    aa, bb = np.ascontiguousarray(a), np.ascontiguousarray(b)
    wrong_bytes = int(np.count_nonzero(aa.view(np.uint8) != bb.view(np.uint8)))
    result = {"equal": wrong_bytes == 0, "bytes": a.nbytes, "mismatching_bytes": wrong_bytes}
    if a.dtype == np.float32:
        mask = aa.view(np.uint32) != bb.view(np.uint32)
        result.update(mismatching_float32_components=int(mask.sum()),
                      mismatching_rows=int(np.any(mask, axis=1).sum()) if mask.ndim == 2 else None,
                      max_absolute_difference=float(np.max(np.abs(aa.astype(np.float64) - bb.astype(np.float64)))) if aa.size else 0.,
                      first_mismatching_indices=np.argwhere(mask)[:16].tolist())
    return result


def forward_saved_rois(model, rgb, frame):
    """Full original forward and original GPU mean, saved ROIs only; no postprocess."""
    import torch
    norm = ((rgb.astype(np.float32) / 255 - .5) / .5).transpose(2, 0, 1)
    tensor = torch.from_numpy(np.ascontiguousarray(norm)).unsqueeze(0).to("cuda")
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        predictions = model(tensor, retrieve_tokens=True)
    token_map = predictions["tokens"][0]
    vectors = np.empty((len(frame), token_map.shape[0]), dtype=np.float32)
    with torch.inference_mode():
        for row in frame.itertuples(index=False):
            r0, c0, r1, c1 = map(int, row.token_grid_bbox)
            if not (0 <= r0 < r1 <= token_map.shape[1] and 0 <= c0 < c1 <= token_map.shape[2]):
                raise ValueError(("invalid saved token ROI", row.raw_id))
            vectors[int(row.token_row)] = token_map[:, r0:r1, c0:c1].mean(dim=(1, 2)).float().cpu().numpy()
    saved_map = token_map.detach().cpu().numpy()
    info = {"shape": list(token_map.shape), "stride": list(token_map.stride()),
            "dtype": str(token_map.dtype), "storage_offset": token_map.storage_offset(),
            "batch": 1, "eval": not model.training, "autocast": "cuda_float16",
            "postprocessing_called": False, "pooling": "saved_ROI.mean(dim=(1,2)).float()"}
    return vectors, saved_map, info


def _paths(data_root):
    root = Path(data_root).resolve()
    if not root.is_relative_to(Path("/data01/yixuandai").resolve()):
        raise ValueError("all new replay artifacts must be below /data01/yixuandai")
    return root / "results" / NS / "replay" / BR


def prepare_br_reference(data_root=DATA_ROOT):
    """Freeze seven small original numerical witnesses, shared by all GPUs.

    Caller must hold its task's shared budget reservation before writing.
    Existing references are verified, never regenerated from replay outputs.
    """
    old = ROOT / "results" / OLD_NS
    manifest = ROOT / "manifests" / OLD_NS
    output = _paths(data_root) / "reference"
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "reference.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        completed = output / "complete.json"
        if completed.exists():
            reference = json.loads(completed.read_text())
            for item in reference["tiles"]:
                for name, digest in item["witness_files"].items():
                    if file_hash(output / item["tile_id"] / name) != digest:
                        raise RuntimeError("reference witness changed")
                if file_hash(old / "raw_tiles" / item["tile_id"] / "complete.json") != item["old_receipt_sha256"]:
                    raise RuntimeError("old tile receipt changed")
            return reference
        cfg = json.loads((manifest / "inference_config.json").read_text())
        ordinals = sorted(set(cfg["first_pair_ordinals"] + FIXED_ORDINALS))
        tiles = pd.read_parquet(manifest / "tiles.parquet")
        tiles = tiles[tiles.tile_ordinal.isin(ordinals)].sort_values("tile_ordinal")
        assert tiles.tile_ordinal.tolist() == ordinals and len(tiles) == 7
        nodes = pd.read_parquet(old / "nodes.parquet", columns=["raw_id", "tile_id"])
        reference = {"schema": "T_BR_feature_replay_reference.1", "created_UTC": utc(),
                     "status": "complete", "wsi_id": BR, "frozen_ordinals": ordinals,
                     "first_pair_ordinals": cfg["first_pair_ordinals"],
                     "first_pair_ids": cfg["first_pair_ids"], "fixed_ordinals": FIXED_ORDINALS,
                     "tiles_manifest_sha256": file_hash(manifest / "tiles.parquet"),
                     "inference_config_sha256": file_hash(manifest / "inference_config.json"),
                     "old_runtime_id": json.loads((manifest / "runtime.json").read_text())["runtime_id"],
                     "wsi_header_sha256": file_hash(manifest / "wsi_header.json"),
                     "representative_order_sha256": hashlib.sha256(canonical_json(nodes.raw_id.tolist())).hexdigest(),
                     "representative_order_source": str(old / "nodes.parquet"),
                     "raw_token_retention": "replay_source_digest_bounded_witnesses", "tiles": []}
        for tile in tiles.to_dict("records"):
            tid = tile["tile_id"]
            source, target = old / "raw_tiles" / tid, output / tid
            target.mkdir(exist_ok=True)
            receipt = json.loads((source / "complete.json").read_text())
            assert receipt["status"] == "complete" and receipt["batch"] == 1
            assert receipt["runtime_id"] == reference["old_runtime_id"]
            for name, digest in receipt["files"].items():
                assert file_hash(source / name) == digest, ("old source changed", tid, name)
            frame = pd.read_parquet(source / "nuclei.parquet")
            representatives = nodes.loc[nodes.tile_id.eq(tid), "raw_id"].tolist()
            with np.load(source / "assets.npz", allow_pickle=False) as a:
                tokens, rgb = a["tokens"], a["rgb"]
                item = {"tile_id": tid, "tile_ordinal": int(tile["tile_ordinal"]), "tile": tile,
                        "old_receipt_sha256": file_hash(source / "complete.json"),
                        "old_GPU_UUID": receipt["GPU_UUID"], "raw_tokens": canonical_token_digest(frame, tokens),
                        "qualified_representatives": canonical_token_digest(frame, tokens, representatives),
                        "qualified_representative_ids": representatives, "rgb": numeric_digest(rgb),
                        "token_map": numeric_digest(a["token_map"]), "rows": len(frame)}
                with (target / "witness.npz.tmp").open("wb") as stream:
                    np.savez_compressed(stream, tokens=tokens, rgb=rgb)
                    stream.flush()
                    os.fsync(stream.fileno())
                (target / "witness.npz.tmp").replace(target / "witness.npz")
            fields = ["raw_id", "token_row", "bbox_local", "token_grid_bbox", "crop_offset", "crop_bytes"]
            records = []
            for row in frame[fields].to_dict("records"):
                records.append({k: ([int(x) for x in v] if isinstance(v, np.ndarray)
                                    else int(v) if isinstance(v, np.integer) else v) for k, v in row.items()})
            write_json(target / "raw_rois.json", records)
            item["witness_files"] = {name: file_hash(target / name) for name in ("witness.npz", "raw_rois.json")}
            write_json(target / "reference.json", item)
            reference["tiles"].append(item)
        reference["raw_rows"] = sum(item["rows"] for item in reference["tiles"])
        write_json(completed, reference)
        return reference
    finally:
        lock.close()


def gpu_snapshot(uuid, *, require_idle=True):
    if uuid == BAD_GPU:
        raise RuntimeError("known_failed_GPU_quarantined")
    xml = subprocess.check_output(["nvidia-smi", "-q", "-x"], text=True, timeout=15)
    doc = ET.fromstring(xml)
    gpu = next((g for g in doc.findall("gpu") if g.findtext("uuid") == uuid), None)
    if gpu is None or gpu.find("processes") is None:
        raise RuntimeError("GPU process visibility unavailable")
    processes = [{"pid": p.findtext("pid"), "name": p.findtext("process_name"), "type": p.findtext("type")}
                 for p in gpu.findall("processes/process_info")]
    others = [p for p in processes if not (p["type"] == "G" and p["name"] == "/usr/lib/xorg/Xorg")
              and not (not require_idle and p["pid"] == str(os.getpid()) and p["name"] == "python")]
    util = gpu.findtext("utilization/gpu_util")
    if others or (require_idle and util != "0 %"):
        raise RuntimeError(("GPU_not_idle", uuid, util, others))
    return {"UTC": utc(), "GPU_UUID": uuid, "name": gpu.findtext("product_name"),
            "driver": doc.findtext("driver_version"), "pci_bus": gpu.findtext("pci/pci_bus_id"),
            "utilization": util, "processes": processes,
            "resident_Xorg_exception": True, "known_bad_GPU_quarantined": BAD_GPU}


class ReplayMonitor:
    """One-second all-thread CPU/RSS accounting within this replay PID."""
    def __init__(self, path):
        import psutil
        self.path, self.proc = Path(path), psutil.Process()
        self.stop = threading.Event()
        self.peak_cpu = self.peak_rss = 0
        self.last = None
        self.samples = 0

    def sample(self):
        wall, cpu = time.monotonic(), sum(self.proc.cpu_times()[:2])
        pct = (cpu - self.last[1]) / (wall - self.last[0]) * 100 if self.last else None
        self.last = wall, cpu
        row = {"UTC": utc(), "pid": os.getpid(), "comm": self.proc.name(),
               "cmdline": self.proc.cmdline(), "affinity": self.proc.cpu_affinity(),
               "CPU_percent_all_threads": pct, "rss_bytes": self.proc.memory_info().rss,
               "cpu_seconds": cpu, "threads": self.proc.num_threads()}
        with self.path.open("a") as stream:
            stream.write(canonical_json(row).decode() + "\n")
        self.samples += 1
        self.peak_cpu = max(self.peak_cpu, pct or 0)
        self.peak_rss = max(self.peak_rss, row["rss_bytes"])
        if row["comm"] != "python" or row["cmdline"] != ["python"] or len(row["affinity"]) != 1 or (pct or 0) > 200:
            write_json(self.path.with_suffix(".violation.json"), row)
            os.kill(os.getpid(), 15)

    def loop(self):
        while not self.stop.wait(1):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        # Avoid an unstable sub-second terminal CPU-rate sample.
        from threadpoolctl import threadpool_info
        write_json(self.path.with_suffix(".summary.json"),
                   {"samples": self.samples, "peak_CPU_percent": self.peak_cpu,
                    "peak_rss_bytes": self.peak_rss, "library_pools": threadpool_info(),
                    "scope": "this replay PID; tool, editor and other agent activities excluded"})


def configure_process():
    if sys.version_info[:3] != (3, 11, 4):
        raise RuntimeError("frozen Python3.11.4 required")
    if Path("/proc/self/comm").read_text().strip() != "python" or Path("/proc/self/cmdline").read_bytes().rstrip(b"\0") != b"python":
        raise RuntimeError("parameter-free python stdin launcher required")
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("one CPU affinity per replay worker required")
    import pyarrow as pa
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=1)


def run_br_replay(data_root=DATA_ROOT, gpu_uuid=None):
    """Run all seven frozen BR witnesses on exactly one reserved production GPU.

    Budget ownership belongs to the caller. Every output stays under the named
    data root. Each invocation has a unique checkpoint; failures are retained.
    """
    limits = configure_process()
    gpu_uuid = gpu_uuid or os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu_uuid.startswith("GPU-") or gpu_uuid != os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("exactly one CUDA_VISIBLE_DEVICES UUID required")
    output = _paths(data_root)
    reference = prepare_br_reference(data_root)
    attempt = output / gpu_uuid / ("attempt_" + str(time.time_ns()))
    attempt.mkdir(parents=True, exist_ok=False)
    result = {"schema": "T_BR_feature_replay.1", "started_UTC": utc(), "status": "running",
              "passed": False, "GPU_UUID": gpu_uuid, "batch": 1, "pid": os.getpid(),
              "reference_manifest_sha256": file_hash(output / "reference/complete.json"),
              "required_ordinals": reference["frozen_ordinals"], "tiles": [],
              "raw_token_retention": "replay_source_digest_bounded_witnesses",
              "new_postprocessing": False, "old_cells_or_graph_modified": False,
              "replay_implementation_sha256": file_hash(Path(__file__)),
              "stop_on_mismatch": True, "production_355_permitted_by_this_receipt": False}
    write_json(attempt / "checkpoint.json", result)
    lock = None
    with ReplayMonitor(attempt / "resources.jsonl"):
        try:
            # Use the shared legacy reservation location so concurrent project
            # workers cannot reserve this physical card under separate namespaces.
            lock_path = ROOT.parents[1] / "resource_reservations" / (gpu_uuid + ".lock")
            if not lock_path.exists():
                raise RuntimeError("existing shared GPU reservation lock required")
            lock = lock_path.open("r")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result["preflight_GPU"] = gpu_snapshot(gpu_uuid)
            write_json(attempt / "checkpoint.json", result)
            import torch
            import openslide
            import cv2
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            cv2.setNumThreads(1)
            from ..v16_3p.runtime_identity import require_runtime
            result["runtime_id"] = require_runtime()
            assert result["runtime_id"] == reference["old_runtime_id"]
            assert torch.__version__ == "2.6.0+cu124" and torch.version.cuda == "12.4"
            from ..v16_3p.cells import SOURCE, CHECKPOINT, MODEL_HASH
            result["checkpoint"] = {"path": str(CHECKPOINT), "sha256": file_hash(CHECKPOINT)}
            assert result["checkpoint"]["sha256"] == MODEL_HASH
            result["runtime_flags"] = {"cudnn_benchmark": torch.backends.cudnn.benchmark,
                                       "cudnn_deterministic": torch.backends.cudnn.deterministic,
                                       "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                                       "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                                       "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
            result["pre_CUDA_GPU"] = gpu_snapshot(gpu_uuid)
            write_json(attempt / "checkpoint.json", result)
            health_start = time.monotonic()
            health = torch.ones((512, 512), dtype=torch.float32, device="cuda")
            for _ in range(150):
                assert (health @ health).sum().item() == 134217728.
                probe = torch.arange(4096, dtype=torch.float32, device="cuda")
                assert (probe * probe).sum(dtype=torch.float64).item() == 22898104320.
                torch.cuda.synchronize()
            del health, probe
            result["GPU_health"] = {"passed": True, "torch_iterations": 150,
                                    "wall_seconds": time.monotonic() - health_start,
                                    "scope": "exact synthetic matmul/sum and float64 integer-square checks"}
            sys.path.insert(0, str(SOURCE))
            from cellvit.models.cell_segmentation.cellvit_sam import CellViTSAM
            cp = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
            config = cp["config"]
            assert config["transformations.normalize.mean"] == [.5, .5, .5]
            assert config["transformations.normalize.std"] == [.5, .5, .5]
            model = CellViTSAM(model_path=None, num_nuclei_classes=int(config["data.num_nuclei_classes"]),
                               num_tissue_classes=int(config["data.num_tissue_classes"]),
                               vit_structure=config["model.backbone"])
            message = model.load_state_dict(cp["model_state_dict"], strict=True)
            assert not message.missing_keys and not message.unexpected_keys and model.patch_size == 16
            model.eval().to("cuda")
            del cp
            gc.collect()
            result["loaded_GPU"] = gpu_snapshot(gpu_uuid, require_idle=False)
            assert any(p["pid"] == str(os.getpid()) and p["name"] == "python" for p in result["loaded_GPU"]["processes"])
            write_json(attempt / "checkpoint.json", result)
            header = json.loads((ROOT / "manifests" / OLD_NS / "wsi_header.json").read_text())
            wsi = Path(header["path"])
            before = wsi.stat()
            assert before.st_size == header["size_bytes"] and before.st_mtime_ns == header["mtime_ns"]
            with openslide.OpenSlide(str(wsi)) as slide:
                assert list(slide.dimensions) == header["dimensions_level0"]
                for item in reference["tiles"]:
                    tid = item["tile_id"]
                    start = time.monotonic()
                    source = ROOT / "results" / OLD_NS / "raw_tiles" / tid
                    frame = pd.read_parquet(source / "nuclei.parquet")
                    rgb = reconstruct_rgb(slide, item["tile"])
                    observed = {"tile_id": tid, "tile_ordinal": item["tile_ordinal"],
                                "old_GPU_UUID": item["old_GPU_UUID"], "rows": len(frame),
                                "status": "running", "replay_GPU_UUID": gpu_uuid}
                    with np.load(source / "assets.npz", allow_pickle=False) as assets:
                        old_rgb, tokens = assets["rgb"], assets["tokens"]
                        observed["RGB_comparison"] = compare_bits(old_rgb, rgb)
                        observed["RGB_digest"] = numeric_digest(rgb)
                        assert canonical_token_digest(frame, tokens) == item["raw_tokens"]
                        assert numeric_digest(old_rgb) == item["rgb"]
                        crops = assets["crops"]
                        crop_failures = []
                        for row in frame.itertuples(index=False):
                            y0, x0, y1, x1 = map(int, row.bbox_local)
                            expected_crop = crops[row.crop_offset:row.crop_offset + row.crop_bytes]
                            if not np.array_equal(expected_crop, rgb[y0:y1, x0:x1].ravel()):
                                crop_failures.append(row.raw_id)
                        observed["RGB_crop_comparison"] = {"cells": len(frame), "failures": crop_failures}
                        if not observed["RGB_comparison"]["equal"] or crop_failures:
                            write_json(attempt / (tid + ".json"), observed)
                            raise RuntimeError("RGB_replay_mismatch")
                        vectors, token_map, details = forward_saved_rois(model, rgb, frame)
                        observed["forward"] = details
                        observed["token_comparison"] = compare_bits(tokens, vectors)
                        observed["raw_token_digest"] = canonical_token_digest(frame, vectors)
                        observed["representative_token_digest"] = canonical_token_digest(frame, vectors, item["qualified_representative_ids"])
                        observed["token_map_comparison"] = compare_bits(assets["token_map"], token_map)
                        observed["token_map_digest"] = numeric_digest(token_map)
                        passed = (observed["token_comparison"]["equal"]
                                  and observed["raw_token_digest"] == item["raw_tokens"]
                                  and observed["representative_token_digest"] == item["qualified_representatives"])
                        if not len(frame):
                            passed = passed and observed["token_map_digest"] == item["token_map"]
                        observed["status"] = "complete" if passed else "token_replay_mismatch"
                        observed["passed"] = passed
                        observed["wall_seconds"] = time.monotonic() - start
                        if not passed:
                            # Only the failed tile's new values are retained; original
                            # witnesses stay immutable and numerical error is not tolerated.
                            with (attempt / (tid + ".mismatch.npz")).open("wb") as stream:
                                np.savez_compressed(stream, observed_tokens=vectors, observed_token_map=token_map)
                    write_json(attempt / (tid + ".json"), observed)
                    result["tiles"].append(observed)
                    write_json(attempt / "checkpoint.json", result)
                    print(json.dumps({"GPU_UUID": gpu_uuid, "tile_id": tid,
                                      "ordinal": item["tile_ordinal"], "replay_passed": passed,
                                      "rows": len(frame), "seconds": observed["wall_seconds"]}), flush=True)
                    if not passed:
                        raise RuntimeError("token_replay_mismatch")
                    del vectors, token_map, tokens, rgb, old_rgb, crops
                    gc.collect()
            after = wsi.stat()
            assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
            result["status"], result["passed"] = "complete", True
            result["raw_rows_verified"] = sum(t["rows"] for t in result["tiles"])
            result["GPU_runtime_coverage"] = {"GPU_UUID": gpu_uuid, "runtime_id": result["runtime_id"],
                                              "tile_ordinals": [t["tile_ordinal"] for t in result["tiles"]]}
            result["this_scope"] = "seven fixed BR tiles on this GPU/runtime only"
        except BaseException as error:
            result["status"] = ("token_replay_mismatch" if "token_replay_mismatch" in str(error)
                                else "RGB_replay_mismatch" if "RGB_replay_mismatch" in str(error)
                                else "replay_environment_or_input_failure")
            result["error"], result["traceback"] = repr(error), traceback.format_exc()
            raise
        finally:
            result["ended_UTC"] = utc()
            write_json(attempt / "checkpoint.json", result)
            write_json(attempt / "receipt.json", result)
            if lock is not None:
                lock.close()
            print(json.dumps({"replay_receipt": str(attempt / "receipt.json"),
                              "status": result["status"], "passed": result["passed"]}), flush=True)
    return result


def verify_digest_fixture():
    """Adversarial numerical/identity tests independent of GPU/model availability."""
    frame = pd.DataFrame({"raw_id": ["b", "a"], "token_row": [0, 1],
                          "bbox_local": [[0, 0, 2, 2], [2, 2, 4, 4]],
                          "token_grid_bbox": [[0, 0, 1, 1], [1, 1, 2, 2]]})
    tokens = np.array([[1., -0., 3.], [4., 5., 6.]], dtype=np.float32)
    digest = canonical_token_digest(frame, tokens)
    assert canonical_token_digest(frame.iloc[::-1], tokens) == digest
    different = tokens.copy()
    different[0, 1] = 0.
    assert not compare_bits(tokens, different)["equal"]
    assert canonical_token_digest(frame, different) != digest
    wrong_roi = frame.copy(deep=True)
    wrong_roi.at[0, "token_grid_bbox"] = [0, 1, 1, 2]
    assert canonical_token_digest(wrong_roi, tokens) != digest
    wrong_id = frame.copy(deep=True)
    wrong_id.at[0, "raw_id"] = "c"
    assert canonical_token_digest(wrong_id, tokens) != digest
    assert canonical_token_digest(frame, tokens, ["a", "b"]) != canonical_token_digest(frame, tokens, ["b", "a"])
    for invalid in (tokens.astype(np.float16), tokens.astype(">f4")):
        try:
            canonical_token_digest(frame, invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("lossy/wrong byte-order dtype accepted")
    return {"passed": True, "cases": ["row_permutation", "signed_zero_bits", "wrong_ROI", "wrong_ID",
                                       "representative_order", "float16_rejected", "big_endian_rejected"]}
