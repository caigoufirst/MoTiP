"""Independent P oracles. No production geometry/counting function is reused.

The input readers below read the frozen packed D, parent Parquet, and O support
arrays directly. They never open a WSI or any SQLite database.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import os
import time
from fractions import Fraction

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
RUN_ID = "v16_3p_br_uncolored_opportunity_v1"
OUT = ROOT / "results" / RUN_ID / "verification"
WSI = "TCGA-BR-7703-01Z-00-DX1"


def save(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    def encode(x):
        if isinstance(x, Path): return str(x)
        if hasattr(x, "item"): return x.item()
        if hasattr(x, "tolist"): return x.tolist()
        raise TypeError(type(x).__name__)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=encode,
                              allow_nan=False) + "\n")
    tmp.replace(path)
    return value


class IndependentD:
    """Direct bit indexing, independent of ParentSupport and the P atom reader."""
    def __init__(self):
        tasks = pd.read_csv(ROOT / "manifests/v16_3o_fixed_baseline_motif_catalogue_v1/tasks_3.tsv", sep="\t")
        self.task = tasks.loc[tasks.wsi_id.eq(WSI)].iloc[0].to_dict()
        self.acquisition = Path(self.task["acquisition_dir"])
        self.meta = json.loads((self.acquisition / "support_raster.json").read_text())
        assert self.meta["bitorder"] == "little"
        assert self.meta["pixel_size_um"] == [0.5, 0.5]
        self.bits = np.load(self.acquisition / "effective_core_support_global_0p5um.packbits.npy", mmap_mode="r")
        self.h, self.w = self.meta["unpacked_shape"]
        self.ox, self.oy = [int(2*x) for x in self.meta["origin_um"]]
        assert all(int(2*x) == 2*x for x in self.meta["origin_um"])
        self.mapping = pd.read_parquet(self.task["parent_patch_mapping"])
        self.parent = {(int(r.global_grid_row), int(r.global_grid_column)): int(r.region_id)
                       for r in self.mapping.itertuples(index=False)}
        self.directory = Path(self.task["o_output_dir"])
        self.support = self.directory / "support"
        self.factor = json.loads((self.support / "factorization.json").read_text())
        self.atoms = pd.read_parquet(self.support / "atoms.parquet").set_index("atom_id", drop=False)
        self.atom_keys = {(int(r.region_id), int(r.cell_i), int(r.cell_j)): int(r.atom_id)
                          for r in self.atoms.itertuples(index=False)}
        self.offsets = np.load(self.support / "atom_locus_offsets.npy", mmap_mode="r")
        self.locus_ids = np.memmap(self.support / "atom_loci.i64", dtype=np.int64, mode="r")
        self.locus_types = np.load(self.support / "locus_type_numeric.npy", mmap_mode="r")
        self.types = pd.read_parquet(self.directory / "compact/types.parquet").set_index("type_numeric")

    def grid(self, x, y):
        x, y = int(x)-self.ox, int(y)-self.oy
        if x < 0 or y < 0 or x >= self.w or y >= self.h: return False
        return bool((int(self.bits[y, x // 8]) >> (x % 8)) & 1)

    def vector_grid(self, x, y):
        x = np.asarray(x, dtype=np.int64)-self.ox
        y = np.asarray(y, dtype=np.int64)-self.oy
        ok = (x >= 0) & (y >= 0) & (x < self.w) & (y < self.h)
        out = np.zeros(x.shape, dtype=bool)
        out[ok] = ((self.bits[y[ok], x[ok] // 8] >> (x[ok] % 8)) & 1) != 0
        return out

    def point(self, x_um, y_um):
        return self.grid(math.floor(2*x_um), math.floor(2*y_um))

    def atom(self, x_um, y_um):
        x, y = math.floor(2*x_um), math.floor(2*y_um)
        if not self.grid(x, y): return -1, "invalid_support"
        parent = self.parent.get(((y-self.oy)//224, (x-self.ox)//224))
        i = (x-self.factor["base_x"])//448
        j = (y-self.factor["base_y"])//448
        atom = self.atom_keys.get((parent, i, j))
        if atom is None or not bool(self.atoms.loc[atom, "input_complete"]):
            return -1, "input_unknown"
        return atom, "complete"

    def members(self, atom):
        return self.locus_ids[self.offsets[atom]:self.offsets[atom+1]]

    def host(self, atom, selected_type_numerics):
        members = self.members(atom)
        chosen = [int(v) for v in members if int(self.locus_types[v]) in selected_type_numerics]
        if not chosen: return "none", None
        if len(chosen) == 1: return "single", chosen[0]
        types = {int(self.locus_types[v]) for v in chosen}
        return ("same_type_multi" if len(types) == 1 else "cross_type_multi"), None


def segment_slow_oracle(a, b, point_grid):
    """Independent rectangle clipping against every touched grid square.

    For fixture-sized segments we inspect bounding-box cells, clip each cell to
    parameter t, and classify only positive-length intersections by the midpoint
    floor rule. This algorithm does not use the producer's grid-boundary splitter.
    """
    x0, y0 = map(lambda x: Fraction(float(x))*2, a)
    x1, y1 = map(lambda x: Fraction(float(x))*2, b)
    endpoints = point_grid(math.floor(x0), math.floor(y0)) and point_grid(math.floor(x1), math.floor(y1))
    dx, dy = x1-x0, y1-y0
    intervals = []
    for y in range(math.floor(min(y0,y1)), math.floor(max(y0,y1))+1):
        # First clip to this horizontal strip. The subsequent exact rectangle
        # clips therefore visit only cells this segment can actually reach.
        if dy:
            ta,tb=(y-y0)/dy,(y+1-y0)/dy
            ya,yb=max(Fraction(0),min(ta,tb)),min(Fraction(1),max(ta,tb))
            if yb<=ya:continue
            strip_x0,strip_x1=x0+ya*dx,x0+yb*dx
        else:strip_x0,strip_x1=x0,x1
        for x in range(math.floor(min(strip_x0,strip_x1)), math.floor(max(strip_x0,strip_x1))+1):
            lo, hi = Fraction(0), Fraction(1)
            for p, d, lower in ((x0, dx, x), (y0, dy, y)):
                if d == 0:
                    if not lower <= p < lower+1: hi = Fraction(-1); break
                else:
                    aa, bb = (lower-p)/d, (lower+1-p)/d
                    lo, hi = max(lo,min(aa,bb)), min(hi,max(aa,bb))
            if hi > lo:
                tm = (hi+lo)/2
                if (math.floor(x0+tm*dx), math.floor(y0+tm*dy)) == (x,y):
                    intervals.append((lo,hi,x,y,bool(point_grid(x,y))))
    intervals.sort()
    return bool(endpoints and all(v[4] for v in intervals)), intervals


def exhaustive_opportunities(n, edges):
    edge_set = {tuple(sorted(map(int,e))) for e in edges}
    found = set()
    for size in (2,3):
        for vertices in combinations(range(n),size):
            e = sum((a,b) in edge_set for a,b in combinations(vertices,2))
            if size == 2 and e == 1: found.add(("dyad",vertices))
            elif size == 3 and e == 2: found.add(("open_path",vertices))
            elif size == 3 and e == 3: found.add(("triangle",vertices))
    return found


def coverage_of_D(rectangles_um, support=None):
    """Prove complete *pixel-square* D coverage by true readbox rectangles.

    A sweep over real y boundaries merges x intervals. Every D square touching
    each positive-height slab must be fully covered in x. White padding is absent
    from rectangles_um. Storage stays packed plus a bounded byte chunk.
    """
    support = support or IndependentD()
    rectangles = np.asarray(rectangles_um,float)*2
    assert rectangles.ndim == 2 and rectangles.shape[1] == 4
    assert np.all(rectangles[:,2:] > rectangles[:,:2])
    boundaries = sorted(set([float(support.oy),float(support.oy+support.h)] +
                            rectangles[:,1].tolist()+rectangles[:,3].tolist()))
    failure_slabs, tested_slabs = [], 0
    for ya,yb in zip(boundaries,boundaries[1:]):
        if yb <= support.oy or ya >= support.oy+support.h or ya == yb: continue
        middle = (ya+yb)/2
        active = rectangles[(rectangles[:,1] <= middle)&(rectangles[:,3] > middle)]
        merged = []
        for xa,xb in sorted((r[0],r[2]) for r in active):
            if merged and xa <= merged[-1][1]: merged[-1][1] = max(xb,merged[-1][1])
            else: merged.append([xa,xb])
        covered = np.zeros(support.w,bool)
        for xa,xb in merged:
            left = max(0,math.ceil(xa)-support.ox)
            right = min(support.w,math.floor(xb)-support.ox)
            if right > left: covered[left:right] = True
        yy0=max(0,math.floor(ya)-support.oy)
        yy1=min(support.h,math.ceil(yb)-support.oy)
        bad=0; first=None
        for start in range(yy0,yy1,128):
            unpacked=np.unpackbits(support.bits[start:min(start+128,yy1)],axis=1,bitorder="little")[:,:support.w]
            misses=(unpacked != 0)&(~covered)[None,:]
            bad+=int(np.count_nonzero(misses))
            if first is None and misses.any():
                iy,ix=np.argwhere(misses)[0]
                first=[int(ix+support.ox),int(start+iy+support.oy)]
        tested_slabs+=1
        if bad: failure_slabs.append({"y_interval_px":[ya,yb],"uncovered_D_square_incidents":bad,"first":first})
    total = int(sum(np.unpackbits(support.bits[y:y+128],axis=1,bitorder="little")[:,:support.w].sum()
                    for y in range(0,support.h,128)))
    result={"passed":not failure_slabs,"method":"exact readbox union sweep; whole 0.5um D squares; padding excluded",
            "D_pixels":total,"expected_D_pixels":150743585,"rectangles":len(rectangles),
            "positive_height_slabs":tested_slabs,"failures":failure_slabs}
    result["passed"] &= total == 150743585
    return result


def verify_coverage():
    directory=ROOT/"manifests"/RUN_ID
    header=json.loads((directory/"wsi_header.json").read_text())
    tiles=pd.read_parquet(directory/"tiles.parquet")
    all_tiles=pd.read_parquet(directory/"tile_grid_all.parquet")
    s=IndependentD();mx,my=header["mpp_x"],header["mpp_y"]
    width,height=header["dimensions_level0"]
    assert len(all_tiles)==math.ceil(math.ceil(width*mx/.25)/960)*math.ceil(math.ceil(height*my/.25)/960)
    assert all_tiles.tile_id.is_unique and tiles.tile_id.is_unique
    chosen=[]
    for tile in all_tiles.itertuples(index=False):
        x,y=tile.column_index*960,tile.row_index*960
        vw,vh=min(1024,math.ceil(width*mx/.25)-x),min(1024,math.ceil(height*my/.25)-y)
        rx,ry=round(x*.25/mx),round(y*.25/my)
        rw,rh=min(max(1,round(vw*.25/mx)),width-rx),min(max(1,round(vh*.25/my)),height-ry)
        assert (tile.read_x0_level0,tile.read_y0_level0,tile.actual_read_width,tile.actual_read_height)==(rx,ry,rw,rh)
        assert (tile.resize_width,tile.resize_height)==(vw,vh)
        assert tile.actual_x0_um==rx*mx and tile.actual_x1_um==(rx+rw)*mx
        assert tile.actual_y0_um==ry*my and tile.actual_y1_um==(ry+rh)*my
        assert tile.scale_x_um==mx*rw/vw and tile.scale_y_um==my*rh/vh
        assert (tile.pad_left,tile.pad_top,tile.pad_right,tile.pad_bottom)==(0,0,1024-vw,1024-vh)
        xa=max(0,math.floor(rx*mx*2)-s.ox);xb=min(s.w,math.ceil((rx+rw)*mx*2)-s.ox)
        ya=max(0,math.floor(ry*my*2)-s.oy);yb=min(s.h,math.ceil((ry+rh)*my*2)-s.oy)
        count=0
        if xa<xb and ya<yb:
            bits=np.unpackbits(s.bits[ya:yb,xa//8:(xb+7)//8],axis=1,bitorder="little")
            count=int(bits[:,xa%8:xa%8+xb-xa].sum())
        assert count==tile.actual_intersection_D_pixels and bool(count)==tile.selected
        if count:chosen.append(tile.tile_id)
    assert chosen==tiles.tile_id.tolist()
    rectangles=tiles[["actual_x0_um","actual_y0_um","actual_x1_um","actual_y1_um"]].to_numpy(float)
    result=coverage_of_D(rectangles,s)
    result.update({"whole_canonical_grid_reenumerated":len(all_tiles),"selected_tiles":len(tiles),
                   "all_readboxes_affine_resize_padding_verified":True,"WSI_opened":False,
                   "header_provenance":"P saved BR header only; no new header read",
                   "tile_grid_origin":[0,0],"stride_target_px":960,"nominal_mpp":.25})
    assert result["passed"]
    return save("coverage.json",result)


def verify_devicegeometry():
    """Device assignment is permitted to add only gpu_slot, no geometry change."""
    manifest=ROOT/"manifests"/RUN_ID
    cfg=json.loads((manifest/"inference_config.json").read_text())
    tiles=pd.read_parquet(manifest/"tiles.parquet")
    original=pd.read_parquet(manifest/"tile_grid_all.parquet")
    original=original[original.selected].reset_index(drop=True)
    original["tile_ordinal"]=np.arange(len(original))
    assert set(tiles.columns)==set(original.columns)|{"gpu_slot"}
    pd.testing.assert_frame_equal(tiles[original.columns],original,check_dtype=True)
    assert 1<=len(cfg["GPU_UUIDs"])<=4 and len(set(cfg["GPU_UUIDs"]))==len(cfg["GPU_UUIDs"])
    expected=tiles.tile_ordinal.to_numpy()%len(cfg["GPU_UUIDs"])
    expected[tiles.tile_ordinal.isin(cfg["first_pair_ordinals"])] = 0
    assert np.array_equal(expected,tiles.gpu_slot)
    assert hashlib.sha256((manifest/"tiles.parquet").read_bytes()).hexdigest()==cfg["tiles_sha256"]
    assert hashlib.sha256((manifest/"selections/selection_manifests.jsonl").read_bytes()).hexdigest()==cfg["selection_manifests_sha256"]
    assert cfg["selection_manifests_sha256"]=="b1518cc03507e4d432df7e6396398aa214567be96cd70072cfd893ae5557fcb8"
    return save("devicegeometry.json",{"passed":True,"tiles":len(tiles),"geometry_unchanged_all_fields_exact":True,
        "device_count":len(cfg["GPU_UUIDs"]),"device_UUIDs":cfg["GPU_UUIDs"],
        "slot_assignment_only_new_field":True,"frozen_original_selections_unchanged":True,
        "first_pair_ids":cfg["first_pair_ids"],"inference_config_sha256":hashlib.sha256((manifest/"inference_config.json").read_bytes()).hexdigest(),
        "GPU_initialized_by_verifier":False,"WSI_read_by_verifier":False})


def token_mean_error_envelope(block):
    """Independent mean and forward rounding bound for the frozen CUDA mean.

    For n inputs, arbitrary summation order has at most n-1 additions per
    term, followed by rounded reciprocal and multiplication. gamma_(n+1)
    times mean(abs(x)) bounds float32 arithmetic, even under cancellation.
    Include the float64 reference error, float32 underflow/FTZ allowance,
    and (when applicable) one float16 output rounding. No observed residual
    enters this bound. Production extraction and saved values are unchanged.
    """
    assert block.dtype in (np.float16, np.float32) and block.ndim == 3
    values = block.astype(np.float64)
    assert np.isfinite(values).all()
    n = block.shape[1] * block.shape[2]
    assert n > 0
    k = n + 1
    u32 = np.finfo(np.float32).eps / 2
    u64 = np.finfo(np.float64).eps / 2
    assert k * u32 < 1
    gamma32 = k * u32 / (1 - k * u32)
    gamma64 = k * u64 / (1 - k * u64)
    reference = values.mean(axis=(1, 2))
    absolute_mean = np.abs(values).mean(axis=(1, 2))
    upper_abs = np.nextafter(absolute_mean / (1 - gamma64), np.inf)
    bound = (gamma32 + gamma64) * upper_abs
    # A flushed subnormal contributes at most tiny per arithmetic step;
    # retain all components, including zeros, without data-dependent filtering.
    bound += (2 * n + 3) * np.finfo(np.float32).tiny
    if block.dtype == np.float16:
        u16 = np.finfo(np.float16).eps / 2
        half_subnormal = float(np.nextafter(np.float16(0), np.float16(1))) / 2
        bound += u16 * (np.abs(reference) + bound) + half_subnormal
    return reference, np.nextafter(bound, np.inf)


def check_raw_tile(directory, s):
    t=json.loads((directory/"tile.json").read_text())
    receipt=json.loads((directory/"complete.json").read_text())
    frame=pd.read_parquet(directory/"nuclei.parquet")
    assert len(frame)==receipt["rows"]
    data=np.load(directory/"assets.npz",allow_pickle=False)
    inst,rgb,padding=data["instance_map"],data["rgb"],data["padding_mask"]
    assert inst.shape==(1024,1024) and inst.dtype==np.int32
    assert rgb.shape==(1024,1024,3) and rgb.dtype==np.uint8
    expected_padding=np.ones((1024,1024),bool)
    ox,oy=int(t["content_offset_x"]),int(t["content_offset_y"])
    expected_padding[oy:oy+t["resize_height"],ox:ox+t["resize_width"]]=False
    assert np.array_equal(padding,expected_padding)
    assert (rgb[padding]==255).all()
    tokens=data["tokens"];token_map=data["token_map"]
    assert tokens.dtype==np.float32 and np.isfinite(tokens).all()
    assert len(tokens)==len(frame)
    returned_ids=set(frame.local_instance_id) if len(frame) else set()
    map_ids=set(np.unique(inst))-{0}
    instance_sizes=np.bincount(inst.ravel())
    assert returned_ids<=map_ids
    omitted=sorted(map_ids-returned_ids)
    if omitted:
        import cv2
        cv2.setNumThreads(1)
        for local_id in omitted:
            mask=(inst==local_id).astype(np.uint8)
            first=np.squeeze(cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)[0][0])
            assert first.ndim!=2 or first.shape[0]<3
    if not len(frame):
        return {"tile_id":t["tile_id"],"raw_count":0,"postprocessor_map_only_IDs":omitted}
    assert frame.raw_id.is_unique and frame.local_instance_id.is_unique
    mo=co=0;token_maxdiff=0.;dcount=0
    masks,crops=data["masks"],data["crops"]
    from shapely.geometry import Polygon
    from shapely import wkb
    for i,row in enumerate(frame.itertuples(index=False)):
        assert row.raw_id==f'{WSI}:{t["tile_id"]}:n{row.local_instance_id:06d}'
        y0,x0,y1,x1=map(int,row.bbox_local)
        assert 0<=y0<y1<=1024 and 0<=x0<x1<=1024
        exact=(inst[y0:y1,x0:x1]==row.local_instance_id)
        assert exact.any() and exact.sum()==row.raw_mask_pixels
        assert instance_sizes[row.local_instance_id]==row.raw_mask_pixels
        yy_pixels,xx_pixels=np.nonzero(exact)
        assert np.allclose([xx_pixels.mean()+x0,yy_pixels.mean()+y0],row.centroid_local,rtol=0,atol=1e-12)
        assert (xx_pixels.min(),xx_pixels.max()+1,yy_pixels.min(),yy_pixels.max()+1)==(0,x1-x0,0,y1-y0)
        assert row.mask_offset==mo and row.crop_offset==co and row.token_row==i
        stored=np.unpackbits(masks[mo:mo+row.mask_bytes],bitorder="little")[:exact.size].reshape(exact.shape)
        assert np.array_equal(stored,exact)
        assert row.mask_bytes==math.ceil(exact.size/8)
        crop=crops[co:co+row.crop_bytes].reshape(y1-y0,x1-x0,3)
        assert np.array_equal(crop,rgb[y0:y1,x0:x1])
        assert row.crop_bytes==exact.size*3
        tr0,tc0,tr1,tc1=y0//16,x0//16,math.ceil(y1/16),math.ceil(x1/16)
        assert list(row.token_grid_bbox)==[tr0,tc0,tr1,tc1]
        # Compare with an independent high-precision mean and a bound derived
        # from reduction length, input magnitudes and arithmetic precision.
        # One ULP of the result is not a valid bound under cancellation.
        reference,bound=token_mean_error_envelope(token_map[:,tr0:tr1,tc0:tc1])
        diff=float(np.max(np.abs(reference-tokens[i])))
        assert np.all(np.abs(reference-tokens[i])<=bound),(row.raw_id,diff)
        token_maxdiff=max(token_maxdiff,diff)
        ux,uy=row.centroid_local
        xx=t["mpp_x"]*(t["read_x0_level0"]+(ux-ox+.5)*t["actual_read_width"]/t["resize_width"])
        yy=t["mpp_y"]*(t["read_y0_level0"]+(uy-oy+.5)*t["actual_read_height"]/t["resize_height"])
        assert math.isclose(row.x_um,xx,rel_tol=0,abs_tol=1e-10) and math.isclose(row.y_um,yy,rel_tol=0,abs_tol=1e-10)
        local=np.array(json.loads(row.contour_local_json),float)
        expected=np.column_stack([t["mpp_x"]*(t["read_x0_level0"]+(local[:,0]-ox+.5)*t["actual_read_width"]/t["resize_width"]),
                                  t["mpp_y"]*(t["read_y0_level0"]+(local[:,1]-oy+.5)*t["actual_read_height"]/t["resize_height"])])
        assert np.allclose(expected,json.loads(row.contour_global_json),rtol=0,atol=1e-10)
        bbox=[t["mpp_x"]*(t["read_x0_level0"]+(x0-ox)*t["actual_read_width"]/t["resize_width"]),
              t["mpp_y"]*(t["read_y0_level0"]+(y0-oy)*t["actual_read_height"]/t["resize_height"]),
              t["mpp_x"]*(t["read_x0_level0"]+(x1-ox)*t["actual_read_width"]/t["resize_width"]),
              t["mpp_y"]*(t["read_y0_level0"]+(y1-oy)*t["actual_read_height"]/t["resize_height"])]
        assert np.allclose(bbox,row.bbox_global_um,rtol=0,atol=1e-10)
        polygon=Polygon(json.loads(row.contour_global_json));repair=not polygon.is_valid
        if repair:polygon=polygon.buffer(0)
        assert not polygon.is_empty and polygon.area>0
        assert polygon.equals_exact(wkb.loads(bytes(row.contour_wkb)),0)
        assert polygon.area==row.contour_area_um2 and repair==row.contour_repaired
        atom,status=s.atom(row.x_um,row.y_um)
        assert row.atom_id==atom and row.in_D==(status=="complete")
        dcount+=int(row.in_D)
        assert row.raw_type in range(6) and 0<=row.type_prob<=1
        assert row.type_prob_semantics in ("instance_type_pixel_vote_fraction", "instance_type_pixel_vote_count_divided_by_mask_count_plus_1e-6")
        mo+=row.mask_bytes;co+=row.crop_bytes
    assert mo==len(masks) and co==len(crops) and dcount==receipt["D_raw"]
    return {"tile_id":t["tile_id"],"raw_count":len(frame),"D_raw":dcount,
            "postprocessor_map_only_IDs":omitted,
            "token_numpy_mean_max_abs_difference":token_maxdiff,"token_comparison":"gamma_(n+1)_float32_mean_abs_plus_float64_reference_underflow_and_native_output_rounding_v1",
            "masks_crops_IDs_affines_polygons_all_exact":True}


def verify_first_pair():
    from .runtime_identity import require_runtime
    runtime_id=require_runtime()
    config_path=ROOT/"manifests"/RUN_ID/"inference_config.json"
    cfg=json.loads(config_path.read_text())
    config_hash=hashlib.sha256(config_path.read_bytes()).hexdigest()
    tiles=pd.read_parquet(ROOT/"manifests"/RUN_ID/"tiles.parquet")
    selected=tiles[tiles.tile_ordinal.isin(cfg["first_pair_ordinals"])]
    assert len(selected)==2 and int(selected.iloc[0].tile_ordinal)==0
    assert abs(int(selected.iloc[0].row_index-selected.iloc[1].row_index))+abs(int(selected.iloc[0].column_index-selected.iloc[1].column_index))==1
    assert selected.tile_id.tolist()==cfg["first_pair_ids"]
    assert hashlib.sha256((ROOT/"manifests"/RUN_ID/"tiles.parquet").read_bytes()).hexdigest()==cfg["tiles_sha256"]
    s=IndependentD();checks=[];frames=[];tile_bindings=[]
    for tile in selected.itertuples(index=False):
        directory=ROOT/"results"/RUN_ID/"raw_tiles"/tile.tile_id
        complete_path=directory/"complete.json"
        receipt=json.loads(complete_path.read_text())
        assert receipt["config_sha256"]==config_hash and receipt["GPU_UUID"]==cfg["GPU_UUIDs"][0]
        assert receipt["status"]=="complete" and receipt["batch"]==1
        assert receipt.get("runtime_id")==runtime_id
        assert receipt["tile_id"]==tile.tile_id and receipt["ordinal"]==tile.tile_ordinal
        assert set(receipt["files"])=={"assets.npz","nuclei.parquet","tile.json"}
        for name,digest in receipt["files"].items():
            h=hashlib.sha256()
            with (directory/name).open("rb") as f:
                for chunk in iter(lambda:f.read(8<<20),b""):h.update(chunk)
            assert h.hexdigest()==digest
        actual_tile=json.loads((directory/"tile.json").read_text())
        assert actual_tile==dict(tile._asdict())
        tile_bindings.append({"tile_id":tile.tile_id,"tile_ordinal":int(tile.tile_ordinal),
                              "complete_sha256":hashlib.sha256(complete_path.read_bytes()).hexdigest(),
                              "files_sha256":receipt["files"]})
        checks.append(check_raw_tile(directory,s));frames.append(pd.read_parquet(directory/"nuclei.parquet"))
    raw=pd.concat(frames,ignore_index=True);raw=raw[raw.in_D].sort_values("raw_id").reset_index(drop=True)
    candidates,polygons=independent_dedup_candidates(raw)
    mapping,rejected,joined=replay_dedup(raw,candidates,polygons)
    return save("first_pair_pass.json",{"passed":True,"status":"complete","tiles":checks,"runtime_id":runtime_id,
         "inference_config_sha256":config_hash,
         "first_pair_ids":selected.tile_id.tolist(),
         "first_pair_ordinals":selected.tile_ordinal.astype(int).tolist(),"tile_receipt_bindings":tile_bindings,
         "independent_D_candidates":len(candidates),"matching_pairs":sum(r[4] or r[5] for r in candidates),
         "dedup_joined":len(joined),"rejected_same_tile_component_conflicts":len(rejected),
         "representatives":len(set(mapping.values())),"full_slide_complete":False,
         "WSI_reads":0,"SQLite_opens":0})


def verify_raw():
    from .runtime_identity import require_runtime
    runtime_id=require_runtime()
    tiles=pd.read_parquet(ROOT/"manifests"/RUN_ID/"tiles.parquet");s=IndependentD();checks=[]
    config_path=ROOT/"manifests"/RUN_ID/"inference_config.json"
    cfg=json.loads(config_path.read_text());config_hash=hashlib.sha256(config_path.read_bytes()).hexdigest()
    bindings=[]
    for tile in tiles.itertuples(index=False):
        directory=ROOT/"results"/RUN_ID/"raw_tiles"/tile.tile_id
        rec=json.loads((directory/"complete.json").read_text())
        assert rec.get("runtime_id")==runtime_id
        assert rec["status"]=="complete" and rec["config_sha256"]==config_hash
        assert rec["ordinal"]==tile.tile_ordinal and rec["tile_id"]==tile.tile_id
        assert rec["GPU_UUID"]==cfg["GPU_UUIDs"][tile.gpu_slot] and rec["batch"]==1
        assert set(rec["files"])=={"assets.npz","nuclei.parquet","tile.json"}
        assert json.loads((directory/"tile.json").read_text())==dict(tile._asdict())
        for name,digest in rec["files"].items():
            h=hashlib.sha256()
            with (directory/name).open("rb") as stream:
                for block in iter(lambda:stream.read(8<<20),b""):h.update(block)
            assert h.hexdigest()==digest
        bindings.append({"tile_id":tile.tile_id,"complete_sha256":hashlib.sha256((directory/"complete.json").read_bytes()).hexdigest()})
        checks.append(check_raw_tile(ROOT/"results"/RUN_ID/"raw_tiles"/tile.tile_id,s))
        if len(checks)%25==0:print(json.dumps({"independent_raw_tiles":len(checks),"total":len(tiles)}),flush=True)
    return save("raw.json",{"passed":True,"runtime_id":runtime_id,"tiles":len(checks),"raw_count":sum(x["raw_count"] for x in checks),
              "D_raw":sum(x.get("D_raw",0) for x in checks),"tile_checks":checks,"tile_bindings":bindings,"no_WSI_reads":True})


def verify_dedup():
    base=ROOT/"results"/RUN_ID
    tiles=pd.read_parquet(ROOT/"manifests"/RUN_ID/"tiles.parquet")
    frames=[]
    columns=["raw_id","tile_id","x_um","y_um","in_D","raw_type","type_prob","contour_wkb"]
    for t in tiles.itertuples(index=False):
        path=base/"raw_tiles"/t.tile_id/"nuclei.parquet"
        if pq.ParquetFile(path).metadata.num_rows:frames.append(pd.read_parquet(path,columns=columns))
    allraw=pd.concat(frames,ignore_index=True).sort_values("raw_id").reset_index(drop=True)
    assert allraw.raw_id.is_unique
    s=IndependentD()
    assert np.array_equal(s.vector_grid(np.floor(allraw.x_um.to_numpy()*2),np.floor(allraw.y_um.to_numpy()*2)),allraw.in_D)
    raw=allraw[allraw.in_D].reset_index(drop=True)
    candidate_rows,polygons=independent_dedup_candidates(raw)
    actual=pd.read_parquet(base/"dedup/candidate_edges.parquet")
    assert len(candidate_rows)==len(actual)
    for observed,expected in zip(actual.itertuples(index=False),candidate_rows):
        a,b,distance,iou,cm,im=expected
        assert (observed.a,observed.b)==(a,b)
        assert observed.raw_id_a==raw.iloc[a].raw_id and observed.raw_id_b==raw.iloc[b].raw_id
        assert observed.distance_um==distance and observed.contour_iou==iou
        assert (observed.centroid_match,observed.iou_match,observed.matching)==(cm,im,cm or im)
    mapping,rejected,joined=replay_dedup(raw,candidate_rows,polygons)
    output=pd.read_parquet(base/"dedup/raw_to_representative.parquet")
    assert output.raw_id.is_unique and len(output)==len(allraw)
    assert set(output.raw_id)==set(allraw.raw_id)
    source_mapping=allraw.set_index("raw_id").loc[output.raw_id]
    assert np.array_equal(output.tile_id,source_mapping.tile_id)
    assert np.array_equal(output.in_D,source_mapping.in_D)
    inside=output[output.in_D];outside=output[~output.in_D]
    assert dict(zip(inside.raw_id,inside.representative_raw_id))==mapping
    assert outside.representative_raw_id.isna().all() and (~outside.is_representative).all()
    assert outside.dedup_status.eq("D_outside_not_in_competition").all()
    assert set(zip(actual.loc[actual.decision.eq("merged"),"raw_id_a"],actual.loc[actual.decision.eq("merged"),"raw_id_b"]))==set(joined)
    assert set(zip(actual.loc[actual.decision.eq("reject_edge_same_tile_component_conflict"),"raw_id_a"],actual.loc[actual.decision.eq("reject_edge_same_tile_component_conflict"),"raw_id_b"]))==set(rejected)
    representatives=pd.read_parquet(base/"dedup/representatives.parquet")
    assert representatives.raw_id.is_unique
    assert set(representatives.raw_id)==set(mapping.values())
    assert representatives.representative_raw_id.eq(representatives.raw_id).all()
    assert representatives.is_representative.all() and representatives.in_D.all()
    # Read each original raw shard in turn to verify *all* saved representative
    # fields (including RGB/mask/token offsets), without keeping all asset fields
    # for all raw nuclei resident simultaneously.
    exact_raw_columns=None; representative_rows_checked=0
    for tile in tiles.itertuples(index=False):
        original=pd.read_parquet(base/"raw_tiles"/tile.tile_id/"nuclei.parquet")
        if not len(original):continue
        if exact_raw_columns is None:exact_raw_columns=original.columns.tolist()
        assert original.columns.tolist()==exact_raw_columns
        wanted=representatives[representatives.tile_id.eq(tile.tile_id)]
        if not len(wanted):continue
        reference=original.set_index("raw_id",drop=False).loc[wanted.raw_id,exact_raw_columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(wanted[exact_raw_columns].reset_index(drop=True),reference,check_dtype=True,check_exact=True)
        representative_rows_checked+=len(wanted)
    assert representative_rows_checked==len(representatives)
    components=pd.read_parquet(base/"dedup/components.parquet")
    assert components.representative_raw_id.is_unique
    component_members=[]; raw_by_id=raw.set_index("raw_id")
    for row in components.itertuples(index=False):
        assert len(row.members)==row.component_size==len(set(row.tile_ids))
        assert all(mapping[v]==row.representative_raw_id for v in row.members)
        assert list(row.tile_ids)==raw_by_id.loc[list(row.members),"tile_id"].tolist()
        component_members.extend(row.members)
    assert len(component_members)==len(set(component_members))==len(raw)
    assert set(component_members)==set(raw.raw_id)
    nodes=pd.read_parquet(base/"nodes.parquet")
    expected=representatives[representatives.raw_type.isin([1,2,3,5])].sort_values("raw_id").reset_index(drop=True)
    assert nodes.cell_id.is_unique and nodes.raw_id.is_unique
    assert set(nodes.cell_id)==set(expected.raw_id)
    pd.testing.assert_frame_equal(nodes[representatives.columns].sort_values("raw_id").reset_index(drop=True),
                                  expected,check_dtype=True,check_exact=True)
    assert nodes.cell_id.eq(nodes.raw_id).all()
    assert np.array_equal(nodes.parent_type,nodes.raw_type.map({1:"tumor",2:"inflammatory",3:"stromal",5:"non_tumor_epithelial"}))
    return save("dedup.json",{"passed":True,"all_raw":len(allraw),"D_raw":len(raw),
        "candidate_pairs":len(candidate_rows),"independent_index":"3um centroid bins and 16um bbox bins; no KDTree/STRtree",
        "representatives":len(representatives),"eligible_nodes":len(nodes),"rejected_component_conflicts":len(rejected),
        "mapping_all_raw_exact":True,"D_outside_never_competed":True,"same_tile_component_uniqueness":True,
        "raw_parent_did_not_restrict_matching":True,"legacy_match_order_and_representative_rank_replayed":True,
        "all_representative_raw_fields_exact":representative_rows_checked,
        "all_node_representative_fields_and_asset_offsets_exact":len(nodes),
        "component_members_complete_unique":True})


def independent_dedup_candidates(raw):
    """Independent spatial-bin candidate enumeration; no KDTree/STRtree reuse.

    Includes every cross-tile centroid pair <=3um and every pair with intersecting
    contour bounding boxes. Exact contour intersection then applies the frozen
    disjunction. Same-tile pairs are never candidates.
    """
    from shapely import wkb
    polygons=[wkb.loads(bytes(v)) for v in raw.contour_wkb]
    bounds=np.asarray([p.bounds for p in polygons],float)
    coords=raw[["x_um","y_um"]].to_numpy(float)
    tiles=raw.tile_id.to_numpy()
    pairs=set()
    center_bins=defaultdict(list)
    for b,(x,y) in enumerate(coords):
        xx,yy=math.floor(x/3),math.floor(y/3)
        for ix in range(xx-1,xx+2):
            for iy in range(yy-1,yy+2):
                for a in center_bins[(ix,iy)]:
                    if tiles[a] != tiles[b] and float(np.linalg.norm(coords[b]-coords[a])) <= 3:
                        pairs.add((a,b))
        center_bins[(xx,yy)].append(b)
    del center_bins
    box_bins=defaultdict(list)
    for b,(x0,y0,x1,y1) in enumerate(bounds):
        keys=[(ix,iy) for ix in range(math.floor(x0/16),math.floor(x1/16)+1)
                      for iy in range(math.floor(y0/16),math.floor(y1/16)+1)]
        possible=set()
        for key in keys: possible.update(box_bins[key])
        for a in possible:
            if tiles[a] != tiles[b] and bounds[a,0] <= x1 and x0 <= bounds[a,2] and bounds[a,1] <= y1 and y0 <= bounds[a,3]:
                pairs.add((a,b))
        for key in keys: box_bins[key].append(b)
    rows=[]
    for a,b in sorted(pairs):
        distance=float(np.linalg.norm(coords[a]-coords[b]))
        area=float(polygons[a].intersection(polygons[b]).area)
        denominator=polygons[a].area+polygons[b].area-area
        iou=area/denominator if denominator > 0 else 0.
        rows.append((a,b,distance,iou,distance <= 3,iou >= .2))
    return rows,polygons


def replay_dedup(raw, rows, polygons):
    raw=raw.reset_index(drop=True)
    ids=raw.raw_id.astype(str).tolist()
    groups={i:{i} for i in range(len(raw))}
    owner=np.arange(len(raw))
    matches=[r for r in rows if r[4] or r[5]]
    matches.sort(key=lambda r:(not(r[4] and r[5]),not r[5],-r[3],r[2],ids[r[0]],ids[r[1]]))
    rejected=[]; joined=[]
    for a,b,*_ in matches:
        ga,gb=int(owner[a]),int(owner[b])
        if ga == gb: continue
        ta=set(raw.iloc[list(groups[ga])].tile_id)
        tb=set(raw.iloc[list(groups[gb])].tile_id)
        if ta & tb: rejected.append((ids[a],ids[b])); continue
        combined=groups.pop(ga)|groups.pop(gb)
        root=min(combined); groups[root]=combined
        owner[list(combined)]=root
        joined.append((ids[a],ids[b]))
    mapping={}
    for members in groups.values():
        representative=min(members,key=lambda i:(-float(raw.iloc[i].type_prob),-float(polygons[i].area),ids[i]))
        for i in members: mapping[ids[i]]=ids[representative]
    return mapping,rejected,joined


def coordinate_fixture():
    """Noninteger mpp, cropped readbox, offsets, centers and half-open edges."""
    cases=[]
    for mppx,mppy,read,resize,offset in [
        (.2523,.2497,(952,951,1015,1023),(1024,1024),(0,0)),
        (.2631,.2719,(777,888,13,19),(14,21),(0,0)),
        (.2479,.2561,(0,0,990,973),(981,988),(17,5)),
    ]:
        rx,ry,rw,rh=read; ww,hh=resize; ox,oy=offset
        for u,v in [(ox,oy),(ox+ww-1,oy+hh-1),(ox+2.3,oy+5.6)]:
            x=mppx*(rx+(u-ox+.5)*rw/ww)
            y=mppy*(ry+(v-oy+.5)*rh/hh)
            back=[(x/mppx-rx)*ww/rw+ox-.5,(y/mppy-ry)*hh/rh+oy-.5]
            assert np.allclose(back,[u,v],atol=1e-11,rtol=0)
        left=mppx*rx;right=mppx*(rx+rw)
        assert left == mppx*(rx+(ox-ox)*rw/ww)
        assert right == mppx*(rx+(ox+ww-ox)*rw/ww)
        cases.append({"mpp":[mppx,mppy],"readbox":read,"resize":resize,"offset":offset})
    return {"passed":True,"cases":cases,"centers_add_half":True,"bbox_edges_add_half":False}


def run_base_fixtures():
    s=IndependentD()
    sample=[(0.,0.),(2352.,2247.),(9600.0625,5800.4375)]
    return save("base_fixtures.json",{"schema":"v16_3p_independent_verification_v1",
                "time_UTC":datetime.now(timezone.utc).isoformat(),
                "coordinate_fixture":coordinate_fixture(),
                "input_alignment":{"D_pixels":int(s.atoms.area_px.sum()),"patches":len(s.mapping),
                                   "atoms":len(s.atoms),"expected_windows":s.task["expected_windows"]},
                "sample_direct_bit_atom_queries":[{"x":x,"y":y,"query":s.atom(x,y)} for x,y in sample],
                "WSI_reads":0,"SQLite_opens":0})


def verify_selections():
    """Independently regroup O's atom->locus CSR for every frozen selection."""
    s=IndependentD()
    manifest_dir=ROOT/"manifests"/RUN_ID/"selections"
    result_dir=ROOT/"results"/RUN_ID/"selections"
    complete=json.loads((manifest_dir/"complete.json").read_text())
    manifest_bytes=(manifest_dir/"selection_manifests.jsonl").read_bytes()
    assert hashlib.sha256(manifest_bytes).hexdigest()==complete["manifest_sha256"]
    selections=[json.loads(line) for line in manifest_bytes.splitlines()]
    assert len(selections)==7705 and len({x["selection_id"] for x in selections})==7705
    actual=pd.read_parquet(result_dir/"sparse_selection_atoms.parquet")
    actual={(r.selection_id,int(r.atom_id)):r for r in actual.itertuples(index=False)}
    areas=pd.read_parquet(result_dir/"selection_area.parquet").set_index("selection_id")
    alltypes=pd.read_parquet(result_dir/"catalogue_types.parquet")
    loci=pd.read_parquet(result_dir/"locus_lookup.parquet").set_index("locus_id")
    type_to_selections=defaultdict(list)
    for sel in selections:
        assert sel["frozen"] is True and sel["wsi_id"]==WSI
        assert sel["catalogue_namespace"]=="v16_3o_fixed_baseline_motif_catalogue_v1"
        assert set(sel["type_keys"])==set(alltypes[alltypes.type_numeric.isin(sel["type_numerics"])].type_key)
        expected_loci=loci[loci.type_numeric.isin(sel["type_numerics"])]
        assert set(sel["locus_ids"])==set(expected_loci.index)
        assert set(sel["locus_keys"])==set(expected_loci.locus_key)
        if sel["selection_family"]=="pair":
            candidates=s.types[(s.types.view==sel["view"])&(s.types.node_count==sel["node_count"])]
            expected=candidates.loc[sorted(candidates.index,key=lambda i:candidates.loc[i,"canonical_json"].encode("utf-8"))[:2]]
            assert sel["type_keys"]==expected.type_key.tolist()
            assert sel["canonical_json"]==expected.canonical_json.tolist()
        for type_num in sel["type_numerics"]:type_to_selections[int(type_num)].append(sel["selection_id"])
    accum=defaultdict(Counter); nonzero=0; same_multi=0; cross_multi=0
    for atom in s.atoms.itertuples(index=False):
        by_selection=defaultdict(list)
        for locus in s.members(int(atom.atom_id)):
            for sid in type_to_selections[int(s.locus_types[locus])]:
                by_selection[sid].append(int(locus))
        for sid,members in by_selection.items():
            types=Counter(int(s.locus_types[l]) for l in members)
            pattern="single" if len(members)==1 else ("same_type_only_multi" if len(types)==1 else "cross_type_multi")
            row=actual[(sid,int(atom.atom_id))]
            assert set(row.locus_ids)==set(members) and row.locus_count==len(members)
            assert row.type_count==len(types) and row.pattern==pattern
            assert row.area_px==atom.area_px and row.input_complete==bool(atom.input_complete)
            assert bool(row.same_type_multiple_loci)==any(v>1 for v in types.values())
            assert bool(row.different_type_conflict)==(len(types)>1)
            assert row.owner_locus_id==(members[0] if len(members)==1 else -1)
            accum[sid][pattern+"_area_px"]+=int(atom.area_px)
            nonzero+=1;same_multi+=int(len(types)==1 and len(members)>1);cross_multi+=int(len(types)>1)
    assert nonzero==len(actual)
    for sel in selections:
        row=areas.loc[sel["selection_id"]];counts=accum[sel["selection_id"]]
        for field in ("single_area_px","same_type_only_multi_area_px","cross_type_multi_area_px"):
            assert int(row[field])==counts[field]
        assert int(row.none_area_px)==150743585-sum(counts.values())
        assert row.unknown_area_px==0
    original=pd.read_parquet(s.support/"type_support_summary.parquet").set_index("type_numeric")
    singles=[sel for sel in selections if sel["selection_family"]=="single_type"]
    for sel in singles:
        n=sel["type_numerics"][0];row=areas.loc[sel["selection_id"]]
        assert row.single_area_px==(original.loc[n,"within_type_single_locus_area_px"] if n in original.index else 0)
    result={"passed":True,"manifest_count":len(selections),"single_type_count":len(singles),
            "pair_canonical_UTF8_order_verified":6,"all_explicit_locus_and_type_sets_verified":True,
            "all_sparse_selection_atoms_independently_reconstructed":nonzero,
            "same_type_only_multi_atom_records":same_multi,"cross_type_multi_atom_records":cross_multi,
            "all_area_conservation_verified":True,"O_single_type_areas_exact":True,
            "manifest_sha256":complete["manifest_sha256"],"frozen_UTC":complete["frozen_UTC"],
            "method":"independent atom-locus CSR regroup; production sparse rows only read for comparison"}
    return save("selections.json",result)


def run_graph_fixtures():
    from . import graph_opportunities as production
    class Raster:
        def __init__(self,mask):self.mask=np.asarray(mask,bool)
        def grid(self,x,y):return 0<=x<self.mask.shape[1] and 0<=y<self.mask.shape[0] and bool(self.mask[y,x])
        def query_grid(self,x,y):
            x,y=np.broadcast_arrays(x,y)
            ok=np.array([self.grid(int(xx),int(yy)) for xx,yy in zip(x.flat,y.flat)]).reshape(x.shape)
            return np.where(ok,0,-1),np.where(ok,0,1)
        def query_points(self,x,y):return self.query_grid(np.floor(np.array(x)*2).astype(int),np.floor(np.array(y)*2).astype(int))
    full=np.ones((12,12),bool);hole=full.copy();hole[4,4]=False
    cases=[((.25,.25),(4.75,4.75),full),((.25,.25),(4.75,4.75),hole),
           ((.25,2.),(4.75,2.),hole),((2.,.25),(2.,4.75),hole),
           ((.25,.75),(4.75,5.25),hole),((.25,.25),(4.75,4.750000000000001),hole),
           ((.25,.25),(.25,.25),full),((-.1,.25),(3.,3.),full)]
    rng=np.random.default_rng(1603)
    for _ in range(48):
        mask=rng.uniform(size=(12,12))>.12
        cases.append((tuple(rng.uniform(0,5,size=2)),tuple(rng.uniform(0,5,size=2)),mask))
    details=[]
    for a,b,mask in cases:
        raster=Raster(mask)
        expected,intervals=segment_slow_oracle(a,b,raster.grid)
        actual=production.exact_D_path(a,b,raster)
        assert expected==actual["path_pass"],(a,b,expected,actual)
        cuts,xx,yy,_=production.segment_grid_intervals(a,b)
        if a!=b:
            assert list(zip(xx,yy))==[(i[2],i[3]) for i in intervals],(a,b)
        details.append({"a":a,"b":b,"passed":True,"expected_path_pass":expected,"intervals":len(intervals)})
    s=IndependentD();p=production.OAtomOracle.from_br()
    coords=[]
    for row in s.mapping.iloc[::17].itertuples(index=False):
        x=int(row.global_grid_column)*224+s.ox;y=int(row.global_grid_row)*224+s.oy
        coords.extend([(x/2,y/2),((x+111.4)/2,(y+98.7)/2),((x+223.999)/2,(y+223.999)/2)])
    ids,status=p.query_points([c[0] for c in coords],[c[1] for c in coords])
    for point,atom,st in zip(coords,ids,status):
        expected_id,expected_status=s.atom(*point)
        assert int(atom)==expected_id and ("complete","invalid_support","input_unknown")[int(st)]==expected_status
    return save("graph_fixtures.json",{"passed":True,"path_cases":len(details),"case_results":details,
                "path_oracle":"independent Fraction rectangle-clipping exhaustive grid cells",
                "real_D_atom_points":len(coords),"no_SQLite":True})


def run_opportunity_fixtures():
    from . import graph_opportunities as production
    # All 2^(5 choose 2) simple labelled graphs: independently enumerate subsets.
    graphs=0;occurrences=0
    for n in range(6):
        possible=list(combinations(range(n),2))
        for mask in range(1<<len(possible)):
            edges=[pair for k,pair in enumerate(possible) if (mask>>k)&1]
            neighbors=[[] for _ in range(n)]
            for a,b in edges:neighbors[a].append(b);neighbors[b].append(a)
            indptr=np.array([0]+list(np.cumsum([len(v) for v in neighbors])),np.int64)
            indices=np.array([b for row in neighbors for b in sorted(row)],np.int64)
            found=list(production.iter_topology_indices(indptr,indices,0,n))
            actual={(shape,tuple(members)) for shape,members,_ in found}
            expected=exhaustive_opportunities(n,edges)
            assert actual==expected and len(found)==len(actual),(n,mask)
            split=[]
            for start in range(0,n,2):split.extend(production.iter_topology_indices(indptr,indices,start,min(n,start+2)))
            assert found==split
            graphs+=1;occurrences+=len(found)
    class FixtureOracle:
        atom_count=3
        source_identity={"fixture_only":True,"oracle":"x_bands_with_invalid_and_unknown"}
        def query_points(self,x,y):
            xx=np.array(x);atom=np.floor(xx).astype(np.int32)%3;status=np.zeros(xx.shape,np.uint8)
            outside=xx>3;unknown=xx<.3
            atom[outside]=-1;status[outside]=1;atom[unknown]=-2;status[unknown]=2
            return atom,status
    directory=OUT/"opportunity_recovery_fixture"
    graphdir=directory/"input_graph";graphdir.mkdir(parents=True,exist_ok=True)
    points=np.array([[0,0],[.4,.5],[1.2,.7],[2.3,.9],[3.7,.2],[4.2,.4],[5.1,1.2]],float)
    edges=np.array([(0,1),(0,2),(1,2),(1,3),(2,3),(3,4),(4,5),(4,6),(5,6)],np.int64)
    n=len(points);adj=[[] for _ in range(n)]
    for a,b in edges:adj[a].append(b);adj[b].append(a)
    ip=np.array([0]+list(np.cumsum([len(v) for v in adj])),np.int64)
    ix=np.array([j for row in adj for j in sorted(row)],np.int64)
    nodes=pd.DataFrame({"cell_index":range(n),"cell_id":[f"fixture_{i:03d}" for i in range(n)],"x_um":points[:,0],"y_um":points[:,1]})
    nodes.to_parquet(graphdir/"nodes.parquet",index=False)
    np.save(graphdir/"edges.npy",edges);np.save(graphdir/"csr_indptr.npy",ip);np.save(graphdir/"csr_indices.npy",ix)
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    graph={"status":"complete","graph_version":"P_independent_synthetic_recovery_v1","edge_count":len(edges),
           "node_table_sha256":sha(graphdir/"nodes.parquet"),"edges_sha256":sha(graphdir/"edges.npy")}
    (graphdir/"complete.json").write_text(json.dumps(graph))
    oracle=FixtureOracle()
    resumed=directory/"interrupted_resumed";clean=directory/"clean"
    interrupted=False
    if not (resumed/"complete.json").exists():
        try:production.enumerate_opportunities(graphdir,resumed,oracle,shard_nodes=2,batch_rows=3,_fixture_interrupt_after_shards=1)
        except RuntimeError as e:
            assert "intentional synthetic" in str(e);interrupted=True
    production.enumerate_opportunities(graphdir,resumed,oracle,shard_nodes=2,batch_rows=3)
    production.enumerate_opportunities(graphdir,clean,oracle,shard_nodes=2,batch_rows=3)
    left=pd.concat([pd.read_parquet(p) for p in sorted((resumed/"shards").glob("*.parquet"))],ignore_index=True)
    right=pd.concat([pd.read_parquet(p) for p in sorted((clean/"shards").glob("*.parquet"))],ignore_index=True)
    assert left.to_json()==right.to_json()
    assert pd.read_parquet(resumed/"q_atom.parquet").equals(pd.read_parquet(clean/"q_atom.parquet"))
    assert len(left)==len(exhaustive_opportunities(n,edges))
    assert not left.opportunity_id.duplicated().any()
    direct=Counter()
    for row in left.itertuples(index=False):
        members=[row.a,row.b]+([] if row.c==-1 else [row.c])
        centroid=np.mean(points[members],axis=0)
        assert centroid[0]==row.center_x_um and centroid[1]==row.center_y_um
        atom,status=oracle.query_points([centroid[0]],[centroid[1]])
        assert atom[0]==row.atom_id
        direct[(int(atom[0]),row.cell_topology)]+=1
    for row in pd.read_parquet(resumed/"q_atom.parquet").itertuples(index=False):
        assert row.q_atom==direct[(row.atom_id,row.cell_topology)]
    return save("opportunity_fixtures.json",{"passed":True,"all_simple_graphs_n0_to_n5":graphs,
            "independent_subset_enumerated_opportunities":occurrences,"no_duplicate_or_missing_instances":True,
            "deterministic_center_partition_equal":True,"interruption_injected_this_run":interrupted,
            "resumed_equals_clean_all_rows_and_integer_atom_counts":True,"recovery_fixture_opportunities":len(left),
            "invalid_and_unknown_separately_verified":True,"real_Q_computed":False})


def run_rawasset_fixtures():
    from . import cells as production
    import torch
    torch.set_num_threads(1)
    cases=[]
    for row,col,w,h,mx,my in [(0,0,2001,2003,.2513,.2477),(1,1,1003,1011,.2531,.2677),(0,0,31,29,.25,.25)]:
        tile=production.make_tile(row,col,w,h,mx,my)
        for centers in (True,False):
            sample=np.array([[0.,0.],[tile["resize_width"]-.5,tile["resize_height"]-.5],[2.3,4.1]])
            actual=production.affine_points(sample,tile,centers=centers)
            expected=np.column_stack([mx*(tile["read_x0_level0"]+(sample[:,0]+(.5 if centers else 0))*tile["actual_read_width"]/tile["resize_width"]),
                                      my*(tile["read_y0_level0"]+(sample[:,1]+(.5 if centers else 0))*tile["actual_read_height"]/tile["resize_height"])])
            assert np.allclose(actual,expected,atol=1e-12,rtol=0)
        cases.append(tile)
    tile=cases[-1];tile["tile_ordinal"]=0
    rgb=np.full((1024,1024,3),255,np.uint8)
    rgb[:29,:31]=np.arange(29*31*3,dtype=np.uint8).reshape(29,31,3)
    inst=np.zeros((1024,1024),np.int32)
    inst[0:12,0:12]=1;inst[3:8,3:8]=0;inst[0,11]=0
    inst[15:27,22:36]=2;inst[19:23,25:30]=0
    cells={}
    for n in (1,2):
        ys,xs=np.nonzero(inst==n);y0,y1=int(ys.min()),int(ys.max()+1);x0,x1=int(xs.min()),int(xs.max()+1)
        cells[n]={"bbox":[[y0,x0],[y1,x1]],"centroid":[float(xs.mean()),float(ys.mean())],
                  "contour":[[x0,y0],[x1-1,y0],[x1-1,y1-1],[x0,y1-1]],"type":n,"type_prob":.9}
    token_map=torch.from_numpy(np.random.default_rng(11).normal(size=(1,8,64,64)).astype(np.float16))
    rows,arrays=production.extract_assets(tile,rgb,{"tokens":token_map},torch.from_numpy(inst[None]),cells,16)
    directory=OUT/"raw_asset_fixture";directory.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(directory/"assets.npz",**arrays)
    pd.DataFrame(rows).to_parquet(directory/"nuclei.parquet",index=False)
    (directory/"tile.json").write_text(json.dumps(tile))
    (directory/"complete.json").write_text(json.dumps({"rows":len(rows),"D_raw":sum(r["in_D"] for r in rows)}))
    check=check_raw_tile(directory,IndependentD())
    assert rows[0]["tile_truncated"] and rows[1]["intersects_padding"]
    assert not np.array_equal(arrays["masks"],np.ones_like(arrays["masks"])*255)
    return save("rawasset_fixtures.json",{"passed":True,"coordinate_production_comparisons":len(cases)*2,
               "raw_roundtrip":check,"holes_retained":True,"partial_padding_detection_retained":True,
               "tile_edge_detection_retained":True,"real_inference":False,"WSI_reads":0})


def run_postisolation_fixtures():
    import sys,torch,cv2
    from .cells import SOURCE
    from .cpu_postprocess import IsolatedPostprocessor
    sys.path.insert(0,str(SOURCE))
    from cellvit.models.cell_segmentation.postprocessing import DetectionCellPostProcessor
    torch.set_num_threads(1);cv2.setNumThreads(1)
    rng=np.random.default_rng(1603)
    direct=DetectionCellPostProcessor(nr_types=6,magnification=40)
    isolated=IsolatedPostprocessor(3)
    cases=[]
    try:
        for case in ("empty","two_disks","random_float_maps"):
            binary=np.zeros((1,256,256,2),np.float32);binary[...,0]=1
            types=np.zeros((1,256,256,6),np.float32);types[...,1]=1
            hv=np.zeros((1,256,256,2),np.float32)
            if case=="two_disks":
                yy,xx=np.indices((256,256))
                for cx,cy,rr in [(55,66,13),(144,150,19)]:
                    mask=(xx-cx)**2+(yy-cy)**2<rr*rr
                    binary[0,mask,0]=0;binary[0,mask,1]=1
                    hv[0,mask,0]=(xx[mask]-cx)/rr;hv[0,mask,1]=(yy[mask]-cy)/rr
            elif case=="random_float_maps":
                binary=rng.random(binary.shape,dtype=np.float32)
                binary/=binary.sum(axis=3,keepdims=True)
                types=rng.random(types.shape,dtype=np.float32);types/=types.sum(axis=3,keepdims=True)
                hv=rng.uniform(-1,1,hv.shape).astype(np.float32)
            predictions={"nuclei_binary_map":torch.from_numpy(binary),"nuclei_type_map":torch.from_numpy(types),"hv_map":torch.from_numpy(hv)}
            expected,expected_cells=direct.post_process_batch(predictions)
            actual,actual_cells=isolated.post_process_batch(predictions)
            assert torch.equal(expected,actual)
            assert len(expected_cells)==len(actual_cells)
            for left,right in zip(expected_cells,actual_cells):
                assert set(left)==set(right)
                for key in left:
                    assert set(left[key])==set(right[key])
                    for field in left[key]:assert np.array_equal(left[key][field],right[key][field]),(case,key,field)
            cases.append({"case":case,"instances":len(actual_cells[0]),"instance_map_exact":True,"all_cell_fields_exact":True})
    finally:isolated.close()
    return save("postisolation_fixtures.json",{"passed":True,"cases":cases,"GPU_initialized":False,"WSI_reads":0,
        "oracle":"direct frozen DetectionCellPostProcessor versus exact numpy IPC to separate python process",
        "token_reduction_changed":False,"scientific_parameters_changed":False})


def _all_paths_kernel():
    """Compile a serial DDA oracle, independent of production vector splitting."""
    from numba import njit
    @njit(cache=False)
    def bit(bits,x,y,w,h,ox,oy):
        x-=ox;y-=oy
        return 0<=x<w and 0<=y<h and ((bits[y,x//8]>>(x%8))&1)!=0
    @njit(cache=False)
    def kernel(points,edges,bits,w,h,ox,oy):
        results=np.empty((len(edges),4),np.int64)
        for ii in range(len(edges)):
            a,b=edges[ii,0],edges[ii,1]
            x,y=2*points[a,0],2*points[a,1]
            endx,endy=2*points[b,0],2*points[b,1]
            dx,dy=endx-x,endy-y
            valid=bit(bits,int(math.floor(x)),int(math.floor(y)),w,h,ox,oy) and bit(bits,int(math.floor(endx)),int(math.floor(endy)),w,h,ox,oy)
            kx=math.floor(x)+1 if dx>0 else math.ceil(x)-1
            ky=math.floor(y)+1 if dy>0 else math.ceil(y)-1
            tx=(kx-x)/dx if dx!=0 else np.inf
            ty=(ky-y)/dy if dy!=0 else np.inf
            t=0.;count=0;bad=0;uncertain=0
            while t<1.:
                stop=min(1.,tx,ty)
                if stop>t:
                    mid=(t+stop)/2
                    mx,my=x+mid*dx,y+mid*dy
                    ix,iy=int(math.floor(mx)),int(math.floor(my))
                    if not bit(bits,ix,iy,w,h,ox,oy):bad+=1
                    count+=1
                    if dx and abs(mx-round(mx))<=32*np.finfo(np.float64).eps*max(1.,abs(mx)):uncertain=1
                    if dy and abs(my-round(my))<=32*np.finfo(np.float64).eps*max(1.,abs(my)):uncertain=1
                if abs(tx-ty)<=32*np.finfo(np.float64).eps:uncertain=1
                t=stop
                if t>=1:break
                if tx==stop:
                    kx+=1 if dx>0 else -1;tx=(kx-x)/dx
                if ty==stop:
                    ky+=1 if dy>0 else -1;ty=(ky-y)/dy
            results[ii,0]=int(valid and bad==0)
            results[ii,1]=count;results[ii,2]=bad;results[ii,3]=uncertain
        return results
    return kernel


def run_kernel_fixtures():
    kernel=_all_paths_kernel();rng=np.random.default_rng(2026)
    mask=rng.random((32,32))>.08;bits=np.packbits(mask,axis=1,bitorder="little")
    points=rng.uniform(0,15,(512,2));points=np.r_[points,[[.25,.25],[12.25,12.25],[12.25,12.250000000000002],[.5,.5],[.5,10.5]]]
    edges=np.r_[np.arange(512).reshape(-1,2),[[512,513],[512,514],[515,516]]]
    result=kernel(points,edges,bits,32,32,0,0)
    def grid(x,y):return 0<=x<32 and 0<=y<32 and bool(mask[y,x])
    count=0
    for k,(a,b) in enumerate(edges):
        expected,intervals=segment_slow_oracle(points[a],points[b],grid)
        if not result[k,3]:
            assert list(result[k,:3])==[expected,len(intervals),sum(not z[4] for z in intervals)]
        count+=1
    return save("kernel_fixtures.json",{"passed":True,"cases":count,"exact_fallback_candidates":int(result[:,3].sum()),
                 "oracle":"Fraction rectangle clipping against independent serial DDA"})


def independent_local_delaunay(points,simplices,neighbors):
    """Verify stored incidence and local empty-circle signs, without Qhull calls.

    Each shared edge is reconstructed from triangle vertex sets, independently
    of the stored neighbor array. Long-double signs far from a conservative
    rounding bound are decided directly. Every uncertain sign is recomputed
    with exact Fraction arithmetic on the actual binary64 input coordinates;
    the bound selects arithmetic and never accepts a positive incircle sign.
    """
    points=np.asarray(points,np.float64);tri=np.asarray(simplices,np.int64)
    near=np.asarray(neighbors,np.int64);n=len(points);nt=len(tri)
    assert tri.shape==(nt,3) and near.shape==tri.shape
    assert np.all((tri>=0)&(tri<n))
    assert np.all(np.diff(np.sort(tri,axis=1),axis=1)>0)
    assert len(np.unique(np.sort(tri,axis=1),axis=0))==nt
    pairs=np.sort(np.concatenate([tri[:,[1,2]],tri[:,[0,2]],tri[:,[0,1]]]),axis=1)
    owners=np.tile(np.arange(nt),3);slots=np.repeat(np.arange(3),nt)
    opposing=np.concatenate([tri[:,0],tri[:,1],tri[:,2]])
    codes=pairs[:,0]*n+pairs[:,1];order=np.argsort(codes,kind="stable")
    codes=codes[order];pairs=pairs[order];owners=owners[order];slots=slots[order];opposing=opposing[order]
    start=np.r_[0,1+np.flatnonzero(codes[1:]!=codes[:-1])]
    counts=np.diff(np.r_[start,len(codes)])
    assert np.all((counts==1)|(counts==2))
    boundary=start[counts==1];shared=start[counts==2]
    assert np.all(near[owners[boundary],slots[boundary]]==-1)
    assert np.array_equal(near[owners[shared],slots[shared]],owners[shared+1])
    assert np.array_equal(near[owners[shared+1],slots[shared+1]],owners[shared])
    exact_fallbacks=0;exact_cocircular=0;checked=0
    def exact(a,b,c,d):
        def p(k):return [Fraction(float(v)) for v in points[k]]
        aa,bb,cc,dd=map(p,(a,b,c,d))
        orientation=(bb[0]-aa[0])*(cc[1]-aa[1])-(bb[1]-aa[1])*(cc[0]-aa[0])
        other=(bb[0]-aa[0])*(dd[1]-aa[1])-(bb[1]-aa[1])*(dd[0]-aa[0])
        assert orientation*other<0,"neighbor triangles do not lie on opposite sides"
        ax,ay=aa[0]-dd[0],aa[1]-dd[1]
        bx,by=bb[0]-dd[0],bb[1]-dd[1]
        cx,cy=cc[0]-dd[0],cc[1]-dd[1]
        determinant=(ax*ax+ay*ay)*(bx*cy-by*cx)-(bx*bx+by*by)*(ax*cy-ay*cx)+(cx*cx+cy*cy)*(ax*by-ay*bx)
        return determinant*orientation
    for begin in range(0,len(shared),65536):
        locations=shared[begin:begin+65536]
        vertices=np.column_stack([pairs[locations],opposing[locations],opposing[locations+1]])
        q=points[vertices].astype(np.longdouble)
        ab=q[:,1]-q[:,0];ac=q[:,2]-q[:,0];ad=q[:,3]-q[:,0]
        orientation=ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]
        other=ab[:,0]*ad[:,1]-ab[:,1]*ad[:,0]
        v=q[:,:3]-q[:,3,None,:];x,y=v[:,:,0],v[:,:,1]
        z=x*x+y*y
        terms=np.column_stack([z[:,0]*x[:,1]*y[:,2],-z[:,0]*y[:,1]*x[:,2],
                               -z[:,1]*x[:,0]*y[:,2],z[:,1]*y[:,0]*x[:,2],
                               z[:,2]*x[:,0]*y[:,1],-z[:,2]*y[:,0]*x[:,1]])
        determinant=terms.sum(axis=1)
        eps=np.finfo(np.longdouble).eps
        bound=512*eps*np.maximum(1,np.abs(terms).sum(axis=1))
        obound=512*eps*np.maximum(1,np.abs(ab[:,0]*ac[:,1])+np.abs(ab[:,1]*ac[:,0]))
        dbound=512*eps*np.maximum(1,np.abs(ab[:,0]*ad[:,1])+np.abs(ab[:,1]*ad[:,0]))
        uncertain=(np.abs(determinant)<=bound)|(np.abs(orientation)<=obound)|(np.abs(other)<=dbound)
        assert np.all(orientation[~uncertain]*other[~uncertain]<0)
        assert np.all(determinant[~uncertain]*orientation[~uncertain]<0),"strict local empty-circle violation"
        for k in np.flatnonzero(uncertain):
            signed=exact(*map(int,vertices[k]))
            assert signed<=0,("exact local empty-circle violation",vertices[k].tolist(),str(signed))
            exact_fallbacks+=1;exact_cocircular+=int(signed==0)
        checked+=len(locations)
    return {"shared_edges_checked":checked,"hull_edges_checked":len(boundary),
            "all_edge_incidence_and_stored_neighbors_equal":True,
            "all_strict_local_empty_circles_pass":True,"exact_fraction_fallbacks":exact_fallbacks,
            "exact_cocircular_shared_edges":exact_cocircular,
            "arithmetic_filter":"512 longdouble epsilon times absolute-term sum; fallback only, never acceptance tolerance",
            "new_Delaunay_calls":0}


def run_localdelaunay_fixtures():
    points=np.asarray([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    triangles=np.asarray([[0,1,2],[0,2,3]],np.int64)
    neighbors=np.asarray([[-1,1,-1],[-1,-1,0]],np.int64)
    square=independent_local_delaunay(points,triangles,neighbors)
    assert square["exact_cocircular_shared_edges"]==1
    correct=points.copy();correct[3]=[0.,1.1]
    strict=independent_local_delaunay(correct,triangles,neighbors)
    wrong=points.copy();wrong[3]=[0.,.9]
    try:independent_local_delaunay(wrong,triangles,neighbors)
    except AssertionError:rejected=True
    else:rejected=False
    assert rejected
    broken=neighbors.copy();broken[0,1]=-1
    try:independent_local_delaunay(points,triangles,broken)
    except AssertionError:incidence_rejected=True
    else:incidence_rejected=False
    assert incidence_rejected
    return save("localdelaunay_fixtures.json",{"passed":True,"square_exact_cocircular":square,
                "strict_legal":strict,"wrong_diagonal_rejected":True,"corrupt_neighbor_rejected":True,
                "new_Delaunay_calls":0,"real_inference":False})


def verify_realgraph():
    s=IndependentD();directory=ROOT/"results"/RUN_ID/"graph"
    receipt=json.loads((directory/"complete.json").read_text())
    assert receipt["status"]=="complete"
    nodes=pd.read_parquet(directory/"nodes.parquet")
    source_nodes=pd.read_parquet(ROOT/"results"/RUN_ID/"nodes.parquet")
    source_nodes=source_nodes.iloc[sorted(range(len(source_nodes)),key=lambda i:source_nodes.cell_id.iloc[i].encode())].reset_index(drop=True)
    pd.testing.assert_frame_equal(nodes[source_nodes.columns].reset_index(drop=True),source_nodes,check_dtype=True,check_exact=True)
    assert nodes.cell_id.tolist()==sorted(nodes.cell_id,key=lambda v:v.encode())
    assert nodes.cell_id.is_unique and nodes.representative_raw_id.is_unique
    assert nodes.raw_type.isin([1,2,3,5]).all()
    points=nodes[["x_um","y_um"]].to_numpy(float)
    assert np.isfinite(points).all() and len(np.unique(points,axis=0))==len(points)
    assert s.vector_grid(np.floor(points[:,0]*2),np.floor(points[:,1]*2)).all()
    atoms=[s.atom(x,y)[0] for x,y in points]
    assert np.array_equal(atoms,nodes.D_atom_id)
    candidates=np.load(directory/"delaunay_candidates.npy")
    assert receipt["triangulation"]["qhull_options"]=="Qbb Qc Qz Q12"
    local_delaunay={"construction":receipt["triangulation"]["construction"],"nondegenerate":False}
    if (directory/"triangulation_simplices.npy").exists():
        simplices=np.load(directory/"triangulation_simplices.npy")
        expected=np.unique(np.sort(np.concatenate([simplices[:,[0,1]],simplices[:,[1,2]],simplices[:,[0,2]]]),axis=1),axis=0)
        assert np.array_equal(expected,candidates)
        assert np.array_equal(np.unique(simplices),np.arange(len(points)))
        assert not len(np.load(directory/"triangulation_omitted.npy"))
        assert receipt["triangulation"]["global_delaunay_calls"]==1
        local_delaunay=independent_local_delaunay(points,simplices,np.load(directory/"triangulation_neighbors.npy"))
    edges=np.load(directory/"edges.npy")
    ip=np.load(directory/"csr_indptr.npy");ix=np.load(directory/"csr_indices.npy")
    expected_directed=np.concatenate([edges,edges[:,::-1]])
    expected_directed=expected_directed[np.lexsort((expected_directed[:,1],expected_directed[:,0]))]
    assert np.array_equal(ix,expected_directed[:,1])
    assert np.array_equal(np.diff(ip),np.bincount(expected_directed[:,0],minlength=len(nodes)))
    kernel=_all_paths_kernel();checked=0;accepted=[];slow=[];uncertain_count=0
    for batch in pq.ParquetFile(directory/"candidate_edges.parquet").iter_batches(batch_size=8192):
        frame=batch.to_pandas();pair=frame[["a","b"]].to_numpy(np.int64)
        assert np.array_equal(frame.candidate_id,np.arange(checked,checked+len(frame)))
        assert np.array_equal(pair,candidates[checked:checked+len(frame)])
        delta=points[pair[:,0]]-points[pair[:,1]]
        dist=delta[:,0]*delta[:,0]+delta[:,1]*delta[:,1]
        assert np.array_equal(dist,frame.distance_sq_um2)
        assert np.array_equal(dist<=2500,frame.length_pass)
        independent=kernel(points,pair,s.bits,s.w,s.h,s.ox,s.oy)
        for k in np.flatnonzero(independent[:,3]):
            a,b=pair[k];ok,intervals=segment_slow_oracle(points[a],points[b],s.grid)
            independent[k,:3]=[ok,len(intervals),sum(not v[4] for v in intervals)]
            uncertain_count+=1
        assert np.array_equal(independent[:,0],frame.path_pass),(checked,"path_pass")
        assert np.array_equal(independent[:,1],frame.interval_count),(checked,"interval_count")
        assert np.array_equal(independent[:,2],frame.bg_interval_count),(checked,"background_count")
        assert np.array_equal(frame.accepted,(dist<=2500)&(independent[:,0]==1))
        accepted.append(pair[frame.accepted])
        # Fraction rectangle clipping is deliberately slow; fixture covers all
        # boundary modes and this deterministic real sample covers short edges.
        for k in np.flatnonzero((frame.candidate_id.to_numpy()%10007==0)&(dist<=2500)):
            a,b=pair[k];ok,intervals=segment_slow_oracle(points[a],points[b],s.grid)
            assert ok==bool(frame.iloc[k].path_pass)
            slow.append(int(frame.iloc[k].candidate_id))
        checked+=len(frame)
        if checked%65536==0: print(json.dumps({"independent_graph_candidates":checked}),flush=True)
    assert checked==len(candidates)
    assert np.array_equal(np.concatenate(accepted) if accepted else np.empty((0,2),np.int64),edges)
    witnesses=0
    for batch in pq.ParquetFile(directory/"background_intervals.parquet").iter_batches(batch_size=65536):
        frame=batch.to_pandas();assert not s.vector_grid(frame.x_px.to_numpy(),frame.y_px.to_numpy()).any()
        positive=frame.interval_index>=0
        assert (frame.loc[positive,"t1"]>=frame.loc[positive,"t0"]).all()
        assert frame.reason.isin(["invalid_support","endpoint_invalid_support"]).all()
        witnesses+=len(frame)
    isolated=pd.read_parquet(directory/"isolated_nodes.parquet")
    assert set(isolated.cell_index)==set(np.flatnonzero(np.diff(ip)==0))
    result={"passed":True,"graph_version":receipt["graph_version"],"all_nodes":len(nodes),
       "all_candidate_edges":checked,"accepted_edges":len(edges),"background_witness_rows":witnesses,
       "all_nodes_D_parent_type_identity_verified":True,"candidate_simplex_and_CSR_sets_exact":True,
       "all_source_node_fields_and_asset_offsets_preserved":True,"independent_local_delaunay":local_delaunay,
       "path_oracle":"independent serial DDA bit traversal plus exact Fraction cell-clipping fallback",
       "exact_fraction_fallbacks":uncertain_count,"slow_real_sample_candidate_ids":slow,
       "all_edge_lengths_paths_and_acceptance_verified":True,"no_SQLite":True,"no_WSI_reads":True}
    return save("realgraph.json",result)


def verify_realopportunities():
    s=IndependentD();base=ROOT/"results"/RUN_ID
    graph=json.loads((base/"graph/complete.json").read_text())
    receipt=json.loads((base/"opportunities/complete.json").read_text())
    nodes=pd.read_parquet(base/"graph/nodes.parquet")
    points=nodes[["x_um","y_um"]].to_numpy(float);cell_ids=nodes.cell_id.astype(str).to_numpy()
    ip=np.load(base/"graph/csr_indptr.npy");ix=np.load(base/"graph/csr_indices.npy")
    expected_q=np.zeros((len(s.atoms),3),np.int64);totals=Counter();samples=[]
    topologies=("dyad","open_path","triangle")
    shard_config=json.loads((base/"opportunities/input_lock.json").read_text())
    expected_ranges=[(a,min(a+shard_config["shard_nodes"],len(nodes))) for a in range(0,len(nodes),shard_config["shard_nodes"])]
    names=[r["name"] for r in receipt["shards"]]
    expected_names=[f"s{a:09d}_{b:09d}" for a,b in expected_ranges]
    assert names==expected_names and len(names)==len(set(names))
    assert graph["status"]==receipt["status"]=="complete"
    assert receipt["graph_version"]==graph["graph_version"]
    assert receipt["source_graph_receipt_sha256"]==hashlib.sha256((base/"graph/complete.json").read_bytes()).hexdigest()
    sharded=set();total_rows=0
    def linked(a,b):
        near=ix[ip[a]:ip[a+1]];pos=np.searchsorted(near,b)
        return bool(pos<len(near) and near[pos]==b)
    for shard_receipt in receipt["shards"]:
        name=shard_receipt["name"]
        path=base/"opportunities/shards"/(name+".parquet")
        r=json.loads(path.with_suffix(".complete.json").read_text())
        assert r["status"]=="complete" and r["graph_version"]==graph["graph_version"]
        assert r["input_lock_sha256"]==receipt["input_lock_sha256"]
        assert (r["start"],r["end"]) not in sharded
        sharded.add((r["start"],r["end"]))
        observed_keys=set();shard_count=0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=65536):
            frame=batch.to_pandas()
            for row in frame.itertuples(index=False):
                members=(int(row.a),int(row.b)) if row.c==-1 else (int(row.a),int(row.b),int(row.c))
                assert tuple(sorted(members))==members and len(set(members))==len(members)
                assert all(0<=member<len(nodes) for member in members)
                assert row.graph_version==graph["graph_version"] and row.wsi_id==WSI
                key=(row.cell_topology,members);assert key not in observed_keys;observed_keys.add(key)
                degree={a:sum(linked(a,b) for b in members if a!=b) for a in members}
                edge_count=sum(degree.values())//2
                assert (len(members),edge_count) in [(2,1),(3,2),(3,3)]
                expected_topology="dyad" if len(members)==2 else ("open_path" if edge_count==2 else "triangle")
                assert row.cell_topology==expected_topology
                center=min(members) if expected_topology!="open_path" else next(a for a in members if degree[a]==2)
                assert center==row.enumeration_center and r["start"]<=center<r["end"]
                expected_ids=cell_ids[list(members)].tolist()
                assert list(row.cell_ids)==expected_ids
                expected_id="opp_"+hashlib.sha256(json.dumps([graph["graph_version"],row.cell_topology,expected_ids],sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
                assert row.opportunity_id==expected_id
                centroid=np.mean(points[list(members)],axis=0)
                assert row.center_x_um==centroid[0] and row.center_y_um==centroid[1]
                atom,status=s.atom(*centroid)
                assert row.atom_id==atom and row.support_status==status
                totals[(row.cell_topology,status)]+=1
                if status=="complete":expected_q[atom,topologies.index(row.cell_topology)]+=1
                if int(row.opportunity_id[4:12],16)%100003==0:
                    samples.append({"id":row.opportunity_id,"atom":atom,"topology":row.cell_topology,"center":centroid.tolist()})
                total_rows+=1;shard_count+=1
            print(json.dumps({"independent_opportunity_rows":total_rows}),flush=True)
        assert shard_count==r["opportunities"]==shard_receipt["opportunities"]
    assert sharded==set(expected_ranges)
    observed_q=pd.read_parquet(base/"opportunities/q_atom.parquet")
    assert len(observed_q)==len(s.atoms)*3
    assert not observed_q[["atom_id","cell_topology"]].duplicated().any()
    assert set(zip(observed_q.atom_id,observed_q.cell_topology))=={(i,t) for i in range(len(s.atoms)) for t in topologies}
    for row in observed_q.itertuples(index=False):assert row.q_atom==expected_q[row.atom_id,topologies.index(row.cell_topology)]
    for topology in topologies:
        record=receipt["totals"][topology]
        assert record["total"]==sum(totals[(topology,v)] for v in ("complete","invalid_support","input_unknown"))
        assert record["valid_atom"]==totals[(topology,"complete")]
        assert record["invalid_support"]==totals[(topology,"invalid_support")]
        assert record["input_unknown"]==totals[(topology,"input_unknown")]
    assert receipt["totals"]["dyad"]["total"]==graph["edge_count"]
    wedge=sum(int(d)*(int(d)-1)//2 for d in np.diff(ip))
    assert receipt["totals"]["open_path"]["total"]+3*receipt["totals"]["triangle"]["total"]==wedge
    assert receipt["opportunity_count"]==total_rows
    return save("realopportunities.json",{"passed":True,"graph_version":graph["graph_version"],
            "all_rows_independent_topology_ID_center_atom_verified":total_rows,
            "all_shards_unique_complete_center_coverage":len(sharded),"integer_q_atom_exact":True,
            "edge_wedge_conservation":True,"deterministic_direct_query_examples":samples,
            "O":None,"F":None,"color_reason":"cell_dictionary_not_frozen"})


def verify_realq():
    s=IndependentD();base=ROOT/"results"/RUN_ID;out=base/"selections"
    manifests=[json.loads(line) for line in (ROOT/"manifests"/RUN_ID/"selections/selection_manifests.jsonl").read_text().splitlines()]
    inverse=defaultdict(list)
    for sel in manifests:
        for t in sel["type_numerics"]:inverse[int(t)].append(sel["selection_id"])
    topologies=("dyad","open_path","triangle")
    q=np.zeros((len(s.atoms),3),np.int64)
    for row in pd.read_parquet(base/"opportunities/q_atom.parquet").itertuples(index=False):q[row.atom_id,topologies.index(row.cell_topology)]=row.q_atom
    expected_main=defaultdict(lambda:np.zeros((4,3),np.int64))
    expected_type=defaultdict(lambda:np.zeros((5,3),np.int64))
    expected_locus=defaultdict(lambda:np.zeros((2,3),np.int64))
    sub_conflicts=defaultdict(lambda:np.zeros((2,3),np.int64))
    for atom in range(len(s.atoms)):
        by_selection=defaultdict(list)
        for locus in s.members(atom):
            for sid in inverse[int(s.locus_types[locus])]:by_selection[sid].append(int(locus))
        for sid,loci in by_selection.items():
            types=Counter(int(s.locus_types[l]) for l in loci)
            state=0 if len(loci)==1 else 1 if len(types)==1 else 2
            expected_main[sid][state]+=q[atom]
            if any(v>1 for v in types.values()):sub_conflicts[sid][0]+=q[atom]
            if len(types)>1:sub_conflicts[sid][1]+=q[atom]
            for t,n in types.items():
                counts=expected_type[(sid,t)]
                counts[0]+=q[atom]
                counts[1 if n==1 else 2]+=q[atom]
                if len(types)>1:counts[3]+=q[atom]
                if len(loci)==1:counts[4]+=q[atom]
            for locus in loci:
                expected_locus[(sid,locus)][0]+=q[atom]
                if len(loci)==1:expected_locus[(sid,locus)][1]+=q[atom]
    totals=json.loads((base/"opportunities/opportunity_totals.json").read_text())
    ledger=pd.read_parquet(out/"selection_q_ledger.parquet")
    type_rows=pd.read_parquet(out/"selection_type_q.parquet")
    locus_rows=pd.read_parquet(out/"selection_locus_q.parquet")
    assert len(ledger)==7705*3
    for table in (ledger,type_rows,locus_rows):
        assert table.O.isna().all() and table.F.isna().all()
        assert table.O_F_reason.eq("cell_dictionary_not_frozen").all()
        assert table.source_complete.all() and table.wsi_id.eq(WSI).all()
    for row in ledger.itertuples(index=False):
        k=topologies.index(row.cell_topology);v=expected_main[row.selection_id][:,k]
        assert row.single_opportunities==v[0] and row.same_type_only_multi_opportunities==v[1] and row.cross_type_multi_opportunities==v[2]
        assert row.none_opportunities==totals[row.cell_topology]["valid_atom"]-v.sum()
        assert row.invalid_support_opportunities==totals[row.cell_topology]["invalid_support"]
        assert row.unknown_opportunities==totals[row.cell_topology]["input_unknown"]
        assert row.same_type_multiple_loci_opportunities==sub_conflicts[row.selection_id][0,k]
        assert row.different_type_conflict_opportunities==sub_conflicts[row.selection_id][1,k]
        assert row.Q==row.partial_Q==v[0]
    for row in type_rows.itertuples(index=False):
        k=topologies.index(row.cell_topology);v=expected_type[(row.selection_id,row.type_numeric)][:,k]
        assert row.footprint_union_opportunities==v[0] and row.single_type_unique_opportunities==v[1]
        assert row.same_type_ambiguous_opportunities==v[2] and row.cross_type_conflict_opportunities==v[3]
        assert row.Q==row.partial_Q==v[4]
        assert row.unique_Q_lost_to_coselection==v[1]-v[4]
        assert row.Q_at_least_100==(v[4]>=100)
        if row.background_status=="background_absent":assert row.Q==0 and row.Q_status=="background_absent"
    for row in locus_rows.itertuples(index=False):
        k=topologies.index(row.cell_topology);v=expected_locus[(row.selection_id,row.locus_id)][:,k]
        assert row.footprint_opportunities==v[0] and row.Q==row.partial_Q==v[1]
        assert row.nonunique_opportunities==v[0]-v[1]
    singles=pd.read_parquet(out/"single_type_q_7693x3.parquet")
    assert len(singles)==7693*3
    assert singles[["type_key","cell_topology"]].drop_duplicates().shape[0]==7693*3
    source=pd.read_parquet(out/"source_356_status.parquet")
    assert len(source)==356 and source.patient_id.is_unique
    return save("realq.json",{"passed":True,"selections":7705,"type_topology_rows":len(type_rows),
         "single_type_topology_rows":len(singles),"locus_topology_rows":len(locus_rows),"source_patients":len(source),
         "all_Q_and_conflict_counts_from_independent_O_CSR_regroup":True,"Q_threshold_100_unchanged":True,
         "all_real_O_F_null":True,"cell_dictionary_not_frozen":True,"same_type_multiple_loci_ambiguous":True})
