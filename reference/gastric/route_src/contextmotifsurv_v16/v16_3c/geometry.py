"""Exact frozen geometry replay and the single registered role revision.

All original segments and regions are read-only.  The old primitive is copied
from V16-3B solely to expose its exact per-region-pair state token; old files
remain unchanged.  New role assignment uses pair counts and retained edges.
"""
from collections import defaultdict, OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
from ..v16_3 import spatial as s
from ..v16_3b.multi import interface_metadata, candidate_index, ROLE_NAMES
from ..v16_3b.support_sources import SourceDiagnostics, boundary_neighborhood_bits
PX, AREA, RADIUS = s.PX, s.AREA, s.WIDTH_PIXELS
AXIS = np.arange(PX, dtype=np.float64)+.5

def _patch_geometry_old(mask, row, column, patch_region, patch_state, segments, interfaces, clear):
    """Pure complete-patch primitive for independent direct-segment oracles.

    ``row`` and ``column`` are patch-grid coordinates; ``segments`` may contain
    all segments (or a conservatively indexed subset).  Pair count arrays are
    saturated at two, since only 0/1/>=2 are used by the diagnostic contract.
    ``host`` is a production component ID, -1 for no interface and -2 for multi.
    No counterfactual host is produced.
    """
    mask = np.asarray(mask, dtype=bool)
    clear = np.asarray(clear, dtype=bool)
    if mask.shape != (PX, PX) or clear.shape != mask.shape:
        raise ValueError("a complete registered 224-square patch is required")
    metadata = interface_metadata(interfaces)
    source = segments.itertuples(index=False) if isinstance(segments, pd.DataFrame) else segments
    pairs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for segment in source:
        component = int(segment.interface_id)
        a, b, state_token = metadata[component]
        if int(patch_region) not in (a, b):
            continue
        if segment.x0_px == segment.x1_px:
            key = (0, int(segment.x0_px))
            interval = (min(segment.y0_px, segment.y1_px), max(segment.y0_px, segment.y1_px))
        elif segment.y0_px == segment.y1_px:
            key = (1, int(segment.y0_px))
            interval = (min(segment.x0_px, segment.x1_px), max(segment.x0_px, segment.x1_px))
        else:
            raise ValueError("production shared boundaries must be axis aligned")
        pairs[(min(a, b), max(a, b), state_token)][key][component].append(interval)
    host = np.full(mask.shape, -1, dtype=np.int32)
    state_host = np.full(mask.shape, -1, dtype=np.int16)
    pair_count = np.zeros(mask.shape, dtype=np.uint8)
    fragmented_pair_count = np.zeros(mask.shape, dtype=np.uint8)
    ys, xs = int(row) * PX + AXIS, int(column) * PX + AXIS
    for (_, _, state_token), lines in pairs.items():
        pair_host = np.full(mask.shape, -1, dtype=np.int32)
        for (horizontal, location), components in lines.items():
            along, across = (xs, ys) if horizontal else (ys, xs)
            ids = np.asarray(sorted(components), dtype=np.int32)
            distances = np.full((len(ids), PX), np.inf)
            for k, component in enumerate(ids):
                for start, stop in components[int(component)]:
                    np.minimum(distances[k], np.maximum(np.maximum(start - along, along - stop), 0), out=distances[k])
            across2 = (across - location) ** 2
            for _ in range(min(2, len(ids))):
                nearest = np.argmin(distances, axis=0)
                minimum = distances[nearest, np.arange(PX)]
                line_ids = ids[nearest]
                hit = minimum[:, None] ** 2 + across2[None, :] <= RADIUS ** 2
                candidate_ids = np.broadcast_to(line_ids[:, None], mask.shape)
                if horizontal:
                    hit, candidate_ids = hit.T, candidate_ids.T
                hit &= mask
                conflict = hit & (pair_host >= 0) & (pair_host != candidate_ids)
                empty = hit & (pair_host == -1)
                pair_host[empty] = candidate_ids[empty]
                pair_host[conflict] = -2
                distances[nearest, np.arange(PX)] = np.inf
        hit = pair_host != -1
        conflict = hit & (host != -1)
        empty = hit & (host == -1)
        host[empty] = pair_host[empty]
        host[conflict] = -2
        pair_count[hit] = np.minimum(pair_count[hit] + 1, 2)
        fragmented = pair_host == -2
        fragmented_pair_count[fragmented] = np.minimum(fragmented_pair_count[fragmented] + 1, 2)
        state_conflict = hit & (state_host >= 0) & (state_host != state_token)
        state_host[hit & (state_host == -1)] = state_token
        state_host[state_conflict] = -2
    interior = mask & clear & (host == -1)
    interface = mask & (host >= 0)
    multi = mask & (host == -2)
    other = mask & ~(interior | interface | multi)
    tokens = np.zeros(mask.shape, dtype=np.uint16)
    tokens[other], tokens[multi] = 1, 2
    tokens[interior] = 10 + int(patch_state)
    # State-pair token is already tracked exactly per hit and does not require
    # allocating a lookup up to the largest WSI interface ID for each patch.
    tokens[interface] = state_host[interface]
    state_pair_count = np.where(state_host == -1, 0, np.where(state_host == -2, 2, 1)).astype(np.uint8)
    different = multi & (pair_count >= 2)
    result = {
        "tokens": tokens, "host": host, "state_host": state_host,
        "region_pair_count": pair_count, "state_pair_count": state_pair_count,
        "fragmented_pair_count": fragmented_pair_count,
        "interior": interior, "interface": interface,
        "exclusion_multi": multi, "exclusion_outer_other": other,
        "multi_same_region_pair": multi & (pair_count == 1),
        "multi_different_region_pairs": different,
        "multi_same_state_pair": multi & (state_pair_count == 1),
        "multi_different_state_pairs": multi & (state_pair_count >= 2),
        "different_pairs_any_pair_fragmented": different & (fragmented_pair_count >= 1),
        "different_pairs_multiple_pairs_fragmented": different & (fragmented_pair_count >= 2),
    }
    return result


def retained_boundary_near(valid, invalid_source_bits, core, radius=RADIUS):
    """Pure joint-edge implementation; zero output for no retained edges.

    A retained carrier must itself be invalid and not closed-background (6).
    Exposed edges are still extracted from the full unchanged D.
    """
    sources=np.asarray(invalid_source_bits,dtype=np.uint8)
    valid=np.asarray(valid,dtype=bool)
    retained=((~valid)&(sources!=6)).astype(np.uint8)
    return boundary_neighborhood_bits(valid,retained,core,radius)!=0


class RetainedBoundaryCache(SourceDiagnostics):
    """Read-only exact reuse of 3B source OR-neighborhood tiles.

    Each retained actual edge carries one of bits 1|8|16|32|64=121.
    Existence of a retained edge within radius distributes over this union.
    Neither old cache creation nor cache mutation is permitted here.
    """
    def __init__(self, prepared, source_dir):
        super().__init__(prepared,output_dir=None)
        self.source_dir=Path(source_dir)
        # Patch traversal is row-major; retain two complete tile rows so the
        # four patch rows within a source tile reuse the same compressed read.
        # This is a bounded uint8 slab, never a full-canvas float buffer.
        self.tile_cache_limit=2*((prepared.support.shape[1]+self.tile-1)//self.tile)

    def _prepare(self):
        if self._ready:return
        if not (self.source_dir/'topology_components.npz').is_file():
            raise FileNotFoundError(self.source_dir/'topology_components.npz')
        # The old loader reads complete topology files and has no write path
        # when both mandatory files exist. This also validates acquisition.
        if not (self.source_dir/'source_definitions.json').is_file():
            raise FileNotFoundError(self.source_dir/'source_definitions.json')
        self.output_dir=self.source_dir
        super()._prepare()
        self.output_dir=None

    def _tile_bits(self, ty, tx):
        key=(ty,tx)
        if key not in self._tiles:
            path=self.source_dir/f'source_bits_y{ty:06d}_x{tx:06d}.npz'
            with np.load(path,allow_pickle=False) as saved:self._tiles[key]=saved['bits']
            while len(self._tiles)>self.tile_cache_limit:self._tiles.popitem(last=False)
        self._tiles.move_to_end(key)
        return self._tiles[key]

    def patch_clear(self,index):
        bits=self.patch_bits(index)
        return (bits&121)==0


def patch_geometry_v3(mask,row,column,patch_region,patch_state,segments,interfaces,
                      retained_clear,old_clear=None):
    if old_clear is None:old_clear=np.zeros_like(mask,dtype=bool)
    old=_patch_geometry_old(mask,row,column,patch_region,patch_state,segments,interfaces,old_clear)
    old_tokens=old['tokens']
    tokens=old_tokens.copy()
    gained_interface=old['multi_same_region_pair']
    gained_interior=old['exclusion_outer_other']&retained_clear
    tokens[gained_interface]=old['state_host'][gained_interface]
    tokens[gained_interior]=10+int(patch_state)
    # Original Core and all other positions must be preserved. In particular
    # retained boundary clearance does not constrain interface or multi.
    allowed=gained_interface|gained_interior
    if np.any((tokens!=old_tokens)&~allowed) or np.any((tokens>0)!=mask):
        raise RuntimeError('unexpected v3 role or support transition')
    result={**old,'tokens':tokens,'old_tokens':old_tokens,
            'added_interior':gained_interior,'added_interface':gained_interface}
    result.update(interior=(tokens>=10)&(tokens<100),interface=tokens>=100,
                  exclusion_multi=tokens==2,exclusion_outer_other=tokens==1)
    return result
