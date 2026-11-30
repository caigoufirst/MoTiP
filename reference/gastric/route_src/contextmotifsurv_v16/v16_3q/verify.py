"""Independent Q evidence audit; raw cached D, integer oracles, no SQLite.

The nearest-point oracle ranks every x score using Python integers, reduces
all occupied squares by row, and checks every row. It shares no candidate
search or atom pruning implementation with production. Real graph checks
visit every unordered pair; motif checks reconstruct every full adjacency.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import label

NAMESPACE = "v16_3q_region_point_motif_v1"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _key(prefix, value):
    return prefix + hashlib.sha256(_json(value).encode()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def exhaustive_mask(mask, x0, y0, area, mx, my):
    """Literal pixel-by-pixel Python integer oracle, used by tiny fixtures."""
    candidates = []
    for yy, xx in np.argwhere(mask).tolist():
        x, y = int(x0) + xx, int(y0) + yy
        score = ((2*x+1)*int(area)-int(mx))**2 + ((2*y+1)*int(area)-int(my))**2
        candidates.append((score, y, x))
    best = min(candidates)
    return (*best, sum(v[0] == best[0] for v in candidates))


def all_pixel_rank_oracle(mask, x0, y0, area, mx, my):
    """Exact exhaustive row reduction, including every real D square.

    Each x score is explicitly evaluated as a Python integer, including
    non-minimizing positions. Equal scores share an exact integer rank.
    The mask is inspected at all columns; there is no nearest-two search,
    float coordinate grid, bbox rejection, or overflow-sized vector product.
    """
    area, mx, my, x0, y0 = map(int, (area, mx, my, x0, y0))
    scores = [((2*(x0+x)+1)*area-mx)**2 for x in range(mask.shape[1])]
    distinct = sorted(set(scores))
    lookup = {score: rank for rank, score in enumerate(distinct)}
    ranks = np.asarray([lookup[score] for score in scores], np.int64)
    ranked = np.where(mask, ranks[None, :], len(distinct))
    minimum = ranked.min(axis=1)
    best, ties = None, 0
    for yy in np.flatnonzero(minimum < len(distinct)):
        yy = int(yy)
        rank = int(minimum[yy])
        xx = np.flatnonzero(mask[yy] & (ranks == rank))
        score = distinct[rank] + ((2*(y0+yy)+1)*area-my)**2
        candidate = (score, y0+yy, x0+int(xx[0]))
        if best is None or score < best[0]:
            best, ties = candidate, len(xx)
        elif score == best[0]:
            best, ties = min(best, candidate), ties + len(xx)
    if best is None:
        raise ValueError("Empty D mask")
    return (*best, ties)


def independent_bbox_lower_bound(atom, area, mx, my):
    """Clamped rational point to closed pixel-center rectangle, exact."""
    center = [Fraction(int(mx), int(area)), Fraction(int(my), int(area))]
    lows = [2*int(atom['x0_px'])+1, 2*int(atom['y0_px'])+1]
    highs = [2*int(atom['x1_px'])-1, 2*int(atom['y1_px'])-1]
    nearest = [max(Fraction(lo), min(Fraction(hi), value))
               for value, lo, hi in zip(center, lows, highs)]
    squared = sum((value-target)**2 for value, target in zip(center, nearest)) * int(area)**2
    _require(squared.denominator == 1, "Noninteger bbox score")
    return squared.numerator


class IndependentFrozenD:
    """Read packed D and assign source patches independently of ParentSupport."""
    def __init__(self, task):
        from ..v16_3.spatial import PackedSupport
        self.task = dict(task)
        self.packed = PackedSupport.open(task['acquisition_dir'])
        self.mapping = pq.read_table(task['parent_patch_mapping']).to_pylist()
        self.regions = pq.read_table(Path(task['parent_region_dir'])/'regions.parquet').to_pylist()
        self.origin = tuple(int(Fraction(str(v))*2) for v in self.packed.origin)
        _require(all(Fraction(str(v))*2 == o for v, o in zip(self.packed.origin, self.origin)), 'Origin lattice')
        self.lookup = {(int(r['global_grid_row']), int(r['global_grid_column'])): r for r in self.mapping}
        _require(len(self.lookup) == len(self.mapping), 'Duplicate source patch grid')
        self.by_parent = defaultdict(list)
        for row in self.mapping:
            self.by_parent[int(row['region_id'])].append(row)
        self.region_lookup = {int(r['region_id']): r for r in self.regions}
        _require(set(self.by_parent) == set(self.region_lookup), 'Source parent identities')
        self._cached = lru_cache(maxsize=32)(self._read_global)

    def _read_global(self, y0, y1, x0, x1):
        ox, oy = self.origin
        d = self.packed.read(y0-oy, y1-oy, x0-ox, x1-ox)
        parents = np.full(d.shape, -1, np.int64)
        for yy in range((y0-oy)//224, (y1-1-oy)//224+1):
            for xx in range((x0-ox)//224, (x1-1-ox)//224+1):
                row = self.lookup.get((yy, xx))
                if row is None:
                    continue
                sy = slice(max(y0, oy+yy*224)-y0, min(y1, oy+(yy+1)*224)-y0)
                sx = slice(max(x0, ox+xx*224)-x0, min(x1, ox+(xx+1)*224)-x0)
                parents[sy, sx] = np.where(d[sy, sx], int(row['region_id']), -1)
        _require(np.array_equal(d, parents >= 0), 'Packed D patch mapping completeness')
        return parents

    def read_global(self, y0, y1, x0, x1):
        return self._cached(int(y0), int(y1), int(x0), int(x1))

    def patch_masks(self, parent):
        ox, oy = self.origin
        for row in sorted(self.by_parent[int(parent)], key=lambda r: (int(r['global_grid_row']), int(r['global_grid_column']))):
            rr, cc = int(row['global_grid_row']), int(row['global_grid_column'])
            yield self.packed.patch(rr, cc), ox+224*cc, oy+224*rr, row


def _shape(bits):
    return ('dyad' if sum(bits) else 'disconnected') if len(bits) == 1 else (
        'triangle' if sum(bits) == 3 else 'open_path' if sum(bits) == 2 else 'disconnected')


def _roles(bits, order):
    matrix = np.zeros((order, order), np.int8)
    for (a, b), bit in zip(itertools.combinations(range(order), 2), bits):
        matrix[a, b] = matrix[b, a] = bit
    if order == 2:
        return ['dyad_endpoint']*2
    if sum(bits) == 3:
        return ['triangle_vertex']*3
    return ['path_center' if d == 2 else 'path_endpoint' for d in matrix.sum(axis=1)]


@lru_cache(maxsize=32768)
def independent_type(states, bits, state_schema):
    order = len(states)
    matrix = [[0]*order for _ in range(order)]
    for (i, j), edge in zip(itertools.combinations(range(order), 2), bits):
        matrix[i][j] = matrix[j][i] = int(edge)
    choices = []
    for relabel in itertools.permutations(range(order)):
        choices.append((tuple(int(states[i]) for i in relabel),
                        tuple(matrix[relabel[i]][relabel[j]] for i in range(order) for j in range(i+1, order))))
    colors, canonical_edges = sorted(choices)[0]
    payload = {'namespace': NAMESPACE, 'graph_contract': 'radius_224um_point_proximity_v1',
               'representative_contract': 'region_nearest_area_centroid_D_pixel_v1', 'radius_um': 224,
               'state_schema': str(state_schema), 'node_count': order, 'shape': _shape(canonical_edges),
               'states': list(colors), 'roles': _roles(canonical_edges, order),
               'pair_relations': [[i, j, 'point_proximity' if bit else 'none']
                                  for (i, j), bit in zip(itertools.combinations(range(order), 2), canonical_edges)]}
    return _key('qtype_', payload), _json(payload)


def synthetic_fixtures():
    from . import points, graph, catalogue
    cases = []
    for encoded in range(1, 512):
        mask = np.asarray([(encoded >> i) & 1 for i in range(9)], bool).reshape(3, 3)
        y, x = np.nonzero(mask)
        area = len(x)
        for x0, y0 in [(0, 0), (-10**12, 10**12)]:
            mx = sum(2*(x0+int(v))+1 for v in x)
            my = sum(2*(y0+int(v))+1 for v in y)
            expected = exhaustive_mask(mask, x0, y0, area, mx, my)
            _require(points.nearest_mask(mask, x0, y0, area, mx, my) == expected, 'Exhaustive nearest fixture')
            _require(all_pixel_rank_oracle(mask, x0, y0, area, mx, my) == expected, 'Rank oracle fixture')
            cases.append(expected[0])
    named = {
        'concave': np.asarray([[1,1,1,1,1], [1,0,0,0,0], [1,0,0,0,0], [1,1,1,1,1]], bool),
        'hole': np.asarray([[1,1,1,1,1], [1,0,0,0,1], [1,0,0,0,1], [1,1,1,1,1]], bool),
        'separated_fragments': np.asarray([[1,1,0,0,0,1], [1,1,0,0,0,1]], bool),
        'four_way_tie': np.ones((2,2), bool),
    }
    named_results = []
    for name, mask in named.items():
        yy, xx = np.nonzero(mask)
        area, mx, my = len(xx), sum(2*int(x)+1 for x in xx), sum(2*int(y)+1 for y in yy)
        expected = exhaustive_mask(mask, 0, 0, area, mx, my)
        _require(points.nearest_mask(mask, 0, 0, area, mx, my) == expected, name)
        named_results.append({'case': name, 'score': str(expected[0]), 'y': expected[1], 'x': expected[2], 'ties': expected[3]})
    mask = named['separated_fragments']
    area = 10**22+7
    x0, y0, mx, my = 10**15, -10**15, area*(2*10**15+1)+area//3, area*(-2*10**15+1)+area//5
    expected = exhaustive_mask(mask, x0, y0, area, mx, my)
    _require(expected[0] > 2**63 and points.nearest_mask(mask, x0, y0, area, mx, my) == expected, 'Integer overflow fixture')
    large_integer_score = str(expected[0])
    box_cases = 0
    for area, mx, my in [(7, -11, 93), (10**25+9, 10**50+17, -10**49), (4, 8, 8)]:
        atom = dict(x0_px=-3, y0_px=0, x1_px=5, y1_px=7)
        _require(points.bbox_lower_bound(atom, area, mx, my) == independent_bbox_lower_bound(atom, area, mx, my), 'BBox exact fixture')
        box_cases += 1
    coords = [(0,0), (448,0), (447,0), (449,0), (-448,0), (0,448), (0,449), (268,358)]
    expected_pairs = [(i,j,(a[0]-b[0])**2+(a[1]-b[1])**2) for (i,a),(j,b) in itertools.combinations(enumerate(coords),2)
                      if (a[0]-b[0])**2+(a[1]-b[1])**2 <= 448**2]
    _require(graph.radius_pairs(coords) == expected_pairs, 'Radius threshold and neighboring sides')
    graph_count, tuple_count = 0, 0
    ids = [3, 7, 19, 31, 58]
    possible = list(itertools.combinations(ids, 2))
    for encoded in range(1 << len(possible)):
        edges = {pair for i, pair in enumerate(possible) if encoded & (1 << i)}
        expected = {}
        for order in (2, 3):
            for subset in itertools.combinations(ids, order):
                shape = _shape([int(pair in edges) for pair in itertools.combinations(subset, 2)])
                if shape != 'disconnected':
                    expected[subset] = shape
        actual = list(catalogue.iter_induced_tuples(ids, edges))
        _require(len(dict(actual)) == len(actual) and dict(actual) == expected, 'Complete small graph combination oracle')
        graph_count += 1
        tuple_count += len(expected)
    type_cases = 0
    for order in (2,3):
        pairs = list(itertools.combinations(range(order),2))
        for states in itertools.product([0,1,19], repeat=order):
            for bits in itertools.product([0,1], repeat=len(pairs)):
                if _shape(bits) == 'disconnected':
                    continue
                expected_key, expected_json = independent_type(states,bits,'fixture_frozen_S')
                actual = catalogue.canonical_type(states,bits,'fixture_frozen_S')
                _require((actual['type_key'],actual['canonical_json']) == (expected_key,expected_json), 'Concrete S and role canonicalization')
                type_cases += 1
    return {'status':'complete', 'all_nonempty_3x3_masks_with_translated_coordinates':len(cases),
            'named_geometry_cases':named_results, 'large_integer_score':large_integer_score,
            'bbox_fixtures':box_cases, 'threshold_pair_cases':len(list(itertools.combinations(coords,2))),
            'all_five_node_simple_graphs':graph_count, 'small_graph_connected_instances':tuple_count,
            'concrete_S_canonical_cases':type_cases}


def verify_points(task, slide):
    slide = Path(slide)
    nodes = pq.read_table(slide/'nodes.parquet').to_pylist()
    atoms = pq.read_table(Path(task['o_output_dir'])/'support/atoms.parquet').to_pylist()
    fragments = pq.read_table(Path(task['o_output_dir'])/'support/fragments.parquet').to_pylist()
    factors = _read(Path(task['o_output_dir'])/'support/factorization.json')
    evidence = pq.read_table(slide/'evidence.parquet').to_pylist()
    source = IndependentFrozenD(task)
    parent_atoms, atom_fragments, ev = defaultdict(list), defaultdict(list), {}
    for row in atoms:
        parent_atoms[int(row['region_id'])].append(row)
    for row in fragments:
        atom_fragments[int(row['atom_id'])].append(int(row['area_px']))
    for row in evidence:
        key = (int(row['parent_id']),int(row['atom_id']))
        _require(key not in ev, 'Duplicate atom evidence')
        ev[key] = row
    _require(len(nodes) == int(task['expected_parents']) == len(source.by_parent), 'Full parent cardinality')
    _require({int(n['node_id']) for n in nodes} == set(parent_atoms) == set(source.by_parent), 'Node parent identity')
    _require(len({n['node_key'] for n in nodes}) == len(nodes), 'Unique node keys')
    _require(len({(n['rep_x_px'],n['rep_y_px']) for n in nodes}) == len(nodes), 'Distinct representative points')
    _require(len({n['patch_id'] for n in nodes}) == len(nodes), 'At most one representative per fixed 112um patch')
    _require(len(ev) == len(atoms), 'Every source atom has prune/visit evidence')
    bx, by = int(factors['base_x']), int(factors['base_y'])
    visited, pruned, scan_area, fragment_cases = 0, 0, 0, 0
    for node in nodes:
        parent = int(node['node_id'])
        aa = parent_atoms[parent]
        area = sum(int(a['area_px']) for a in aa)
        mx, my = (sum(int(a[name]) for a in aa) for name in ['x_moment2','y_moment2'])
        _require((area,mx,my) == (int(node['area_px']),int(node['x_moment2']),int(node['y_moment2'])), 'Parent atom moments')
        _require(area == int(source.region_lookup[parent]['effective_support_pixels']), 'Parent source area')
        state = int(source.region_lookup[parent]['final_global_state'])
        _require(int(node['state']) == int(node['S']) == state, 'Concrete frozen S identity')
        _require(all(int(r['final_global_state']) == state for r in source.by_parent[parent]), 'Patch S identity')
        _require(sorted(node['parent_patch_ids']) == sorted(r['patch_id'] for r in source.by_parent[parent]), 'All source patch refs')
        _require(sorted(map(int,node['parent_atom_ids'])) == sorted(int(a['atom_id']) for a in aa), 'All source atom refs')
        _require(int(node['parent_id']) == int(node['region_id']) == parent, 'Original parent retained')
        _require(node['node_key'] == _key('qnode_',[NAMESPACE,str(task['wsi_id']),parent]), 'Node key contract')
        x,y,score = int(node['rep_x_px']),int(node['rep_y_px']),int(node['best_score'])
        _require(int(source.read_global(y,y+1,x,x+1)[0,0]) == parent, 'Representative belongs to exact own D')
        _require(score == ((2*x+1)*area-mx)**2+((2*y+1)*area-my)**2, 'Representative exact score')
        _require([node['rep_x_um'],node['rep_y_um']] == [(x+.5)/2,(y+.5)/2], 'Exact pixel-center units')
        patch = source.lookup[((y-source.origin[1])//224,(x-source.origin[0])//224)]
        _require((node['patch_id'],int(node['patch_index'])) == (patch['patch_id'],int(patch['patch_index'])), 'Representative patch provenance')
        best,ties,chosen_atom = None,0,None
        for atom in aa:
            aid = int(atom['atom_id']); record = ev[(parent,aid)]
            lower = independent_bbox_lower_bound(atom,area,mx,my)
            _require(lower == int(record['lower_bound']), 'Independent exact bbox lower bound')
            _require(bool(record['visited']) != bool(record['pruned']), 'Visit/prune complement')
            if record['pruned']:
                _require(lower > score and record['candidate_score'] is None, 'Only strictly larger lower bounds pruned')
                pruned += 1
                continue
            cx,cy = bx+448*int(atom['cell_i']),by+448*int(atom['cell_j'])
            mask = source.read_global(cy,cy+448,cx,cx+448) == parent
            column_counts,row_counts = mask.sum(axis=0),mask.sum(axis=1)
            actual_area = int(column_counts.sum())
            actual_mx = sum(int(n)*(2*(cx+i)+1) for i,n in enumerate(column_counts))
            actual_my = sum(int(n)*(2*(cy+i)+1) for i,n in enumerate(row_counts))
            _require((actual_area,actual_mx,actual_my) == (int(atom['area_px']),int(atom['x_moment2']),int(atom['y_moment2'])), 'Visited atom real D area/moments')
            answer = all_pixel_rank_oracle(mask,cx,cy,area,mx,my)
            _require(answer == (int(record['candidate_score']),int(record['candidate_y_px']),int(record['candidate_x_px']),int(record['tie_count'])), 'Independent visited atom optimal candidate/ties')
            if best is None or answer[0] < best[0]:
                best,ties,chosen_atom = answer[:3],answer[3],aid
            elif answer[0] == best[0]:
                ties += answer[3]
                if answer[:3] < best:
                    best,chosen_atom = answer[:3],aid
            if aid == int(node['atom_id']):
                component,ncomponent = label(mask,structure=np.asarray([[0,1,0],[1,1,1],[0,1,0]]))
                sizes = np.bincount(component.ravel())[1:]
                chosen_size = int(sizes[int(component[y-cy,x-cx])-1])
                _require(sorted(map(int,sizes)) == sorted(atom_fragments[aid]), 'Chosen atom local fragment exact areas')
                _require(chosen_size == int(node['atom_fragment_area_px']) and int(ncomponent) == int(node['atom_fragment_count']), 'Chosen fragment diagnostic')
                _require(node['atom_fragment_fraction'] == chosen_size/actual_area and node['atom_fragment_parent_area_fraction'] == chosen_size/area, 'Fragment denominator semantics')
                fragment_cases += 1
            visited += 1; scan_area += actual_area
        _require((score,y,x) == best and ties == int(node['tie_count']) and chosen_atom == int(node['atom_id']), 'Global optimal candidate, exact tie and atom selection')
    selected = defaultdict(list)
    selected[max(nodes,key=lambda n:(int(n['area_px']),-int(n['node_id'])))['node_id']].append('maximum_area_parent')
    selected[max(nodes,key=lambda n:(Fraction(int(n['best_score']),int(n['area_px'])**2),-int(n['node_id'])))['node_id']].append('maximum_projection_parent')
    selected[min(int(n['node_id']) for n in nodes)].append('minimum_parent_id')
    node_lookup = {int(n['node_id']):n for n in nodes}
    full = []
    for parent,reasons in sorted(selected.items()):
        node = node_lookup[parent]
        area,mx,my = (int(node[name]) for name in ['area_px','x_moment2','y_moment2'])
        best,ties,actual_area,actual_mx,actual_my,patches = None,0,0,0,0,0
        for mask,cx,cy,patch in source.patch_masks(parent):
            counts_x,counts_y = mask.sum(axis=0),mask.sum(axis=1)
            actual_area += int(counts_x.sum())
            actual_mx += sum(int(n)*(2*(cx+i)+1) for i,n in enumerate(counts_x))
            actual_my += sum(int(n)*(2*(cy+i)+1) for i,n in enumerate(counts_y))
            if mask.any():
                answer = all_pixel_rank_oracle(mask,cx,cy,area,mx,my)
                if best is None or answer[0] < best[0]: best,ties = answer[:3],answer[3]
                elif answer[0] == best[0]: best,ties = min(best,answer[:3]),ties+answer[3]
            patches += 1
        _require((actual_area,actual_mx,actual_my) == (area,mx,my), 'Independent full-parent raw D area/moments')
        _require(best == (int(node['best_score']),int(node['rep_y_px']),int(node['rep_x_px'])) and ties == int(node['tie_count']), 'Independent full-parent exhaustive representative')
        full.append({'parent_id':parent,'selection_reasons':reasons,'all_D_pixels_examined':actual_area,'all_source_patches':patches,'best_score':str(best[0]),'y_px':best[1],'x_px':best[2],'tie_count':ties,'area_and_moments_exact':True})
        print(task['wsi_id'],'independent full-parent oracle',parent,actual_area,flush=True)
    return {'status':'complete','nodes':len(nodes),'source_atoms':len(atoms),'source_area_px':sum(int(n['area_px']) for n in nodes),
            'visited_atoms_independently_exhausted':visited,'pruned_atoms_exact_lower_bound_checked':pruned,'visited_atom_D_pixels_examined':scan_area,
            'chosen_atom_fragment_checks':fragment_cases,'patch_point_injectivity_verified':True,
            'full_parent_oracles':full,'oracle':'all-D exact Python-integer x-score rank with exhaustive mask row reduction; no atom pruning'},source


def verify_graph(slide, task):
    slide = Path(slide)
    nodes = pq.read_table(slide/'nodes.parquet').to_pylist()
    edges = pq.read_table(slide/'edges.parquet').to_pylist()
    nodes.sort(key=lambda n:int(n['node_id']))
    ids = [int(n['node_id']) for n in nodes]
    coords = np.asarray([[n['rep_x_px'],n['rep_y_px']] for n in nodes],np.int64)
    max_dx,max_dy = (int(coords[:,axis].max())-int(coords[:,axis].min()) for axis in (0,1))
    _require(max_dx**2+max_dy**2 < 2**63, 'All-pair int64 safety proof')
    expected,checked = {},0
    for begin in range(0,len(nodes),128):
        block = coords[begin:begin+128]
        delta = block[:,None,:]-coords[None,:,:]
        d2 = delta[:,:,0]**2+delta[:,:,1]**2
        for local in range(len(block)):
            i = begin+local
            for j in np.flatnonzero(d2[local,i+1:] <= 448**2)+i+1:
                expected[(ids[i],ids[int(j)])] = int(d2[local,j])
            checked += len(nodes)-i-1
    actual = {(int(e['a']),int(e['b'])):int(e['distance_sq_px']) for e in edges}
    _require(len(actual) == len(edges) and actual == expected, 'Every unordered pair integer radius oracle')
    lookup = {int(n['node_id']):n for n in nodes}
    adjacency = defaultdict(set)
    for e in edges:
        a,b = int(e['a']),int(e['b'])
        adjacency[a].add(b); adjacency[b].add(a)
        _require(e['relation'] == 'point_proximity' and e['edge_key'] == _key('qedge_',[NAMESPACE,str(task['wsi_id']),[a,b]]),'Edge contract/key')
        _require(e['same_S'] == (lookup[a]['state'] == lookup[b]['state']) and e['different_S'] != e['same_S'],'S edge attributes')
        _require([e['x_a_px'],e['y_a_px'],e['x_b_px'],e['y_b_px']] == [*coords[ids.index(a)].tolist(),*coords[ids.index(b)].tolist()],'Edge coordinate provenance')
        _require(math.isclose(e['distance_um'],math.sqrt(actual[(a,b)])/2,rel_tol=1e-14),'Distance description')
    stored_ids = np.load(slide/'node_ids.npy')
    offsets,neighbors = np.load(slide/'row_offsets.npy'),np.load(slide/'neighbors.npy')
    _require(stored_ids.tolist() == ids and len(offsets) == len(ids)+1 and int(offsets[0]) == 0 and int(offsets[-1]) == 2*len(edges),'Graph CSR shape')
    for i,parent in enumerate(ids):
        actual_neighbors = [ids[int(p)] for p in neighbors[int(offsets[i]):int(offsets[i+1])]]
        _require(actual_neighbors == sorted(adjacency[parent]),'Full symmetric CSR adjacency')
        _require(int(lookup[parent]['degree']) == len(adjacency[parent]) <= 24,'Degree and verified patch geometry bound')
    wedges = sum(len(adjacency[p])*(len(adjacency[p])-1)//2 for p in ids)
    return {'status':'complete','unordered_pairs_checked':checked,'edges':len(edges),'nonedges':checked-len(edges),
            'max_degree':max(map(len,adjacency.values()),default=0),'isolates':sum(not adjacency[p] for p in ids),'wedges':wedges,
            'all_pair_int64_max_possible_squared_distance':max_dx**2+max_dy**2},nodes,edges


def _instance_rows(folder):
    receipt = _read(Path(folder)/'complete.json')
    rows = []
    for shard in receipt['instance_shards']:
        part = pq.read_table(shard['file']).to_pylist()
        _require(len(part) == int(shard['rows']), 'Shard committed row count')
        _require(_key('',part) == shard['logical_sha256'], 'Committed shard logical binding')
        _require(hashlib.sha256(Path(shard['file']).read_bytes()).hexdigest() == shard['sha256'], 'Committed shard bytes binding')
        rows.extend(part)
    _require(len(rows) == int(receipt['instances']), 'All committed instances present')
    return rows


def _csr(folder, prefix, value_name, keys, expected):
    offsets = np.load(Path(folder)/(prefix+'_offsets.npy'))
    values = np.load(Path(folder)/(value_name+'.npy'))
    _require(len(offsets) == len(keys)+1 and int(offsets[0]) == 0 and int(offsets[-1]) == len(values), 'Source CSR sizes '+prefix)
    _require(bool(np.all(offsets[1:] >= offsets[:-1])), 'Source CSR monotonic '+prefix)
    for i,key in enumerate(keys):
        _require(values[int(offsets[i]):int(offsets[i+1])].tolist() == list(expected.get(key,())), 'Source CSR values '+prefix)


def verify_catalogue(task, slide, nodes, edge_rows, source):
    from .api import SourceMembershipQuery
    slide = Path(slide); folder = slide/'catalogue'
    receipt = _read(folder/'complete.json')
    graph = _read(slide/'graph_complete.json')
    _require(receipt['status'] == 'complete' and receipt['support_role'] == 'source_region_union' and receipt['cell_carrier_defined'] is False, 'Source support semantics')
    _require(all(receipt[name] is None for name in ['Q','O','F']), 'Cell measurements outside scope')
    rows = _instance_rows(folder)
    nmap = {int(n['node_id']):n for n in nodes}
    edges = {(int(e['a']),int(e['b'])):e for e in edge_rows}
    atoms = {int(a['atom_id']):a for a in pq.read_table(Path(task['o_output_dir'])/'support/atoms.parquet').to_pylist()}
    parent_atoms = {p:sorted(a for a,v in atoms.items() if int(v['region_id']) == p) for p in nmap}
    types = pq.read_table(folder/'types.parquet').to_pylist()
    tmap = {row['type_key']:row for row in types}
    _require(len(tmap) == len(types) and [int(t['type_numeric']) for t in types] == list(range(len(types))), 'Unique dense types')
    seen, keys, shape_counts = set(),set(),Counter()
    parent_instances,parent_types,type_parents = defaultdict(list),defaultdict(set),defaultdict(set)
    instance_parents,type_counts = {},Counter()
    instance_types,instance_keys = [],[]
    for iid,row in enumerate(rows):
        parents = tuple(map(int,row['parent_ids']))
        _require(int(row['instance_id']) == iid and parents == tuple(sorted(parents)) and len(set(parents)) == len(parents), 'Dense IDs/sorted distinct parents')
        _require(parents not in seen and row['instance_key'] not in keys,'Unique unordered instance set/key')
        seen.add(parents); keys.add(row['instance_key'])
        _require(row['node_ids'] == list(parents) and row['node_keys'] == [nmap[p]['node_key'] for p in parents], 'Actual source parent/node references')
        pairs = list(itertools.combinations(parents,2))
        bits = tuple(int(pair in edges) for pair in pairs)
        shape = _shape(bits)
        _require(shape != 'disconnected' and row['shape'] == shape and int(row['node_count']) == len(parents),'Full induced instance shape')
        shape_counts[shape] += 1
        states = tuple(int(nmap[p]['state']) for p in parents)
        _require(row['states'] == list(states) and row['roles'] == _roles(bits,len(parents)),'Actual S and center/endpoint roles')
        type_key,canonical = independent_type(states,bits,str(task['state_schema']))
        _require(row['type_key'] == type_key and tmap[type_key]['canonical_json'] == canonical,'Independent type full color/adjacency canonicalization')
        _require(row['instance_key'] == _key('qinstance_',[NAMESPACE,graph['graph_asset_version'],str(task['wsi_id']),list(parents)]),'Instance identity version/WSI/parent set')
        _require(row['edge_bits'] == list(bits) and json.loads(row['pair_relations_json']) == [[a,b,'point_proximity' if edge else 'none'] for (a,b),edge in zip(pairs,bits)],'Complete pair relations including missing edges')
        _require(row['edge_keys'] == [edges[pair]['edge_key'] for pair in pairs if pair in edges],'All and only induced edge keys')
        coords = [[int(nmap[p]['rep_x_px']),int(nmap[p]['rep_y_px'])] for p in parents]
        physical = [[(x+.5)/2,(y+.5)/2] for x,y in coords]
        _require(row['representatives_px'] == coords and row['representatives_um'] == physical,'Instance real point references')
        d2 = [(coords[i][0]-coords[j][0])**2+(coords[i][1]-coords[j][1])**2 for i,j in itertools.combinations(range(len(parents)),2)]
        _require(row['pair_distance_sq_px'] == d2,'Instance all-pair exact distances')
        distance = [math.sqrt(d)/2 for d in d2]
        _require(np.allclose(row['pair_distances_um'],distance,rtol=1e-14,atol=0) and math.isclose(row['max_pair_distance_um'],max(distance),rel_tol=1e-14),'Distance descriptions')
        _require(row['edge_distances_um'] == [d for d,b in zip(row['pair_distances_um'],bits) if b], 'Edge length descriptors')
        _require(row['point_centroid_um'] == [sum(c[k] for c in physical)/len(parents) for k in (0,1)] and row['point_bbox_um'] == [min(c[0] for c in physical),min(c[1] for c in physical),max(c[0] for c in physical),max(c[1] for c in physical)],'Instance point centroid/bbox')
        if len(parents) == 3:
            angles = []
            cross = (coords[1][0]-coords[0][0])*(coords[2][1]-coords[0][1])-(coords[1][1]-coords[0][1])*(coords[2][0]-coords[0][0])
            for i in range(3):
                j,k = [v for v in range(3) if v != i]
                ux,uy = coords[j][0]-coords[i][0],coords[j][1]-coords[i][1]
                vx,vy = coords[k][0]-coords[i][0],coords[k][1]-coords[i][1]
                angles.append(math.degrees(math.atan2(abs(ux*vy-uy*vx),ux*vx+uy*vy)))
            _require(np.allclose(row['angles_deg'],angles,rtol=0,atol=2e-6),'Independent atan2 angle descriptors')
            _require(row['angle_status'] == ('collinear_degenerate' if cross == 0 else 'nondegenerate'),'Degenerate triangle status')
            _require(row['max_pair_distance_um'] <= 448,'Path maximum span bound')
        else:
            _require(row['angles_deg'] == [] and row['angle_status'] == 'not_applicable_dyad','Dyad angle semantics')
        aids = [a for p in parents for a in parent_atoms[p]]
        area = sum(int(atoms[a]['area_px']) for a in aids)
        _require(len(aids) == len(set(aids)) and area == int(row['source_area_px']) == sum(int(nmap[p]['area_px']) for p in parents),'Instance true mutually-disjoint source union')
        _require(row['source_area_um2'] == area/4 and row['source_atom_count'] == len(aids),'Instance source units/references')
        bbox = [min(int(atoms[a]['x0_px']) for a in aids),min(int(atoms[a]['y0_px']) for a in aids),max(int(atoms[a]['x1_px']) for a in aids),max(int(atoms[a]['y1_px']) for a in aids)]
        _require(row['source_bbox_px'] == bbox and row['support_role'] == 'source_region_union' and row['cell_carrier_defined'] is False and row['unique_cell_host_status'] == 'cell_carrier_not_defined','Instance source extent/carrier semantics')
        numeric = int(tmap[type_key]['type_numeric'])
        instance_parents[iid] = list(parents); instance_types.append(numeric); instance_keys.append(row['instance_key']); type_counts[numeric] += 1
        for p in parents:
            parent_instances[p].append(iid); parent_types[p].add(numeric); type_parents[numeric].add(p)
    degree = Counter(p for pair in edges for p in pair)
    wedges = sum(d*(d-1)//2 for d in degree.values())
    # Independently count all triangles by intersections, without production's
    # wedge streaming order, to ensure the two identities cannot conceal loss.
    adjacency = {p:set() for p in nmap}
    for a,b in edges: adjacency[a].add(b); adjacency[b].add(a)
    triangles = sum(len(adjacency[a] & adjacency[b]) for a,b in edges)//3
    _require(shape_counts['dyad'] == len(edges) and shape_counts['triangle'] == triangles and shape_counts['open_path'] == wedges-3*triangles,'Dyad/triangle/wedge complete enumeration identities')
    _require(dict(shape_counts) == receipt['shape_counts'],'Shape receipt')
    parent_ids = sorted(nmap)
    _require(np.load(folder/'parent_ids.npy').tolist() == parent_ids,'Parent index identity')
    _require(np.load(folder/'atom_ids.npy').tolist() == sorted(atoms),'Atom index identity')
    _require(np.load(folder/'atom_parent_ids.npy').tolist() == [int(atoms[a]['region_id']) for a in sorted(atoms)],'Atom reverse parent index')
    _require(np.load(folder/'instance_types.npy').tolist() == instance_types and np.load(folder/'instance_keys.npy').tolist() == instance_keys,'Instance numeric and public index')
    _csr(folder,'instance_parent','instance_parents',range(len(rows)),instance_parents)
    _csr(folder,'parent_instance','parent_instances',parent_ids,parent_instances)
    _csr(folder,'parent_atom','parent_atoms',parent_ids,parent_atoms)
    _csr(folder,'parent_type','parent_types',parent_ids,{p:sorted(v) for p,v in parent_types.items()})
    _csr(folder,'type_parent','type_parents',range(len(types)),{t:sorted(v) for t,v in type_parents.items()})
    supports = pq.read_table(folder/'type_source_support.parquet').to_pylist()
    _require(len(supports) == len(types), 'Every local type has support union')
    for row in supports:
        numeric = int(row['type_numeric']); ps = sorted(type_parents[numeric]); aids = sorted(a for p in ps for a in parent_atoms[p])
        area = sum(int(atoms[a]['area_px']) for a in aids)
        _require(row['parent_ids'] == ps and row['atom_ids'] == aids and row['source_area_px'] == area and row['participating_region_count'] == len(ps) and row['instance_count'] == type_counts[numeric], 'Type source deduplicated union, distinct from instance area sum')
    query_checks = 0
    with SourceMembershipQuery(folder,source) as query:
        for parent in parent_ids:
            n = nmap[parent]; x,y = int(n['rep_x_px']),int(n['rep_y_px'])
            result = query.query_source_memberships((x+.25)/2,(y+.75)/2)
            _require(result['parent_id'] == parent and result['status'] == ('complete' if parent_instances[parent] else 'source_unassigned'),'Exact arbitrary half-open source query status')
            _require({int(r['instance_id']) for r in result['memberships']} == set(parent_instances[parent]), 'All source memberships, no same-type merging')
            _require(result['membership_kind'] == 'source_membership' and result['host'] is None and result['unique_cell_host_status'] == 'cell_carrier_not_defined','Source query is not cell host')
            query_checks += 1
        _require(query.query_grid(source.origin[0]-1,source.origin[1]-1)['status'] == 'invalid_support','Outside frozen D query')
    return {'status':'complete','instances':len(rows),'types':len(types),'shape_counts':dict(shape_counts),
            'all_instance_pair_matrices_checked':True,'independent_triangle_count':triangles,'wedges':wedges,
            'all_bidirectional_index_references_checked':True,'all_type_source_union_areas_checked':True,'source_queries':query_checks},rows


def verify_representation_change(task, slide, nodes, edge_rows, instances):
    from ..v16_3o.compact import CompactReader
    folder = Path(slide)/'catalogue'
    nmap = {int(n['node_id']):n for n in nodes}
    edges = {(int(e['a']),int(e['b'])) for e in edge_rows}
    old = CompactReader(Path(task['o_output_dir'])/'compact')
    pairs,triples = defaultdict(lambda: {'C':[], 'P':[]}),{}
    for row in old.iter_loci():
        ps = tuple(map(int,row['region_ids']))
        if len(ps) == 2 and row['view'] in ('contact_only','proximity_only'):
            pairs[ps]['C' if row['view'] == 'contact_only' else 'P'].append(row)
        elif len(ps) == 3 and row['view'] == 'typed_union':
            triples[int(row['locus_id'])] = row
    pair_rows = pq.read_table(folder/'o_dyad_pairs_to_q.parquet').to_pylist()
    _require(len(pair_rows) == len(pairs), 'O all observed unique dyads')
    for row in pair_rows:
        ps = (int(row['a']),int(row['b'])); expected = pairs[ps]
        _require(row['q_edge'] == (ps in edges) and row['old_C'] == bool(expected['C']) and row['old_P'] == bool(expected['P']),'Old dyad relation/nonexclusive change flags')
        for relation in ('C','P'):
            _require(row[relation+'_locus_ids'] == sorted(int(v['locus_id']) for v in expected[relation]) and row[relation+'_locus_keys'] == sorted(v['locus_key'] for v in expected[relation]),'Every old dyad locus witness')
            ordinals = sorted({int(i) for v in expected[relation] for i in v['window_ordinals']})
            _require(row[relation+'_window_ordinals'] == ordinals and row[relation+'_window_ids'] == [old.windows[i]['window_id'] for i in ordinals],'Old dyad window witness provenance')
        a,b = [nmap[p] for p in ps]
        _require(row['distance_sq_px'] == (a['rep_x_px']-b['rep_x_px'])**2+(a['rep_y_px']-b['rep_y_px'])**2,'Old pair new distance annotation')
    reverse = pq.read_table(folder/'edge_O_annotations.parquet').to_pylist()
    _require({(int(r['a']),int(r['b'])) for r in reverse} == edges and len(reverse) == len(edges),'Every Q edge reverse O annotation')
    for row in reverse:
        ps = (int(row['a']),int(row['b'])); expected = pairs.get(ps,{'C':[],'P':[]})
        _require(row['old_C'] == bool(expected['C']) and row['old_P'] == bool(expected['P']) and row['o_input_status'] == 'complete','Not observed vs unknown distinction')
    tri_rows = pq.read_table(folder/'o_triad_loci_to_q.parquet').to_pylist()
    _require(len(tri_rows) == len(triples) and len({int(r['o_locus_id']) for r in tri_rows}) == len(triples),'All old triad loci retained independently')
    by_parent = defaultdict(list)
    qby_parent = {tuple(r['parent_ids']):r for r in instances if len(r['parent_ids']) == 3}
    for row in tri_rows:
        original = triples[int(row['o_locus_id'])]; ps = tuple(map(int,original['region_ids']))
        by_parent[ps].append(original)
        bits = [int(pair in edges) for pair in itertools.combinations(ps,2)]
        shape = _shape(bits)
        _require(row['parent_ids'] == list(ps) and row['o_locus_key'] == original['locus_key'] and json.loads(row['o_relation_map_json']) == original['relation_map'],'Old triad all relations and locus provenance')
        _require(row['q_shape'] == shape and row['q_edge_bits'] == bits,'Old triad induced Q transition')
        _require(row['q_instance_key'] == (None if shape == 'disconnected' else qby_parent[ps]['instance_key']),'Old triad exact new set identity')
    reverse_triads = pq.read_table(folder/'q_triad_instances_to_o.parquet').to_pylist()
    _require(len(reverse_triads) == len(qby_parent), 'Every Q triad reverse relation')
    for row in reverse_triads:
        ps = tuple(row['parent_ids']); expected = sorted(by_parent.get(ps,()),key=lambda r:int(r['locus_id']))
        _require(row['o_locus_ids'] == [int(v['locus_id']) for v in expected] and row['o_locus_keys'] == [v['locus_key'] for v in expected],'No multi-locus correspondence collapsed')
        _require(qby_parent[ps]['o_typed_union_locus_ids'] == row['o_locus_ids'] and qby_parent[ps]['o_typed_union_locus_keys'] == row['o_locus_keys'],'Instance O source correspondence')
    return {'status':'complete','O_unique_dyad_pairs_checked':len(pair_rows),'Q_reverse_edges_checked':len(reverse),
            'O_typed_union_triad_loci_checked':len(tri_rows),'Q_reverse_triad_instances_checked':len(reverse_triads)}


def verify_atlas(task, root, nodes, edge_rows, instances, source):
    from PIL import Image, ImageDraw
    folder = Path(root)/'atlas'/str(task['patient_id'])
    slide = Path(root)/'slides'/str(task['wsi_id'])
    slots,panels = _read(folder/'selection_slots.json'),_read(folder/'panels.json')
    nmap = {int(n['node_id']):n for n in nodes}
    rules = {
        'largest_area_parent': max(nodes,key=lambda n:(int(n['area_px']),-int(n['node_id']))),
        'largest_projection_parent': max(nodes,key=lambda n:(Fraction(int(n['best_score']),int(n['area_px'])**2),-int(n['node_id']))),
        'highest_degree_parent': max(nodes,key=lambda n:(int(n['degree']),-int(n['node_id']))),
        'minimum_id_isolate': min((n for n in nodes if int(n['degree']) == 0),key=lambda n:int(n['node_id']),default=None),
    }
    for shape in ['dyad','open_path','triangle']:
        rules['minimum_key_'+shape] = min((i for i in instances if i['shape'] == shape),key=lambda i:i['instance_key'],default=None)
    old = pq.read_table(slide/'catalogue/o_dyad_pairs_to_q.parquet').to_pylist()
    new = pq.read_table(slide/'catalogue/edge_O_annotations.parquet').to_pylist()
    rules['minimum_key_old_C_without_Q_edge'] = min((r for r in old if r['old_C'] and not r['q_edge']),key=lambda r:r['o_pair_key'],default=None)
    rules['minimum_key_Q_edge_without_old_C_P'] = min((r for r in new if not r['old_C'] and not r['old_P']),key=lambda r:r['edge_key'],default=None)
    _require(len(slots) == 9 and {s['rule'] for s in slots} == set(rules),'All nine fixed diagnostic slots')
    wanted,merged = set(),defaultdict(list)
    for slot in slots:
        row = rules[slot['rule']]
        if row is None:
            _require(slot['status'] == 'absent','Absent diagnostics retained')
            continue
        ps = [int(row['node_id'])] if 'node_id' in row else list(row['parent_ids']) if 'parent_ids' in row else [int(row['a']),int(row['b'])]
        ps = sorted(ps)
        _require(slot['status'] == 'present' and slot['parent_ids'] == ps,'Independent frozen slot object selection')
        wanted.update(ps); merged[tuple(ps)].append(slot['rule'])
    _require(len(panels) == len(merged),'Panels merge identical actual parent sets')
    binding = _read(folder/'background_binding.json')
    background = Image.open(folder/'whole_D_states.png').convert('RGB')
    source_image = Path(binding['source_path'])
    _require(hashlib.sha256(source_image.read_bytes()).hexdigest() == binding['source_sha256'] and source_image.read_bytes() == (folder/'whole_D_states.png').read_bytes(),'Frozen O exact D/S image binding')
    _require(binding['D_pixels'] == int(task['support_pixels']) and binding['H_and_E'] == 'NA','Background area and no H&E')
    scale = int(binding['display_bin_pixels']); ox,oy = source.origin
    _require(binding['origin_px'] == [ox,oy] and binding['native_shape_yx'] == list(source.packed.shape),'Background PackedD origin and extent')
    colors = [tuple(bytes.fromhex(v)) for v in ['1f77b4','aec7e8','ff7f0e','ffbb78','2ca02c','98df8a','d62728','ff9896','9467bd','c5b0d5','8c564b','c49c94','e377c2','f7b6d2','7f7f7f','c7c7c7','bcbd22','dbdb8d','17becf','9edae5']]
    overview = background.copy(); draw = ImageDraw.Draw(overview)
    points = {p:((int(n['rep_x_px'])+.5-ox)/scale,(int(n['rep_y_px'])+.5-oy)/scale) for p,n in nmap.items()}
    _require(all(0<=x<overview.width and 0<=y<overview.height for x,y in points.values()),'Whole overview includes all graph nodes')
    for edge in edge_rows:
        draw.line([points[int(edge['a'])],points[int(edge['b'])]],fill=(32,52,67),width=1)
    radius = 2 if scale > 1 else 3
    for p in sorted(nmap):
        x,y = points[p]
        draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=colors[int(nmap[p]['state'])],outline=(255,255,255),width=1)
    _require(np.array_equal(np.asarray(overview),np.asarray(Image.open(folder/'whole_point_graph.png').convert('RGB'))),'Independent whole-overview rendering all nodes/edges')
    bins = np.load(folder/'source_render_bins.npz')
    _require(bins['parent_ids'].tolist() == sorted(wanted) and bins['display_shape_yx'].tolist() == [background.height,background.width] and int(bins['display_bin_pixels']) == scale,'Source rendering bin index coordinates')
    audited = pq.read_table(folder/'source_atom_render_audit.parquet').to_pylist()
    atoms = pq.read_table(Path(task['o_output_dir'])/'support/atoms.parquet').to_pylist()
    expected_atoms = {int(a['atom_id']):a for a in atoms if int(a['region_id']) in wanted}
    _require(len(audited) == len(expected_atoms) and {int(a['atom_id']) for a in audited} == set(expected_atoms),'All selected source atoms included')
    for row in audited:
        expected = expected_atoms[int(row['atom_id'])]
        _require(int(row['parent_id']) == int(expected['region_id']) and all(int(row[k]) == int(expected[k]) for k in ['area_px','x_moment2','y_moment2']),'Atlas audit source identity/area/moments')
    pixels = 0
    for i,parent in enumerate(bins['parent_ids']):
        parent = int(parent); histogram = Counter(); area,mx,my = 0,0,0
        for mask,x0,y0,patch in source.patch_masks(parent):
            yy,xx = np.nonzero(mask)
            count = len(xx); area += count
            mx += sum(int(n)*(2*(x0+j)+1) for j,n in enumerate(mask.sum(axis=0)))
            my += sum(int(n)*(2*(y0+j)+1) for j,n in enumerate(mask.sum(axis=1)))
            linear = ((yy+y0-oy)//scale)*background.width + (xx+x0-ox)//scale
            ids,counts = np.unique(linear,return_counts=True)
            histogram.update({int(k):int(v) for k,v in zip(ids,counts)})
        start,end = map(int,bins['offsets'][i:i+2])
        _require(bins['bin_ids'][start:end].tolist() == sorted(histogram) and bins['counts'][start:end].tolist() == [histogram[k] for k in sorted(histogram)],'Independent all-D source display spatial bins')
        _require((area,mx,my) == tuple(int(nmap[parent][k]) for k in ['area_px','x_moment2','y_moment2']),'Atlas independent full-parent area/moments')
        pixels += area
    for panel in panels:
        ps = tuple(map(int,panel['parent_ids']))
        _require(panel['rules'] == merged[ps],'Merged diagnostic provenance')
        bbox = [min(int(nmap[p]['x0_px']) for p in ps),min(int(nmap[p]['y0_px']) for p in ps),max(int(nmap[p]['x1_px']) for p in ps),max(int(nmap[p]['y1_px']) for p in ps)]
        _require(panel['source_bbox_px'] == bbox and panel['source_area_px'] == sum(int(nmap[p]['area_px']) for p in ps),'Complete selected source extents/union')
        _require(panel['support_role'] == 'source_region_union' and panel['H_and_E'] == 'NA' and panel['cell_carrier_defined'] is False,'Atlas source not carrier')
        for detail in panel['point_details']:
            parent = int(detail['point_parent_id']); n = nmap[parent]; x,y = int(n['rep_x_px']),int(n['rep_y_px'])
            _require(detail['point_D_owner'] == parent == int(source.read_global(y,y+1,x,x+1)[0,0]),'Displayed representative exact D provenance')
            _require(detail['box_px'] == [x-224,y-224,x+224,y+224],'Fixed native representative crop')
            _require(Image.open(folder/detail['file']).size == (448,448),'Native point crop dimensions')
        for key in ['source_image','local_image']:
            _require((folder/panel[key]).is_file(),'Panel image materialized')
    return {'status':'complete','fixed_slots':len(slots),'panels':len(panels),'all_overview_nodes':len(nodes),
            'all_overview_edges':len(edge_rows),'whole_overview_independently_pixel_equal':True,
            'source_parents_all_D_bins_verified':len(wanted),'source_atoms':len(audited),'source_D_pixels_independently_examined':pixels,
            'H_and_E':'NA','cell_carrier_defined':False}


def recovery_fixtures(root):
    from . import catalogue as production
    from .api import SourceMembershipQuery
    import tempfile
    work = Path(tempfile.mkdtemp(prefix='independent_recovery_',dir=Path(root)/'verification'))
    class EmptyO:
        windows = []
        def iter_loci(self): return iter(())
    class Support:
        def __init__(self,pixels): self.pixels = pixels
        def read_global(self,y0,y1,x0,x1):
            return np.array([[self.pixels.get((x,y),-1) for x in range(x0,x1)] for y in range(y0,y1)],np.int64)
    task = {'patient_id':'independent_synthetic','wsi_id':'independent_synthetic','state_schema':'frozen_fixture_S'}
    graph = {'status':'complete','graph_asset_version':NAMESPACE,'input_hash':'fixture','config_hash':'fixture'}
    ids = [2,11,17,29,43,79]
    nodes = [{'node_id':p,'node_key':'n'+str(p),'state':i%2,'rep_x_px':i*7,'rep_y_px':(i%3)*5,'area_px':1} for i,p in enumerate(ids)]
    lookup = {n['node_id']:n for n in nodes}
    pairs = [(2,11),(2,17),(11,17),(17,29),(29,43)]
    edges = [{'a':a,'b':b,'edge_key':'e'+str(a)+'_'+str(b),'distance_sq_px':(lookup[a]['rep_x_px']-lookup[b]['rep_x_px'])**2+(lookup[a]['rep_y_px']-lookup[b]['rep_y_px'])**2} for a,b in pairs]
    atoms = [{'atom_id':100+i,'region_id':n['node_id'],'area_px':1,'input_complete':True,'x0_px':n['rep_x_px'],'y0_px':n['rep_y_px'],'x1_px':n['rep_x_px']+1,'y1_px':n['rep_y_px']+1} for i,n in enumerate(nodes)]
    binding = {'fixture':'independent_resume_v1'}
    def run(folder,stop=None):
        return production._build_catalogue_records(task,nodes,edges,graph,atoms,EmptyO(),folder,binding,stop_after_shards=stop,shard_rows=3)
    interrupted = run(work/'resumed',1)
    _require(interrupted['status'] == 'fixture_interrupted' and not (work/'resumed/complete.json').exists(),'True incomplete shard checkpoint')
    before = {str(p):p.stat().st_mtime_ns for p in (work/'resumed/instances').glob('*')}
    resumed,clean = run(work/'resumed'),run(work/'clean')
    _require(_instance_rows(work/'resumed') == _instance_rows(work/'clean'),'Interrupted/resumed complete instances exactly equal')
    for name,stamp in before.items():
        _require(Path(name).stat().st_mtime_ns == stamp,'Committed shard is reused without rewrite')
    for path in (work/'clean').glob('*.npy'):
        _require(np.array_equal(np.load(path),np.load(work/'resumed'/path.name)),'Recovery all CSR/source arrays exactly equal')
    for path in (work/'clean').glob('*.parquet'):
        _require(pq.read_table(path).equals(pq.read_table(work/'resumed'/path.name)),'Recovery all source/type/comparison tables exactly equal')
    _require(run(work/'resumed') == resumed,'Completed same-configuration replay idempotent')
    rejected = False
    try:
        production._build_catalogue_records(task,nodes,edges,graph,atoms,EmptyO(),work/'resumed',{'fixture':'changed'},shard_rows=3)
    except ValueError:
        rejected = True
    _require(rejected,'Different config cannot resume into same outputs')
    pixels = {(n['rep_x_px'],n['rep_y_px']):n['node_id'] for n in nodes}
    with SourceMembershipQuery(work/'resumed',Support(pixels)) as query:
        for n in nodes:
            x,y = n['rep_x_px'],n['rep_y_px']; q = query.query_grid(x+.99,y+.01)
            _require(q['parent_id'] == n['node_id'],'Half-open fractional query')
            _require(q['status'] == ('source_unassigned' if n['node_id'] == 79 else 'complete'),'Isolated source unassigned state')
        _require(query.query_grid(-.01,0)['status'] == 'invalid_support','Negative half-open boundary')
        _require(query.query_grid(1,0)['status'] == 'invalid_support','Upper half-open boundary')
        query.support = Support({(0,0):999})
        _require(query.query_grid(0,0)['status'] == 'input_unknown','Missing parent input unknown')
        class Missing:
            def read_global(self,*args): raise OSError('synthetic absent cached support')
        query.support = Missing()
        _require(query.query_grid(0,0)['status'] == 'input_unknown','Unavailable cache input unknown')
    empty = production._build_catalogue_records(task,[],[],graph,[],EmptyO(),work/'empty',binding,shard_rows=3)
    _require(empty['instances'] == empty['nodes'] == empty['types'] == 0 and empty['status'] == 'complete','Complete empty graph distinct from unprocessed')
    return {'status':'complete','work_dir':str(work),'resumed_instances':resumed['instances'],'committed_shards_reused_without_rewrite':len(before),
            'all_instances_types_sources_and_CSR_equal':True,'different_binding_rejected':True,'empty_graph_checked':True,
            'source_query_states_checked':['complete','source_unassigned','invalid_support','input_unknown']}


def verify_aggregate(tasks, root, local_results):
    folder = Path(root)/'catalogue'
    types = pq.read_table(folder/'types.parquet').to_pylist()
    rows = pq.read_table(folder/'type_sources_fixed_3.parquet').to_pylist()
    lookup = {(r['type_key'],r['wsi_id']):r for r in rows}
    _require(len(rows) == len(lookup) == 3*len(types),'All observed type x fixed three sources')
    measured = {}
    for task in tasks:
        local = Path(root)/'slides'/task['wsi_id']/'catalogue'
        measured[task['wsi_id']] = {r['type_key']:r for r in pq.read_table(local/'type_source_support.parquet').to_pylist()}
    for typ in types:
        counts = []
        for task in tasks:
            row = lookup[(typ['type_key'],task['wsi_id'])]; actual = measured[task['wsi_id']].get(typ['type_key'])
            count = 0 if actual is None else int(actual['instance_count'])
            _require(row['instance_count'] == count and row['presence'] == bool(count) and row['source_status'] == 'complete','Complete absent vs present type status')
            _require(row['source_area_px'] == (0 if actual is None else actual['source_area_px']),'Fixed-source type exact source area')
            _require(row['observed_source_denominator'] == 3 and row['development_source_denominator'] == 356 and all(row[k] is None for k in ['Q','O','F']),'Fixed denominator and no cell counting')
            counts.append(count)
        _require(typ['presence_sources'] == sum(v>0 for v in counts) and typ['instance_count'] == sum(counts),'Aggregate observed source and instance totals')
    return {'status':'complete','types':len(types),'fixed_three_source_rows':len(rows),'instances':sum(r['catalogue']['instances'] for r in local_results)}


def verify_all(tasks, result_root):
    root = Path(result_root); out = root/'verification'; out.mkdir(parents=True,exist_ok=True)
    tasks = [dict(t) for t in tasks]
    started = time.monotonic()
    fixtures = synthetic_fixtures(); _write(out/'independent_synthetic.json',fixtures)
    recovery = recovery_fixtures(root); _write(out/'independent_recovery.json',recovery)
    records = []
    for task in tasks:
        slide = root/'slides'/str(task['wsi_id'])
        print(task['wsi_id'],'independent evidence start',flush=True)
        point,source = verify_points(task,slide)
        _write(out/(str(task['wsi_id'])+'_points.json'),point)
        graph,nodes,edges = verify_graph(slide,task)
        catalogue,instances = verify_catalogue(task,slide,nodes,edges,source)
        representation = verify_representation_change(task,slide,nodes,edges,instances)
        atlas = verify_atlas(task,root,nodes,edges,instances,source)
        record = {'status':'complete','wsi_id':task['wsi_id'],'points':point,'graph':graph,'catalogue':catalogue,'representation':representation,'atlas':atlas}
        _write(out/(str(task['wsi_id'])+'_independent.json'),record)
        records.append(record)
        print(task['wsi_id'],'independent full slide complete',flush=True)
    _require(sum(r['points']['nodes'] for r in records) == 3814,'Authorized complete 3814 nodes')
    _require(sum(r['points']['source_atoms'] for r in records) == 14097,'Authorized complete 14097 atoms')
    _require(sum(r['points']['source_area_px'] for r in records) == 1536591056,'Authorized complete D area')
    _require(sum(r['graph']['unordered_pairs_checked'] for r in records) == 3225472,'Every authorized unordered pair checked')
    aggregate = verify_aggregate(tasks,root,records)
    result = {'status':'complete','namespace':NAMESPACE,'independent_source':'raw cached PackedD + original parent patch tables; no production point selection or graph candidate indexing',
              'synthetic':fixtures,'recovery':recovery,'slides':records,'aggregate':aggregate,'elapsed_seconds':time.monotonic()-started,
              'no_WSI_SQLite_P_or_cell_count_inputs':True,'formal_adoption':False,'cell_carrier_defined':False}
    _write(out/'independent_complete.json',result)
    return result
