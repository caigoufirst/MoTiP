"""Complete physical-support measurements, independent of fitted tissue IDs.

Coarse loci use four-neighbour components of overlapping witness windows. Their
footprints are unions of true parent support in 448-pixel anchor cells, following
tissue_full/compact_support.py. AP instances use the original disjoint 896-pixel
grid. No outcome, candidate selection or model fitting occurs in this module.
"""
from .runtime import *
single_threads()
from collections import defaultdict, Counter
from functools import lru_cache
import math
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from .geometry import ParentSupport, build_window
from .motif_core import _window_locus_components
from .ap_kernel import APKernal


class CompleteAPKernel(APKernal):
    """Same compiled algorithm; accept the actual 25-parent physical bound.

The old Python consumer asserted n<=16. Its C++ implementation already uses a
uint64 window mask and only 4..6-element stack arrays. This widens that consumer
guard without changing enumeration, connectivity or canonicalization.
"""
    def enumerate(self, states, matrix):
        n = len(states)
        ss = np.asarray(states)
        rr = np.asarray(matrix)
        if not 0 <= n <= 25 or rr.shape != (n, n):
            raise ValueError('Complete physical window requires 0..25 parents')
        if not np.array_equal(rr, rr.T) or np.any(np.diag(rr)) or np.any((rr<0)|(rr>2)):
            raise ValueError('Invalid complete C/P/absence matrix')
        if not np.equal(ss, ss.astype(int)).all() or np.any((ss<0)|(ss>=20)):
            raise ValueError('State IDs must belong to the local G20 dictionary')
        if n < 4:
            return np.empty(0, np.uint64), np.empty(0, np.uint64)
        cap = sum(math.comb(n, k) for k in (4, 5, 6) if n >= k)
        keys = np.empty(cap, np.uint64); masks = np.empty(cap, np.uint64)
        aa = np.empty(cap, np.uint16); meta = np.empty(cap, np.uint16)
        count = self.lib.enumerate_graph(n, np.ascontiguousarray(ss, np.int32),
                                        np.ascontiguousarray(rr, np.uint8), np.zeros(n, np.uint8),
                                        keys, masks, aa, meta)
        if not 0 <= count <= cap:
            raise AssertionError('Native AP capacity exceeded')
        return keys[:count].copy(), masks[:count].copy()


def support_atoms(support):
    """One disjoint parent/cell atom, with integer square-centre moments."""
    accum = defaultdict(lambda: np.zeros(3, np.int64))
    ox, oy = support.origin_px
    for r in support.frame.itertuples(index=False):
        row, col, parent = int(r.global_grid_row), int(r.global_grid_column), int(r.region_id)
        yy, xx = np.nonzero(support.support.patch(row, col))
        if len(xx) == 0:
            raise ValueError('Qualified patch has empty support')
        x = xx.astype(np.int64)+ox+col*224; y = yy.astype(np.int64)+oy+row*224
        cmin, cmax = (int(x.min())+224)//448, (int(x.max())+224)//448
        rmin, rmax = (int(y.min())+224)//448, (int(y.max())+224)//448
        if cmin == cmax and rmin == rmax:
            accum[parent,cmin,rmin] += (len(x),int((2*x+1).sum()),int((2*y+1).sum()))
        else:
            cells = np.column_stack(((x+224)//448, (y+224)//448))
            unique, inv = np.unique(cells, axis=0, return_inverse=True)
            for j, (ci, cj) in enumerate(unique):
                good = inv == j
                accum[parent, int(ci), int(cj)] += (int(good.sum()), int((2*x[good]+1).sum()), int((2*y[good]+1).sum()))
    rows = [dict(atom_id=i, region_id=k[0], cell_i=k[1], cell_j=k[2],
                 area_px=int(v[0]), x_moment2=int(v[1]), y_moment2=int(v[2]))
            for i, (k, v) in enumerate(sorted(accum.items()))]
    result = pd.DataFrame(rows, columns=['atom_id','region_id','cell_i','cell_j','area_px','x_moment2','y_moment2'])
    if int(result.area_px.sum()) != int(support.frame.effective_support_pixels.sum()):
        raise AssertionError('Atom support area conservation')
    return result


def locus_footprints(observations, windows, atoms):
    """Exact grouping and atom unions; full counts include all C/P/U types."""
    if not len(observations):
        return []
    ordered, labels, first, counts = _window_locus_components(observations, windows)
    order = np.argsort(labels, kind='stable'); offsets = np.r_[0, np.cumsum(counts)]
    lookup = {(int(r.region_id), int(r.cell_i), int(r.cell_j)): int(r.atom_id) for r in atoms.itertuples()}
    values = atoms[['area_px','x_moment2','y_moment2']].to_numpy(np.int64)
    @lru_cache(maxsize=8192)
    def cells(ws):
        return tuple(sorted({(int(windows[w]['i'])+di, int(windows[w]['j'])+dj)
                             for w in ws for di, dj in ((0,0),(1,0),(0,1),(1,1))}))
    @lru_cache(maxsize=65536)
    def region_members(parent, ws):
        return tuple(lookup[(parent, i, j)] for i, j in cells(ws) if (parent, i, j) in lookup)
    result = []
    for lid, start in enumerate(first):
        row = ordered[start]
        parents = tuple(int(v) for v in row[:3] if v >= 0)
        ws = tuple(sorted(map(int, ordered[order[offsets[lid]:offsets[lid+1]], 6])))
        ids = tuple(sorted(a for parent in parents for a in region_members(parent, ws)))
        if not ids or len(set(ids)) != len(ids):
            raise AssertionError('Empty or duplicate footprint atom')
        area, xm, ym = values[list(ids)].sum(0)
        if area <= 0:
            raise AssertionError('Nonpositive locus footprint')
        result.append(dict(locus_id=lid, a=int(row[0]), b=int(row[1]), c=int(row[2]), view=int(row[3]),
                           relation_code=int(row[4]), type_numeric=int(row[5]), window_ordinals=ws,
                           footprint_area_px=int(area), x_moment2=int(xm), y_moment2=int(ym), atom_ids=ids))
    return result


def coarse_summary(loci, states):
    """Reference rooted global areas and 1-mm local distributions, no fitting.

All 9 x 20 denominator groups remain explicit. Missing observed families have
zero count only after this complete measurement, never because a file is absent.
"""
    incidences = []
    for i, r in enumerate(loci):
        ns = [r['a'], r['b'], r['c']]
        code = r['relation_code']; ee = [code%3, (code//3)%3, (code//9)%3]
        dyad = ns[2] < 0; ne = sum(e>0 for e in ee)
        block = r['view']*3+(0 if dyad else 2 if ne==3 else 1)
        degree = [(ee[0]>0)+(ee[1]>0), (ee[0]>0)+(ee[2]>0), (ee[1]>0)+(ee[2]>0)]
        for j, parent in enumerate(ns):
            if parent < 0 or (not dyad and ne==2 and degree[j]!=2):
                continue
            root = int(states[parent])
            others = tuple(sorted(int(states[q]) for k, q in enumerate(ns) if q>=0 and k!=j))
            incidences.append((i, (block, root, *others), block*20+root))
    keys = sorted({r[1] for r in incidences}); lut = {k:i for i,k in enumerate(keys)}
    nf = len(keys); ng = 180
    li = np.array([r[0] for r in incidences], int)
    fi = np.array([lut[r[1]] for r in incidences], int)
    gg = np.array([r[2] for r in incidences], int)
    cg = np.array([k[0]*20+k[1] for k in keys], int)
    areas = np.array([r['footprint_area_px']*.25 for r in loci])
    xy = np.array([[r['x_moment2']/(4*r['footprint_area_px']), r['y_moment2']/(4*r['footprint_area_px'])] for r in loci])
    count = np.bincount(fi, minlength=nf).astype(np.int64)
    ar = np.bincount(fi, weights=areas[li], minlength=nf)
    den = np.bincount(gg, weights=areas[li], minlength=ng)
    root_counts = np.bincount(gg, minlength=ng).astype(np.int64)
    div = lambda x,y: np.divide(x,y,out=np.zeros_like(x,dtype=float),where=y>0)
    local = []
    if not loci:
        coverage = concentration = np.zeros(nf)
        valid_fraction = np.zeros(ng); root_empty = np.ones(ng)
    else:
        for origin in (0, 500):
            _, bins = np.unique(np.floor((xy-origin)/1000).astype(np.int64), axis=0, return_inverse=True)
            nb = int(bins.max())+1
            root_ct = coo_matrix((np.ones(len(li)), (bins[li],gg)), shape=(nb,ng)).toarray()
            root_ar = coo_matrix((areas[li],(bins[li],gg)),shape=(nb,ng)).toarray()
            ca = coo_matrix((areas[li],(bins[li],fi)),shape=(nb,nf)).tocsr()
            valid = root_ct >= 5
            vd = np.where(valid,root_ar,0).sum(0); ad = root_ar.sum(0)
            c = ca.tocoo(); groups = cg[c.col]; keep = valid[c.row,groups]
            cols, vals = c.col[keep], c.data[keep]; dd = root_ar[c.row[keep],groups[keep]]
            covered = np.bincount(cols, weights=dd, minlength=nf)
            mass = np.bincount(cols, weights=vals, minlength=nf)
            second = np.bincount(cols,weights=vals*vals/dd,minlength=nf)
            local.append((div(covered,vd[cg]),div(second,mass),div(vd,ad),(root_ct.sum(0)==0).astype(float)))
        coverage, concentration, valid_fraction, root_empty = [np.mean([v[i] for v in local],axis=0) for i in range(4)]
    if not np.allclose(np.bincount(cg, weights=ar, minlength=ng), den, rtol=1e-12, atol=1e-8):
        raise AssertionError('Rooted area conservation failed')
    if not np.array_equal(np.bincount(cg, weights=count, minlength=ng), root_counts):
        raise AssertionError('Root multiplicity conservation failed')
    return dict(coarse_keys=keys, coarse_counts=count, area_counts=ar, area_totals=den, root_counts=root_counts,
                coverage=coverage, concentration=concentration, valid_fraction=valid_fraction, root_empty=root_empty,
                type_counts=dict(sorted(Counter(int(r['type_numeric']) for r in loci).items())), n_loci=len(loci))


def measure(task, window_directory, destination):
    """Resume complete measurement of one immutable labelled physical state."""
    room(); source = Path(window_directory); out = writable(destination); out.mkdir(parents=True,exist_ok=True)
    original = read(source/'COMPLETE.json')
    if not reusable(source/'COMPLETE.json', original['input']):
        raise ValueError('Incomplete window enumeration')
    chunk_receipts=sorted((source/'chunks').glob('*.json'))
    for cp in chunk_receipts:
        cr=read(cp)
        if not reusable(cp,cr['input']):
            raise ValueError('Invalid graph chunk including its nodes and edges: '+str(cp))
    parent_receipt = Path(task['parent_region_dir'])/'COMPLETE.json'
    identity = dict(window_receipt_sha256=sha(source/'COMPLETE.json'),parent_receipt_sha256=sha(parent_receipt),
                    window_chunks_sha256=object_sha([artifact(p) for p in chunk_receipts]),
                    adapter_sha256=sha(__file__),native_kernel_sha256=sha(Path(__file__).with_name('native')/'graph_kernel.so'))
    if reusable(out/'COMPLETE.json',identity):
        return read(out/'COMPLETE.json')
    support = ParentSupport(task)
    atoms_path = out/'atoms.parquet'
    atoms_receipt = out/'atoms.json'
    if not reusable(atoms_receipt,identity):
        if atoms_receipt.exists():
            raise ValueError('Existing committed atoms invalid; preserve and quarantine')
        atoms = support_atoms(support); atoms.to_parquet(atoms_path,index=False)
        atomic_json(atoms_receipt,dict(passed=True,input=identity,artifacts=[artifact(atoms_path)],at=now()))
    atoms = pd.read_parquet(atoms_path)
    windows = pd.read_parquet(Path(task['parent_region_dir'])/'windows.parquet').to_dict('records')
    obs = np.load(source/'observations.npy',mmap_mode='r')
    loci_path = out/'loci.parquet'; loci_receipt = out/'loci.json'
    if not reusable(loci_receipt,identity):
        if loci_receipt.exists():
            raise ValueError('Existing committed loci invalid; preserve and quarantine')
        loci = locus_footprints(obs,windows,atoms)
        pd.DataFrame(loci,columns=['locus_id','a','b','c','view','relation_code','type_numeric','window_ordinals',
                                   'footprint_area_px','x_moment2','y_moment2','atom_ids']).to_parquet(loci_path,index=False)
        atomic_json(loci_receipt,dict(passed=True,input=identity,artifacts=[artifact(loci_path)],at=now()))
    loci = pd.read_parquet(loci_path).to_dict('records')
    summary = coarse_summary(loci,support.states)
    # AP windows partition the support; no overlapping coarse-window inflation.
    ap_cells = sorted(set(zip(atoms.cell_i//2, atoms.cell_j//2)))
    kernel = CompleteAPKernel(); aps = out/'ap_windows'; aps.mkdir(exist_ok=True)
    coordinates = {(int(w['i']),int(w['j'])):i for i,w in enumerate(windows)}
    needed = {coordinates[(int(i)*2,int(j)*2)] for i,j in ap_cells if (int(i)*2,int(j)*2) in coordinates}
    nodes_by_window = defaultdict(list); edges_by_window = defaultdict(list)
    for path in sorted((source/'chunks').glob('*_nodes.parquet')):
        frame = pd.read_parquet(path); frame = frame[frame.window.isin(needed)]
        for r in frame.itertuples(index=False):
            nodes_by_window[int(r.window)].append(int(r.parent))
    for path in sorted((source/'chunks').glob('*_edges.parquet')):
        frame = pd.read_parquet(path); frame = frame[frame.window.isin(needed)]
        for r in frame.itertuples(index=False):
            edges_by_window[int(r.window)].append(dict(a=int(r.a),b=int(r.b),relation=r.relation))
    all_counts = Counter(); opportunities = np.zeros(3,np.int64); paths = []
    for ii,jj in ap_cells:
        i,j = int(ii),int(jj); cell_id=f'i{i}_j{j}'; cp=aps/(cell_id+'.json'); ip=dict(identity,AP_i=i,AP_j=j)
        if not reusable(cp,ip):
            if cp.exists():
                raise ValueError('Existing committed AP window invalid; preserve and quarantine')
            room(); box=(-224+i*896,-224+j*896,672+i*896,672+j*896)
            wi=coordinates.get((2*i,2*j))
            if wi is not None:
                parents=sorted(nodes_by_window[wi]); edges=edges_by_window[wi]
                if not parents:
                    raise ValueError('AP support window missing committed nodes')
            else:
                pixels,_ = support.read_window(box); graph = build_window(pixels,support.states,box)
                if graph['completeness']['status']!='complete':
                    raise ValueError('Unknown graph pairs cannot be treated as absent')
                parents=sorted(map(int,graph['nodes'])); edges=graph['edges']
            positions={p:k for k,p in enumerate(parents)}
            rr=np.zeros((len(parents),len(parents)),np.uint8)
            for e in edges:
                a,b=positions[int(e['a'])],positions[int(e['b'])]; rr[a,b]=rr[b,a]='0CP'.index(e['relation'])
            keys,masks=kernel.enumerate([support.states[p] for p in parents],rr)
            path=aps/(cell_id+'.npz')
            np.savez_compressed(path,keys=keys,masks=masks,parents=np.array(parents,np.int64),matrix=rr)
            atomic_json(cp,dict(passed=True,input=ip,artifacts=[artifact(path)],nodes=len(parents),instances=len(keys),at=now()))
        path=aps/(cell_id+'.npz'); paths.extend([cp,path])
        with np.load(path) as z:
            keys=z['keys']; values,counts=np.unique(keys,return_counts=True)
            all_counts.update({int(k):int(n) for k,n in zip(values,counts)})
            opportunities += np.array([int(((keys>>np.uint64(60))==k).sum()) for k in (4,5,6)])
    summary.update(AP_all_counts=dict(sorted(all_counts.items())),opportunities=opportunities,
                   total_support_pixels=int(atoms.area_px.sum()),area_mm2=int(atoms.area_px.sum())*.25/1e6)
    sp=out/'measurements.json'; atomic_json(sp,summary)
    result=dict(passed=True,input=identity,artifacts=[artifact(p) for p in [atoms_path,atoms_receipt,loci_path,loci_receipt,sp,*paths]],
                patient_id=task['patient_id'],state_identity=task['state_schema'],at=now(),coarse_loci=len(loci),
                coarse_windows=len(windows),AP_windows=len(ap_cells),AP_instances=sum(all_counts.values()),
                true_support_footprints=True,full_model_measurement_complete=False,
                scope='all coarse areas/local distributions and AP counts; full fitted-model input binding verified separately')
    atomic_json(out/'COMPLETE.json',result)
    return result
