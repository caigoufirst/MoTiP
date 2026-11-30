"""Exact original coarse measurement with shared label-free integer moments.

Uses original parent, window, motif/locus and summary functions. Only temporary
storage is different. Full/AP scopes and perturbations keep the existing path.
"""
from collections import defaultdict
import fcntl
import time
import numpy as np
import pandas as pd
from local_method.runtime import *
from shared_source_attestation import attested, unchanged


def label_free_basis(row, proof):
    from local_method.spatial import load_prepared
    root = WORK/'datasets/label_free_basis_v1'/sha(__file__)/row['file_id']
    root.mkdir(parents=True, exist_ok=True)
    ip = dict(source_receipts=proof['receipts'], producer=artifact(__file__),
              contract='patch_aligned_exact_integer_support_moments_v1')
    with (root/'run.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        rp = root/'COMPLETE.json'
        if not reusable(rp, ip):
            if rp.exists():
                raise ValueError('Committed label-free basis changed')
            prepared = load_prepared(WORK/'datasets/support'/row['file_id'])
            if prepared.support.origin != (0., 0.):
                raise ValueError('Only frozen zero-origin support is authorized')
            frame = prepared.frame
            geom = WORK/'datasets/patch_geometry_v2'/row['file_id']
            cols = ['patch_id', 'global_grid_row', 'global_grid_column', 'effective_support_pixels']
            if not frame[cols].reset_index(drop=True).equals(pd.read_parquet(geom/'patches.parquet').reset_index(drop=True)):
                raise ValueError('Base geometry / feature patch mapping differs')
            moments = []
            for r in frame.itertuples(index=False):
                gr, gc = int(r.global_grid_row), int(r.global_grid_column)
                yy, xx = np.nonzero(prepared.support.patch(gr, gc))
                if not len(xx) or len(xx) != int(r.effective_support_pixels):
                    raise ValueError('Nonpositive/inconsistent support area')
                x, y = xx.astype(np.int64)+224*gc, yy.astype(np.int64)+224*gr
                ci, cj = (gc+1)//2, (gr+1)//2
                if not np.all((x+224)//448 == ci) or not np.all((y+224)//448 == cj):
                    raise ValueError('Patch crosses registered support atom cell')
                moments.append((gr, gc, len(x), int((2*x+1).sum()), int((2*y+1).sum()),
                                int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1))
            values = dict(moments=np.array(moments, np.int64),
                          patch_ids=frame.patch_id.to_numpy(dtype=str),
                          contacts=prepared.contacts[['patch_a','patch_b']].to_numpy(np.int64),
                          pairs=pd.read_parquet(geom/'pairs.parquet')[['patch_a','patch_b','relation_code','distance_sq','contact_length_px']].to_numpy(np.int64))
            artifacts = []
            for key, value in values.items():
                p = root/(key+'.npy')
                tmp = p.with_name(p.name+'.pending')
                with tmp.open('wb') as h:
                    np.save(h, value, allow_pickle=False); h.flush(); os.fsync(h.fileno())
                os.replace(tmp, p); artifacts.append(artifact(p))
            if not unchanged(proof['source_stamps']):
                raise ValueError('Source changed while constructing label-free basis')
            atomic_json(rp, dict(passed=True, at=now(), input=ip, artifacts=artifacts,
                                patches=len(frame), no_dictionary_or_outcome_used=True))
        arrays = {k: np.load(root/(k+'.npy'), mmap_mode='r', allow_pickle=False)
                  for k in ('moments','patch_ids','contacts','pairs')}
        return arrays, artifact(rp)


def measure_in_memory(row, labels, basis, *, retain_validation_arrays=False):
    from local_method.parent_core import parent_components
    from local_method.reusable_geometry import CachedGeometry
    from local_method.motif_core import iter_numeric_window, _window_locus_components
    from local_method.full_measurement import locus_footprints, coarse_summary
    start = time.monotonic(); timings = {}
    labels = np.asarray(labels)
    m = basis['moments']; n = len(m)
    if labels.shape != (n,) or not np.equal(labels, labels.astype(int)).all() or np.any((labels < 0)|(labels >= 20)):
        raise ValueError('Complete G20 patch assignment required')
    region, canonical = parent_components(basis['patch_ids'], labels, basis['contacts'])
    states = {}
    accum = defaultdict(lambda: np.zeros(3, np.int64))
    for p, lab, v in zip(region, labels, m):
        p = int(p); states[p] = int(lab)
        accum[p, (int(v[1])+1)//2, (int(v[0])+1)//2] += v[2:5]
    atoms = pd.DataFrame([dict(atom_id=i, region_id=k[0], cell_i=k[1], cell_j=k[2],
                              area_px=int(v[0]), x_moment2=int(v[1]), y_moment2=int(v[2]))
                          for i, (k,v) in enumerate(sorted(accum.items()))],
                         columns=['atom_id','region_id','cell_i','cell_j','area_px','x_moment2','y_moment2'])
    if int(atoms.area_px.sum()) != int(m[:,2].sum()):
        raise AssertionError('Support area not conserved')
    xmin, ymin, xmax, ymax = int(m[:,5].min()), int(m[:,6].min()), int(m[:,7].max()), int(m[:,8].max())
    windows = [dict(window_id=f'{row["patient_id"]}__i{i}_j{j}', i=i, j=j,
                    x0_px=-224+448*i, y0_px=-224+448*j, x1_px=672+448*i, y1_px=672+448*j)
               for i in range((xmin-672)//448+1, (xmax+223)//448+1)
               for j in range((ymin-672)//448+1, (ymax+223)//448+1)]
    coords = {(w['i'], w['j']) for w in windows}
    if any((int(i)*2,int(j)*2) not in coords for i,j in set(zip(atoms.cell_i//2,atoms.cell_j//2))):
        raise ValueError('AP cell absent from complete window grid')
    cache = CachedGeometry.__new__(CachedGeometry)
    cache.parents, cache.labels, cache.area = region, labels, m[:,2]
    cache.lookup = {(int(r),int(c)):i for i,(r,c) in enumerate(m[:,:2])}
    cache.edges = defaultdict(dict)
    for a,b,code,distance,length in basis['pairs']:
        cache.edges[int(a)][int(b)] = (int(code),int(distance),int(length))
    timings['parents_and_atoms'] = time.monotonic()-start
    tick = time.monotonic(); obs = []
    for wi, w in enumerate(windows):
        if wi % 128 == 0: room()
        g = cache.window(tuple(w[k] for k in ('x0_px','y0_px','x1_px','y1_px')))
        relations = {(e['a'], e['b']):e['relation'] for e in g['edges']}
        obs.extend(iter_numeric_window(g['states'], relations, wi))
    observations = np.concatenate(obs) if obs else np.empty((0,8), np.int64)
    del obs, cache
    if len(observations):
        ordered, locus_labels, first, counts = _window_locus_components(observations, windows)
    else:
        ordered = observations; locus_labels = np.empty(0,np.int32); first = counts = np.empty(0,np.int64)
    del observations
    timings['windows_and_observations'] = time.monotonic()-tick
    tick = time.monotonic()
    loci = locus_footprints(ordered, windows, atoms)
    summary = coarse_summary(loci, states)
    summary.update(total_support_pixels=int(atoms.area_px.sum()), area_mm2=int(atoms.area_px.sum())*.25/1e6)
    summary = clean(summary)
    timings['loci_and_summary'] = time.monotonic()-tick
    fingerprints = dict(parent_labels=array_sha(region), windows=object_sha(windows),
                        atoms=object_sha(atoms.to_dict('records')), observations=array_sha(ordered),
                        locus_labels=array_sha(locus_labels), locus_first=array_sha(first), locus_counts=array_sha(counts),
                        loci=object_sha(loci), summary=object_sha(summary), patches=n,
                        parents=len(states), window_count=len(windows), observations_count=len(ordered), loci_count=len(loci))
    result = dict(summary=summary, fingerprints=fingerprints, phase_seconds=timings,
                  seconds=time.monotonic()-start)
    if retain_validation_arrays:
        result.update(region=region, atoms=atoms, windows=windows, ordered=ordered, loci=loci,
                      locus_labels=locus_labels, locus_first=first, locus_counts=counts)
    return result
