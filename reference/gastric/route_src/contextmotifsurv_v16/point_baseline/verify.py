"""Independent integer oracles and fixed three-slide numerical regression."""
from itertools import combinations
from collections import Counter
from pathlib import Path
import json,math
import numpy as np
import pyarrow.parquet as pq
from . import common as c

def fixtures():
    from .points import nearest_mask,bbox_lower_bound
    from .graph import radius_pairs
    from .motifs import iter_induced_tuples,canonical_type
    rng=np.random.default_rng(112224);cases=0
    for ox,oy in [(0,0),(10**10,10**10)]:
        for _ in range(20):
            m=rng.random((9,11))>.55;m[0,0]=True;yy,xx=np.nonzero(m);A=len(xx)
            Mx=sum(2*(int(x)+ox)+1 for x in xx);My=sum(2*(int(y)+oy)+1 for y in yy)
            values=[(((2*(int(x)+ox)+1)*A-Mx)**2+((2*(int(y)+oy)+1)*A-My)**2,int(y)+oy,int(x)+ox) for y,x in zip(yy,xx)]
            best=min(values);got=nearest_mask(m,ox,oy,A,Mx,My)
            assert got[:3]==best and got[3]==sum(v[0]==best[0] for v in values);cases+=1
    coords=[(0,0),(448,0),(449,0),(0,448),(0,449),(320,320)]
    expected=[(i,j,sum((coords[i][k]-coords[j][k])**2 for k in (0,1))) for i,j in combinations(range(len(coords)),2) if sum((coords[i][k]-coords[j][k])**2 for k in (0,1))<=448**2]
    assert radius_pairs(coords)==expected
    for n in range(1,7):
        for _ in range(12):
            edges={p for p in combinations(range(n),2) if rng.random()<.4}
            oracle=set()
            for size in (2,3):
                for vertices in combinations(range(n),size):
                    k=sum(p in edges for p in combinations(vertices,2))
                    if k>=size-1:oracle.add((vertices,'dyad' if size==2 else 'triangle' if k==3 else 'open_path'))
            actual=list(iter_induced_tuples(range(n),edges));assert len(actual)==len(set(actual)) and set(actual)==oracle
    result={'status':'passed','exact_point_exhaustive_cases':cases,'large_integer_coordinates':True,
            'radius_boundary_and_all_pairs':True,'induced_exhaustive_small_graphs':72,'UTC':c.now()}
    c.write_json(c.RESULT/'necessary_validation.json',result);return result

def verify_slide(task,out):
    from ..v16_3o.geometry_support import ParentSupport
    out=Path(out);nodes=pq.read_table(out/'nodes.parquet').to_pylist();nodes.sort(key=lambda n:n['node_id'])
    support=ParentSupport(task);byid={int(n['node_id']):n for n in nodes}
    assert set(byid)==set(support.states) and len(nodes)==int(task['expected_parents'])
    assert sum(n['area_px'] for n in nodes)==int(task['support_pixels'])
    evidence=pq.read_table(out/'evidence.parquet').to_pylist();best={n['node_id']:(int(n['best_score']),n['rep_y_px'],n['rep_x_px']) for n in nodes}
    got_atoms={};tie_counts=Counter()
    atoms=pq.read_table(Path(task['o_output_dir'])/'support/atoms.parquet').to_pylist()
    atoms_byid={int(a['atom_id']):a for a in atoms}
    for e in evidence:
        rid=e['parent_id'];a=atoms_byid[e['atom_id']];n=byid[rid];A=int(n['area_px']);Mx=int(n['x_moment2']);My=int(n['y_moment2'])
        lx=max((2*int(a['x0_px'])+1)*A-Mx,0,Mx-(2*int(a['x1_px'])-1)*A)
        ly=max((2*int(a['y0_px'])+1)*A-My,0,My-(2*int(a['y1_px'])-1)*A)
        assert int(e['lower_bound'])==lx*lx+ly*ly and a['region_id']==rid
        if e['pruned']:assert int(e['lower_bound'])>best[rid][0]
        else:
            x,y=int(e['candidate_x_px']),int(e['candidate_y_px'])
            score=((2*x+1)*A-Mx)**2+((2*y+1)*A-My)**2
            assert score==int(e['candidate_score']) and (score,y,x)>=best[rid]
            if score==best[rid][0]:tie_counts[rid]+=int(e['tie_count'])
        got_atoms[e['atom_id']]=rid
    assert len(evidence)==len(atoms) and set(got_atoms)==set(atoms_byid)
    for n in nodes:
        x,y=int(n['rep_x_px']),int(n['rep_y_px']);rid=n['node_id']
        assert int(support.read_global(y,y+1,x,x+1)[0,0])==rid
        assert n['state']==support.states[rid] and tie_counts[rid]==n['tie_count']
    # Independent blocked all-pair oracle, including every rejected pair.
    coords=np.asarray([[n['rep_x_px'],n['rep_y_px']] for n in nodes],np.int64);oracle=set()
    for start in range(0,len(nodes),128):
        d=coords[start:start+128,None,:]-coords[None,:,:];dd=np.sum(d*d,axis=2)
        ii,jj=np.nonzero(dd<=448**2)
        oracle.update((nodes[start+int(i)]['node_id'],nodes[int(j)]['node_id'],int(dd[i,j])) for i,j in zip(ii,jj) if start+i<j)
    edges=pq.read_table(out/'edges.parquet').to_pylist();actual={(int(e['a']),int(e['b']),int(e['distance_sq_px'])) for e in edges}
    assert actual==oracle and len(edges)==len(actual)
    cat=c.read_json(out/'catalogue/complete.json');types={r['type_key']:r for r in pq.read_table(out/'catalogue/types.parquet').to_pylist()}
    edge_pairs={(a,b) for a,b,_ in actual};seen=set();shape=Counter();counts=Counter();parents_bytype={k:set() for k in types}
    offsets=np.load(out/'catalogue/instance_parent_offsets.npy');values=np.load(out/'catalogue/instance_parent_values.npy')
    pids=np.load(out/'catalogue/parent_ids.npy');po=np.load(out/'catalogue/parent_instance_offsets.npy');pv=np.load(out/'catalogue/parent_instance_values.npy')
    reverse={int(p):set(map(int,pv[po[i]:po[i+1]])) for i,p in enumerate(pids)}
    for shard in cat['instance_shards']:
        assert c.digest(shard['path'])==shard['sha256']
        for r in pq.read_table(shard['path']).to_pylist():
            pp=tuple(r['parent_ids']);assert pp==tuple(sorted(pp)) and pp not in seen;seen.add(pp)
            bits=[int(p in edge_pairs) for p in combinations(pp,2)];assert r['edge_bits']==bits
            expected='dyad' if len(pp)==2 else 'triangle' if sum(bits)==3 else 'open_path';assert sum(bits)>=len(pp)-1 and r['shape']==expected
            from .motifs import canonical_type
            t=canonical_type(tuple(byid[p]['state'] for p in pp),tuple(bits),task['state_schema']);assert r['type_key']==t['type_key']
            iid=r['instance_id'];assert list(values[offsets[iid]:offsets[iid+1]])==list(pp)
            assert all(iid in reverse[p] for p in pp)
            assert r['source_area_px']==sum(byid[p]['area_px'] for p in pp)
            shape[expected]+=1;counts[r['type_key']]+=1;parents_bytype[r['type_key']].update(pp)
    assert len(seen)==cat['instances'] and sum(map(len,reverse.values()))==len(values)
    graph=c.read_json(out/'graph_complete.json');assert shape['dyad']==len(edges) and shape['open_path']+3*shape['triangle']==graph['wedge_count']
    for r in pq.read_table(out/'catalogue/patient_type_features.parquet').to_pylist():
        assert r['instance_count']==counts[r['type_key']]
        assert r['source_area_px']==sum(byid[p]['area_px'] for p in parents_bytype[r['type_key']])
        assert 0<r['source_area_fraction']<=1
    historical=c.ROOT/'results/v16_3q_region_point_motif_v1/slides'/task['wsi_id']
    regression=None
    if historical.exists():
        old=pq.read_table(historical/'nodes.parquet').to_pylist();assert len(old)==len(nodes)
        fields=['node_id','state','rep_x_px','rep_y_px','area_px','x_moment2','y_moment2','best_score','tie_count']
        assert [{k:n[k] for k in fields} for n in sorted(old,key=lambda n:n['node_id'])]==[{k:n[k] for k in fields} for n in nodes]
        oe=pq.read_table(historical/'edges.parquet').to_pylist();assert actual=={(int(e['a']),int(e['b']),int(e['distance_sq_px'])) for e in oe}
        oldcat=c.read_json(historical/'catalogue/complete.json');assert oldcat['instances']==cat['instances'] and oldcat['types']==cat['types']
        def semantic(v):
            x=json.loads(v['canonical_json']);x.pop('namespace');return c.canonical(x)
        assert {semantic(v) for v in pq.read_table(historical/'catalogue/types.parquet').to_pylist()}=={semantic(v) for v in types.values()}
        regression={'status':'passed','nodes':len(nodes),'edges':len(edges),'instances':cat['instances'],'types':cat['types']}
    result={'status':'passed','nodes':len(nodes),'all_pairs_checked':len(nodes)*(len(nodes)-1)//2,'edges':len(edges),
            'point_support_and_all_atom_bound_certificates':True,'instances':len(seen),'source_indices_and_area':True,'historical_Q_regression':regression,'UTC':c.now()}
    c.write_json(out/'verification.json',result);return result
