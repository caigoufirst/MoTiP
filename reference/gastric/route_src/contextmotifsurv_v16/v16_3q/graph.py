"""Whole-slide 224um integer radius graph, preserving every parent."""
from collections import defaultdict
from pathlib import Path
import math
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from . import common as c

def radius_pairs(coords):
    cells=defaultdict(list)
    for i,(x,y) in enumerate(coords): cells[(int(x)//448,int(y)//448)].append(i)
    pairs=[]
    for i,(x,y) in enumerate(coords):
        x,y=int(x),int(y); cx,cy=x//448,y//448
        for xx in range(cx-1,cx+2):
            for yy in range(cy-1,cy+2):
                for j in cells.get((xx,yy),()):
                    if j<=i: continue
                    dx=x-int(coords[j][0]); dy=y-int(coords[j][1]); d2=dx*dx+dy*dy
                    if d2<=448**2: pairs.append((i,j,d2))
    return sorted(pairs)

def radius_edges(nodes):
    out=[]
    for i,j,d2 in radius_pairs([(n['rep_x_px'],n['rep_y_px']) for n in nodes]):
        a,b=nodes[i],nodes[j]
        out.append({'a':a['node_id'],'b':b['node_id'],
            'edge_key':c.key('qedge_',[c.NAMESPACE,a['wsi_id'],sorted([a['node_id'],b['node_id']])]),
            'relation':'point_proximity','distance_sq_px':d2,'distance_um':math.sqrt(d2)*.5,
            'x_a_px':a['rep_x_px'],'y_a_px':a['rep_y_px'],'x_b_px':b['rep_x_px'],'y_b_px':b['rep_y_px'],
            'same_S':a['state']==b['state'],'different_S':a['state']!=b['state']})
    return out

def build_graph(task,out):
    c.check_inputs()
    out=Path(out); receipt=out/'graph_complete.json'
    if receipt.exists():
        old=c.read_json(receipt)
        assert old['config_hash']==c.key('',c.read_json(c.MANIFEST/'config.json'))
        assert old['input_hash']==c.read_json(c.MANIFEST/'input_lock.json')['binding_hash']
        for p,sha in old['files'].items(): assert c.digest(out/p)==sha
        return old
    points=c.read_json(out/'points_complete.json'); assert points['status']=='complete'
    nodes=pq.read_table(out/'point_nodes.parquet').to_pylist(); nodes.sort(key=lambda n:n['node_id'])
    edges=radius_edges(nodes); ids=[n['node_id'] for n in nodes]; index={n:i for i,n in enumerate(ids)}
    adj=[[] for _ in nodes]
    for e in edges:
        a,b=index[e['a']],index[e['b']]; adj[a].append(b); adj[b].append(a)
    for n,neigh in zip(nodes,adj): n['degree']=len(neigh)
    assert len({n['patch_id'] for n in nodes})==len(nodes)
    assert max(map(len,adj),default=0)<=24
    offsets=[0]; neighbors=[]
    for neigh in adj: neighbors.extend(sorted(neigh)); offsets.append(len(neighbors))
    np.save(out/'node_ids.npy',np.array(ids,np.int64)); np.save(out/'row_offsets.npy',np.array(offsets,np.int64)); np.save(out/'neighbors.npy',np.array(neighbors,np.int32))
    c.table(out/'nodes.parquet',nodes)
    edge_schema=pa.schema([('a',pa.int64()),('b',pa.int64()),('edge_key',pa.string()),('relation',pa.string()),
        ('distance_sq_px',pa.int64()),('distance_um',pa.float64()),('x_a_px',pa.int64()),('y_a_px',pa.int64()),
        ('x_b_px',pa.int64()),('y_b_px',pa.int64()),('same_S',pa.bool_()),('different_S',pa.bool_())])
    c.table(out/'edges.parquet',edges,edge_schema)
    result={'status':'complete','UTC':c.now(),'graph_asset_version':c.NAMESPACE,'graph_contract':c.GRAPH_CONTRACT,
        'point_contract':c.POINT_CONTRACT,'radius_um':224,'radius_px':448,'nodes':len(nodes),'edges':len(edges),
        'isolates':sum(not n for n in adj),'max_degree':max(map(len,adj),default=0),'wedge_count':sum(len(n)*(len(n)-1)//2 for n in adj),
        'same_S_edges':sum(e['same_S'] for e in edges),'different_S_edges':sum(e['different_S'] for e in edges),
        'config_hash':points['config_hash'],'input_hash':points['input_hash'],
        'csr_semantics':'node_ids maps dense rows to actual parents; neighbors are dense row indices',
        'graph_before_motif':True,'files':{p:c.digest(out/p) for p in ['nodes.parquet','edges.parquet','node_ids.npy','row_offsets.npy','neighbors.npy']}}
    c.write_json(out/'graph_config.json',{'task':task,'config':c.read_json(c.MANIFEST/'config.json')})
    c.write_json(receipt,result); return result
