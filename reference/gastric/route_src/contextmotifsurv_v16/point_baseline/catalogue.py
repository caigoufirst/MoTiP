"""Complete point instances, factored source support, and patient exposures."""
from collections import defaultdict,Counter
from itertools import combinations
from pathlib import Path
import math,os
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from . import common as c
from .motifs import canonical_type,iter_induced_tuples,roles_for_bits

SCHEMA=pa.schema([('instance_id',pa.int64()),('instance_key',pa.string()),('type_key',pa.string()),
    ('shape',pa.string()),('parent_ids',pa.list_(pa.int64())),('states',pa.list_(pa.int32())),
    ('edge_bits',pa.list_(pa.int8())),('roles',pa.list_(pa.string())),
    ('representatives_px',pa.list_(pa.list_(pa.int64()))),('pair_distance_sq_px',pa.list_(pa.int64())),
    ('max_pair_distance_um',pa.float64()),('collinear_degenerate',pa.bool_()),
    ('source_area_px',pa.int64())])
TYPE_SCHEMA=pa.schema([('type_key',pa.string()),('node_count',pa.int32()),('shape',pa.string()),('canonical_json',pa.string())])

def csr(out,name,ids,relations):
    offsets=[0];values=[]
    for k in ids:values.extend(sorted(relations.get(k,())));offsets.append(len(values))
    np.save(out/(name+'_offsets.npy'),np.asarray(offsets,np.int64),allow_pickle=False)
    np.save(out/(name+'_values.npy'),np.asarray(values,np.int64),allow_pickle=False)

def build(task,out,stop_after_shards=None,shard_rows=8192):
    out=Path(out);graph=c.read_json(out/'graph_complete.json');assert graph['status']=='complete'
    d=out/'catalogue';d.mkdir(exist_ok=True)
    if (d/'complete.json').exists():return c.read_json(d/'complete.json')
    nodes=pq.read_table(out/'nodes.parquet').to_pylist();byid={int(n['node_id']):n for n in nodes}
    edges={tuple(sorted((int(e['a']),int(e['b'])))) for e in pq.read_table(out/'edges.parquet').to_pylist()}
    types={};counts=Counter();shapes=Counter();type_parents=defaultdict(set);parent_instances=defaultdict(list)
    instance_parents={};instance_types=[];shards=[];batch=[]
    def commit():
        path=d/f'instances_{len(shards):05d}.parquet';meta=path.with_suffix('.json')
        logical=c.key('',batch)
        if meta.exists():
            old=c.read_json(meta);assert old['logical_sha256']==logical and c.digest(path)==old['sha256']
        else:
            c.table(path,batch,SCHEMA);c.write_json(meta,{'logical_sha256':logical,'sha256':c.digest(path),'rows':len(batch)})
        shards.append({'path':str(path),'rows':len(batch),'sha256':c.digest(path)});batch.clear()
    for iid,(parents,shape) in enumerate(iter_induced_tuples(byid,edges)):
        states=tuple(int(byid[p]['state']) for p in parents);pairs=list(combinations(parents,2))
        bits=tuple(int(pair in edges) for pair in pairs)
        typ=canonical_type(states,bits,task['state_schema']);key=typ['type_key'];types[key]=typ
        points=[[int(byid[p]['rep_x_px']),int(byid[p]['rep_y_px'])] for p in parents]
        dd=[(points[a][0]-points[b][0])**2+(points[a][1]-points[b][1])**2 for a,b in combinations(range(len(parents)),2)]
        collinear=len(points)==3 and (points[1][0]-points[0][0])*(points[2][1]-points[0][1])==(points[2][0]-points[0][0])*(points[1][1]-points[0][1])
        row={'instance_id':iid,'instance_key':c.key('qinstance_',[c.NAMESPACE,task['wsi_id'],list(parents)]),
             'type_key':key,'shape':shape,'parent_ids':list(parents),'states':list(states),'edge_bits':list(bits),
             'roles':roles_for_bits(bits,len(parents)),'representatives_px':points,'pair_distance_sq_px':dd,
             'max_pair_distance_um':math.sqrt(max(dd))*.5,'collinear_degenerate':collinear,
             'source_area_px':sum(int(byid[p]['area_px']) for p in parents)}
        batch.append(row);counts[key]+=1;shapes[shape]+=1;type_parents[key].update(parents)
        instance_parents[iid]=parents;instance_types.append(key)
        for p in parents:parent_instances[p].append(iid)
        if len(batch)>=shard_rows:
            commit()
            if stop_after_shards is not None and len(shards)>=stop_after_shards:return {'status':'interrupted_fixture'}
    if batch:commit()
    order=sorted(types);numeric={k:i for i,k in enumerate(order)};parents=sorted(byid)
    c.table(d/'types.parquet',[types[k] for k in order],TYPE_SCHEMA)
    total=sum(int(n['area_px']) for n in nodes);assert total==int(task['support_pixels'])
    features=[]
    for key in order:
        pp=sorted(type_parents[key]);area=sum(int(byid[p]['area_px']) for p in pp)
        features.append({'type_key':key,'patient_id':task['patient_id'],'wsi_id':task['wsi_id'],
            'instance_count':counts[key],'participating_parent_count':len(pp),'source_area_px':area,
            'source_area_fraction':area/total,'instance_density_per_mm2':counts[key]/(total*.25/1e6),
            'presence':True,'support_role':'source_region_union','cell_carrier_defined':False})
    feature_schema=pa.schema([('type_key',pa.string()),('patient_id',pa.string()),('wsi_id',pa.string()),
        ('instance_count',pa.int64()),('participating_parent_count',pa.int64()),('source_area_px',pa.int64()),
        ('source_area_fraction',pa.float64()),('instance_density_per_mm2',pa.float64()),('presence',pa.bool_()),
        ('support_role',pa.string()),('cell_carrier_defined',pa.bool_())])
    c.table(d/'patient_type_features.parquet',features,feature_schema)
    np.save(d/'parent_ids.npy',np.asarray(parents,np.int64),allow_pickle=False)
    np.save(d/'instance_type_numeric.npy',np.asarray([numeric[k] for k in instance_types],np.int64),allow_pickle=False)
    csr(d,'instance_parent',range(len(instance_types)),instance_parents)
    csr(d,'parent_instance',parents,parent_instances)
    csr(d,'type_parent',order,type_parents)
    parent_atoms={p:byid[p]['parent_atom_ids'] for p in parents};csr(d,'parent_atom',parents,parent_atoms)
    result={'status':'complete','namespace':c.NAMESPACE,'instances':len(instance_types),'types':len(types),'shape_counts':dict(shapes),
        'graph_sha256':c.digest(out/'graph_complete.json'),'graph_before_motif':True,'instance_shards':shards,
        'source_atoms_path':str(Path(task['o_output_dir'])/'support/atoms.parquet'),
        'parent_mapping_path':task['parent_patch_mapping'],'source_area_px':total,
        'source_support_factorization':'instance -> parent -> immutable source atoms; parent -> instances',
        'support_role':'source_region_union','cell_carrier_defined':False,'unique_cell_host_status':'cell_carrier_not_defined',
        'old_CP_instance_correspondence':'not_computed; predictive representation comparison is registered separately',
        'locus_definition':'not_applicable; one instance per actual unordered parent set', 'UTC':c.now()}
    assert counts.total()==len(instance_types) and shapes['dyad']==len(edges)
    assert graph['wedge_count']==shapes['open_path']+3*shapes['triangle']
    c.write_json(d/'complete.json',result);return result

def query_source(task,point_um):
    """All point instances generated by the parent containing a true D point."""
    from ..v16_3o.geometry_support import ParentSupport
    x,y=(math.floor(float(v)*2) for v in point_um);support=ParentSupport(task)
    rid=int(support.read_global(y,y+1,x,x+1)[0,0])
    base={'support_role':'source_region_union','cell_carrier_defined':False}
    if rid<0:return dict(base,status='invalid_support',instances=[])
    out=c.DATA/'slides'/task['wsi_id']/'catalogue'
    if not (out/'complete.json').exists():return dict(base,status='input_unknown',instances=[])
    pp=np.load(out/'parent_ids.npy',mmap_mode='r');i=int(np.searchsorted(pp,rid));assert pp[i]==rid
    offsets=np.load(out/'parent_instance_offsets.npy',mmap_mode='r');values=np.load(out/'parent_instance_values.npy',mmap_mode='r')
    ids=values[offsets[i]:offsets[i+1]].tolist()
    return dict(base,status='source_membership' if ids else 'source_unassigned',parent_id=rid,instances=ids)
