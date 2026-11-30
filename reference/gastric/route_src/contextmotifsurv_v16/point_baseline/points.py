"""Exact nearest D pixel center, with atom lower-bound certificates."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import math
import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import label
from ..v16_3o.geometry_support import ParentSupport
from . import common as c

def bbox_lower_bound(atom,A,Mx,My):
    """Integer numerator for continuous pixel-center bbox distance squared."""
    total=0
    for lo,hi,m in [('x0_px','x1_px',Mx),('y0_px','y1_px',My)]:
        low=(2*int(atom[lo])+1)*A
        high=(2*int(atom[hi])-1)*A
        d=low-m if m<low else m-high if m>high else 0
        total+=d*d
    return total

def nearest_mask(mask,x0,y0,A,Mx,My):
    """All occupied rows; nearest actual x on either side, exact Python ints.

    For fixed y the x term is convex, so only the predecessor/successor of
    (Mx-A)/(2A) in that row can minimize it. No floating tolerance is used.
    """
    A,Mx,My,x0,y0=map(int,(A,Mx,My,x0,y0))
    if A<=0: raise ValueError('empty parent')
    target_floor=(Mx-A)//(2*A)-x0
    best=None; ties=0
    for yy in np.flatnonzero(np.any(mask,axis=1)):
        xs=np.flatnonzero(mask[yy]); k=int(np.searchsorted(xs,target_floor,side='right'))
        for xx in xs[max(0,k-1):min(len(xs),k+1)]:
            x,y=x0+int(xx),y0+int(yy)
            score=((2*x+1)*A-Mx)**2+((2*y+1)*A-My)**2
            value=(score,y,x)
            if best is None or score<best[0]: best=value; ties=1
            elif score==best[0]: ties+=1; best=min(best,value)
    if best is None: raise ValueError('atom has no parent D')
    return (*best,ties)

def build_points(task,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    binding=c.check_inputs()
    config=c.read_json(c.MANIFEST/'config.json')
    contract_hash=c.key('',config)
    if (out/'points_complete.json').exists():
        old=c.read_json(out/'points_complete.json')
        assert old['config_hash']==contract_hash and old['input_hash']==binding['binding_hash']
        for name,sha in old['files'].items(): assert c.digest(out/name)==sha
        return old
    support=ParentSupport(task)
    sd=Path(task['o_output_dir'])/'support'
    atoms=pq.read_table(sd/'atoms.parquet').to_pylist()
    fact=c.read_json(sd/'factorization.json')
    assert fact['status']=='complete' and fact['input_unknown_area_px']==0
    bx,by=int(fact['base_x']),int(fact['base_y'])
    grouped=defaultdict(list)
    for atom in atoms:
        assert atom['input_complete']==1
        grouped[int(atom['region_id'])].append(atom)
    assert set(grouped)==set(support.states)
    regions={int(r.region_id):r for r in support.regions.itertuples()}
    patchmap={int(r.patch_index):r for r in support.frame.itertuples()}
    # At most all 224um cells for these three small cached baseline supports;
    # integer labels only, shared by all parents. LRU bounds RSS (~256 MiB).
    @lru_cache(maxsize=160)
    def cell(i,j): return support.read_window((bx+i*448,by+j*448,bx+(i+1)*448,by+(j+1)*448))
    nodes=[]; evidence=[]
    for rid,aa in sorted(grouped.items()):
        A=sum(int(a['area_px']) for a in aa)
        Mx=sum(int(a['x_moment2']) for a in aa); My=sum(int(a['y_moment2']) for a in aa)
        assert A==int(regions[rid].effective_support_pixels)>0
        ordered=sorted((bbox_lower_bound(a,A,Mx,My),int(a['atom_id']),a) for a in aa)
        best=None; ties=0; chosen=None
        for lower,aid,atom in ordered:
            pruned=best is not None and lower>best[0]
            er={'parent_id':rid,'atom_id':aid,'lower_bound':str(lower),'visited':not pruned,'pruned':pruned,
                'candidate_score':None,'candidate_x_px':None,'candidate_y_px':None,'tie_count':0}
            if not pruned:
                i,j=int(atom['cell_i']),int(atom['cell_j']); labels,patches=cell(i,j)
                mask=labels==rid
                assert int(mask.sum())==int(atom['area_px'])
                score,y,x,nt=nearest_mask(mask,bx+i*448,by+j*448,A,Mx,My)
                er.update(candidate_score=str(score),candidate_x_px=x,candidate_y_px=y,tie_count=nt)
                cand=(score,y,x)
                if best is None or score<best[0]: best=cand; ties=nt; chosen=atom
                elif score==best[0]:
                    ties+=nt
                    if cand<best: best=cand; chosen=atom
            evidence.append(er)
        score,y,x=best
        labels,patches=cell(int(chosen['cell_i']),int(chosen['cell_j']))
        cx=bx+int(chosen['cell_i'])*448; cy=by+int(chosen['cell_j'])*448
        assert int(labels[y-cy,x-cx])==rid
        pi=int(patches[y-cy,x-cx]); patch=patchmap[pi]
        assert int(patch.region_id)==rid
        components,ncomp=label(labels==rid)
        component=int(components[y-cy,x-cx]); fragment_area=int(np.count_nonzero(components==component))
        x0=min(int(a['x0_px']) for a in aa); y0=min(int(a['y0_px']) for a in aa)
        x1=max(int(a['x1_px']) for a in aa); y1=max(int(a['y1_px']) for a in aa)
        centroid_x=Mx/(4*A); centroid_y=My/(4*A)
        floor_x=Mx//(2*A); floor_y=My//(2*A)
        at_centroid=int(support.read_global(floor_y,floor_y+1,floor_x,floor_x+1)[0,0])==rid
        nodes.append({'wsi_id':task['wsi_id'],'patient_id':task['patient_id'],
            'node_id':rid,'parent_id':rid,'region_id':rid,
            'node_key':c.key('qnode_',[c.NAMESPACE,task['wsi_id'],rid]),'state':support.states[rid],'S':support.states[rid],
            'state_label':f'S{support.states[rid]}','state_index_convention':'raw frozen zero-based; displayed S=state',
            'area_px':A,'area_um2':A*.25,'x_moment2':Mx,'y_moment2':My,
            'area_centroid_x_um':centroid_x,'area_centroid_y_um':centroid_y,
            'rep_x_px':x,'rep_y_px':y,'rep_x_um':(x+.5)*.5,'rep_y_um':(y+.5)*.5,
            'best_score':str(score),'tie_count':ties,'tie_rule':'minimum global (y_px,x_px)',
            'projection_distance_um':math.sqrt(score)/(4*A),'atom_id':int(chosen['atom_id']),
            'patch_index':pi,'patch_id':patch.patch_id,'parent_patch_ids':support.frame.loc[support.frame.region_id==rid,'patch_id'].tolist(),
            'parent_atom_ids':sorted(int(a['atom_id']) for a in aa),
            'global_grid_row':int(patch.global_grid_row),'global_grid_column':int(patch.global_grid_column),
            'x0_px':x0,'y0_px':y0,'x1_px':x1,'y1_px':y1,
            'bbox_width_um':(x1-x0)*.5,'bbox_height_um':(y1-y0)*.5,
            'bbox_span_um':math.hypot(x1-x0,y1-y0)*.5,'equivalent_area_radius_um':math.sqrt(A*.25/math.pi),
            'atom_fragment_area_px':fragment_area,'atom_fragment_fraction':fragment_area/int(chosen['area_px']),
            'atom_fragment_parent_area_fraction':fragment_area/A,'atom_fragment_count':int(ncomp),
            'fragment_diagnostic_scope':'chosen_atom_only_not_global_parent_component',
            'centroid_half_open_pixel_in_parent':at_centroid,
            'support_extends_outside_point_radius_bbox':max(abs(x0-x),abs(x1-1-x),abs(y0-y),abs(y1-1-y))>448,
            'parent_D_global_connectivity':'not_assumed; may_be_disconnected',
            'support_role':'source_region_union','cell_carrier_defined':False,
            'unique_cell_host_status':'cell_carrier_not_defined','input_status':'complete'})
        if len(nodes)%200==0: print(task['wsi_id'],'points',len(nodes),flush=True)
    assert len(nodes)==int(task['expected_parents'])
    assert len({(n['rep_x_px'],n['rep_y_px']) for n in nodes})==len(nodes)
    assert len({n['patch_id'] for n in nodes})==len(nodes)
    c.table(out/'point_nodes.parquet',nodes); c.table(out/'evidence.parquet',evidence)
    receipt={'status':'complete','UTC':c.now(),'nodes':len(nodes),'atoms':len(atoms),
        'area_px':sum(n['area_px'] for n in nodes),'config_hash':contract_hash,'input_hash':binding['binding_hash'],
        'point_contract':c.POINT_CONTRACT,'visited_atoms':sum(e['visited'] for e in evidence),
        'pruned_atoms':sum(e['pruned'] for e in evidence),'cell_cache':list(cell.cache_info()),
        'files':{p:c.digest(out/p) for p in ['point_nodes.parquet','evidence.parquet']}}
    c.write_json(out/'points_complete.json',receipt)
    return receipt
