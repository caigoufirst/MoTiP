#!/usr/bin/env python3
"""Synthetic independent raster/reference checks of complete measurement."""
from local_method.runtime import *
single_threads()
import ast
import itertools
from types import SimpleNamespace
from collections import Counter
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from local_method.full_measurement import support_atoms, locus_footprints, coarse_summary, CompleteAPKernel
from local_method.motif_core import iter_numeric_window, decode_type


def source_function(relative, name):
    path=BUNDLE/'reference_code'/relative
    tree=ast.parse(path.read_text()); node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    ns=dict(np=np,pd=pd,coo_matrix=coo_matrix,csr_matrix=csr_matrix)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
    return ns[name]


def ap_brute(states, rr):
    result={}
    for k in (4,5,6):
        for subset in itertools.combinations(range(len(states)),k):
            seen={subset[0]}
            while True:
                after=seen|{b for a in seen for b in subset if rr[a,b]}
                if after==seen:break
                seen=after
            if len(seen)!=k:continue
            best=None
            for order in itertools.permutations(subset):
                colors=tuple(states[i] for i in order)
                if colors!=tuple(sorted(colors)):continue
                c=0; e=0
                for s in colors:c=c*32+s
                for a,b in itertools.combinations(order,2):e=e*4+int(rr[a,b])
                key=(k<<60)|(c<<(k*(k-1)))|e
                best=key if best is None else min(best,key)
            result[sum(1<<i for i in subset)]=best
    return result


def main():
    checks=[]
    def check(name, passed, **details):
        checks.append(dict(name=name,passed=bool(passed),**details))
        if not passed:raise AssertionError(name)
    try:
        # Integer pixels deliberately include holes, disconnected fragments and
        # support on several cell/window boundaries. No real patient is fitted.
        size=1344; canvas=np.full((size,size),-1,np.int32); rows=[]
        for gr,gc,parent in [(0,0,0),(0,1,1),(1,0,2),(1,1,0),(2,2,3),(2,3,1),(3,2,4),(4,4,2),(5,5,4)]:
            y,x=gr*224,gc*224; patch=np.ones((224,224),bool)
            patch[17:33,25:72]=False; patch[90:95,:]=False; patch[:3,::7]=False
            canvas[y:y+224,x:x+224][patch]=parent
            rows.append(dict(global_grid_row=gr,global_grid_column=gc,region_id=parent,effective_support_pixels=int(patch.sum())))
        support=SimpleNamespace(origin_px=(0,0),frame=pd.DataFrame(rows),
            support=SimpleNamespace(patch=lambda r,c:canvas[r*224:(r+1)*224,c*224:(c+1)*224]>=0))
        atoms=support_atoms(support); brute={}
        yy,xx=np.nonzero(canvas>=0)
        for ci,cj in itertools.product(range(4),repeat=2):
            for parent in range(5):
                good=((xx+224)//448==ci)&((yy+224)//448==cj)&(canvas[yy,xx]==parent)
                if good.any():brute[parent,ci,cj]=(int(good.sum()),int((2*xx[good]+1).sum()),int((2*yy[good]+1).sum()))
        actual={(int(r.region_id),int(r.cell_i),int(r.cell_j)):(int(r.area_px),int(r.x_moment2),int(r.y_moment2)) for r in atoms.itertuples()}
        check('all_atom_areas_and_moments_vs_independent_full_raster',actual==brute,atoms=len(atoms))
        windows=[dict(i=i,j=j,x0_px=-224+448*i,y0_px=-224+448*j,x1_px=672+448*i,y1_px=672+448*j)
                 for i,j in itertools.product(range(3),repeat=2)]
        states={0:3,1:3,2:7,3:9,4:11}; observations=[]
        for wi,w in enumerate(windows):
            a=canvas[max(0,w['y0_px']):min(size,w['y1_px']),max(0,w['x0_px']):min(size,w['x1_px'])]
            ps=sorted(int(v) for v in np.unique(a) if v>=0)
            rel={(a,b):('C' if (a+b+wi)%3 else 'P') for a,b in itertools.combinations(ps,2) if (a*b+wi)%4!=1}
            observations.extend(iter_numeric_window({p:states[p] for p in ps},rel,wi))
        obs=np.concatenate(observations); loci=locus_footprints(obs,windows,atoms)
        all_equal=True
        for r in loci:
            mask=np.zeros_like(canvas,bool); parents=[r[k] for k in ('a','b','c') if r[k]>=0]
            for wi in r['window_ordinals']:
                w=windows[wi]; sl=np.s_[max(0,w['y0_px']):min(size,w['y1_px']),max(0,w['x0_px']):min(size,w['x1_px'])]
                mask[sl]|=np.isin(canvas[sl],parents)
            yy,xx=np.nonzero(mask)
            all_equal &= (r['footprint_area_px'],r['x_moment2'],r['y_moment2'])==(len(xx),int((2*xx+1).sum()),int((2*yy+1).sum()))
        check('every_locus_true_union_vs_independent_pixel_masks',all_equal,loci=len(loci))
        # Separately count spatial components of identical actual observations.
        groups={}
        for r in obs:groups.setdefault(tuple(map(int,r[:5])),set()).add(int(r[6]))
        expected=0; coord={(w['i'],w['j']):i for i,w in enumerate(windows)}
        for members in groups.values():
            todo=set(members)
            while todo:
                pending=[todo.pop()]; expected+=1
                while pending:
                    w=windows[pending.pop()]; i,j=w['i'],w['j']
                    for xy in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
                        u=coord.get(xy)
                        if u in todo:todo.remove(u);pending.append(u)
        check('physical_locus_count_vs_independent_four_neighbor_BFS',len(loci)==expected)
        summary=coarse_summary(loci,states)
        types=sorted({r['type_numeric'] for r in loci}); typelut={t:i for i,t in enumerate(types)}
        keys=summary['coarse_keys']; klut={k:i for i,k in enumerate(keys)}; incidence=[]
        for t in types:
            view,ss,edges=decode_type(t); v=['C','P','U'].index(view)
            if len(ss)==2:roots=[0,1];block=v*3
            else:
                degree=np.zeros(3,int)
                for (a,b),e in zip(itertools.combinations(range(3),2),edges):
                    if e:degree[a]+=1;degree[b]+=1
                roots=range(3) if sum(e>0 for e in edges)==3 else np.flatnonzero(degree==2)
                block=v*3+(2 if sum(e>0 for e in edges)==3 else 1)
            for root in roots:
                key=(block,ss[root],*sorted(s for i,s in enumerate(ss) if i!=root));incidence.append((typelut[t],klut[key]))
        tm=coo_matrix((np.ones(len(incidence)),tuple(np.array(incidence).T)),shape=(len(types),len(keys))).tocsr()
        cg=np.array([k[0]*20+k[1] for k in keys]); rm=csr_matrix((np.ones(len(keys)),(np.arange(len(keys)),cg)),shape=(len(keys),180))
        d=SimpleNamespace(coarse=np.zeros((1,len(keys))),k=len(types),type_coarse=tm,coarse_rootmat=rm,coarse_cg=cg)
        ti=np.array([typelut[r['type_numeric']] for r in loci]); area=np.array([r['footprint_area_px']*.25 for r in loci])
        xy=np.array([[r['x_moment2']/(4*r['footprint_area_px']),r['y_moment2']/(4*r['footprint_area_px'])] for r in loci])
        expected_ar=np.bincount(ti,weights=area,minlength=len(types))@tm
        check('rooted_multiplicity_and_global_area_vs_canonical_type_reference',np.array_equal(expected_ar,summary['area_counts']))
        local=source_function('training_core/new_features.py','local_area')(ti,xy,area,d)
        check('local_coverage_concentration_fraction_vs_reference',all(np.allclose(a,summary[k],rtol=1e-12,atol=1e-12) for a,k in zip(local,['coverage','concentration','valid_fraction'])))
        empty=coarse_summary([],states)
        check('empty_graph_is_explicit_zero_and_empty_flags',empty['n_loci']==0 and empty['root_empty'].sum()==180 and not empty['area_totals'].any())
        kernel=CompleteAPKernel(); rng=np.random.default_rng(2026103001)
        for case in range(3):
            ss=rng.integers(0,6,8); rr=np.triu(rng.integers(0,3,(8,8)),1).astype(np.uint8);rr+=rr.T
            kk,mm=kernel.enumerate(ss,rr); actual=dict(zip(map(int,mm),map(int,kk)))
            check('all_AP_4_5_6_independent_canonicalization_'+str(case),actual==ap_brute(ss,rr),instances=len(kk))
        # A 25-node path has only contiguous connected induced subsets.
        rr=np.zeros((25,25),np.uint8)
        for i in range(24):rr[i,i+1]=rr[i+1,i]=1 if i%2 else 2
        ss=np.arange(25)%20; kk,mm=kernel.enumerate(ss,rr)
        expected_masks={sum(1<<j for j in range(start,start+k)) for k in (4,5,6) for start in range(26-k)}
        check('AP_full_physical_25_parent_bound_no_truncation',set(map(int,mm))==expected_masks and len(mm)==63,instances=len(mm))
        result=dict(passed=True,at=now(),checks=checks,scope='synthetic raster and source numerical comparison; no real cohort fits',
                    real_patient_fits=0,code=artifact(WORK/'code/local_method/full_measurement.py'),validator=artifact(__file__),
                    reference_sources=[artifact(BUNDLE/'reference_code'/p) for p in ['training_core/new_features.py','external_crossed/measurement.py','route_src/contextmotifsurv_v16/tissue_full/compact_support.py']])
    except Exception as ex:
        atomic_json(WORK/'audit/FULL_MEASUREMENT_VALIDATION.json',dict(passed=False,at=now(),checks=checks,error=repr(ex)))
        raise
    atomic_json(WORK/'audit/FULL_MEASUREMENT_VALIDATION.json',result)
    log('full_measurement_synthetic_checks_passed',checks=len(checks))


if __name__=='__main__':main()
