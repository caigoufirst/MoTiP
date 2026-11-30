"""Independent small fixtures; these do not train on cohort patients."""
from pathlib import Path
from itertools import combinations,permutations
import hashlib,json,math
import numpy as np
from common import write,sha,now
from algorithms import encoder_primitives as e
from algorithms.geometry_primitives import rectangles_by_region,contact_segments,rect_witness
from algorithms.motif_primitives import iter_numeric_window,decode_type
from algorithms.cox_primitives import RidgeCox,CoxObjective
from algorithms.baseline_primitives import LogBreslow
from algorithms.decoder_primitives import recover
from endpoints import allowed,path_endpoint,bootstrap_indices,paired_estimate

def run(c):
    results=[]
    def check(name,value):
        results.append(dict(name=name,passed=bool(value)))
        if not value:raise AssertionError(name)
    for mpp in [.25,.2527,.5,1.]:
        box=e.physical_read_box(center_x_um=56,center_y_um=56,edge_um=112,mpp_x=mpp,mpp_y=mpp,dimensions=(2000,2000))
        check(f'physical_{mpp}',box.in_bounds and box.width==round(112/mpp) and abs(box.realized_center_x_um-56)<=mpp)
    try:e.physical_read_box(center_x_um=56,center_y_um=56,edge_um=112,mpp_x=float('nan'),mpp_y=.5,dimensions=(1000,1000))
    except ValueError:check('missing_MPP_rejected',True)
    else:check('missing_MPP_rejected',False)
    rng=np.random.default_rng(2026103001);rgb=rng.integers(35,230,size=(224,224,3),dtype=np.uint8)
    metrics,mask=e.measure_image_qc(rgb)
    check('support_roundtrip_exact',np.array_equal(mask,e.unpack_support(e.pack_support(mask))))
    check('support_area_exact',int(e.unpack_support(e.pack_support(mask)).sum())*.25==int(mask.sum())/4)
    white=np.full((224,224,3),255,np.uint8);wm,_=e.measure_image_qc(white)
    check('white_excluded','core_low_tissue' in e.core_qc_reasons(wm))
    a=np.array([[0,0,-1],[0,0,1],[-1,1,1]],np.int32)
    check('corner_only_not_contact',(0,1) not in contact_segments(np.array([[0,-1],[-1,1]]),(0,0,2,2)))
    seg=contact_segments(a,(0,0,3,3));check('positive_boundary_contact',sum(abs(x2-x1)+abs(y2-y1) for x1,y1,x2,y2 in seg[(0,1)])==2)
    rects=rectangles_by_region(a,(0,0,3,3));check('rectangle_area_exact',all(sum((x1-x0)*(y1-y0) for x0,y0,x1,y1 in v)==int((a==k).sum()) for k,v in rects.items()))
    check('proximity_exact_112um',rect_witness([0,0,1,1],[225,0,226,1])[0]==224**2)
    nodes={0:3,1:3,2:7,3:9};relations={(0,1):'P',(0,2):'C',(1,2):'P',(2,3):'C'}
    rows=np.concatenate(list(iter_numeric_window(nodes,relations)))
    observed=[]
    for view in ('C','P','U'):
        for n in (2,3):
            for ns in combinations(nodes,n):
                pairs=list(combinations(range(n),2));edges=[relations.get(tuple(sorted((ns[i],ns[j]))),'none') for i,j in pairs]
                codes=[{'none':0,'C':1,'P':2}[x] if view=='U' or x==view else 0 for x in edges]
                if sum(bool(x) for x in codes)<n-1:continue
                candidates=[]
                for perm in permutations(range(n)):
                    states=tuple(nodes[ns[i]] for i in perm)
                    ee=tuple(codes[pairs.index(tuple(sorted((perm[i],perm[j]))))] for i,j in pairs)
                    candidates.append((states,ee))
                st,ed=min(candidates);observed.append((view,st,ed))
    actual=[(v,tuple(s),tuple(ed)) for v,s,ed in map(decode_type,rows[:,5])]
    check('canonical_induced_counts_independent',sorted(actual)==sorted(observed))
    restored={**relations};changed={**relations};changed[(0,1)]='none';changed[(0,1)]=relations[(0,1)]
    check('relation_restore_exact',np.array_equal(rows,np.concatenate(list(iter_numeric_window(nodes,changed)))))
    x=rng.normal(size=(36,4));y=np.array([(i%3!=0,float(i//2+1)) for i in range(36)],dtype=[('event','?'),('time','f8')])
    model=RidgeCox(.1).fit(x,y,np.ones(4));eta=model.predict(x);bl=LogBreslow(eta,y)
    times=np.unique(y['time']);h=0.;reference=[]
    for t in times:
        h+=np.sum(y['event']&(y['time']==t))/np.exp(eta[y['time']>=t]).sum();reference.append(h)
    check('Breslow_independent',np.allclose(np.exp(bl.log_cumulative_hazard_),reference,rtol=1e-12,atol=1e-12))
    edit=x.copy();edit[0]+=np.array([.1,-.05,0,.04]);delta=edit[0]-x[0]
    check('Cox_eta_contribution_sum',abs((model.predict(edit)[0]-eta[0])-sum(delta*model.coef_))<1e-12)
    check('Cox_restore_exact',np.array_equal(model.predict(x.copy()),eta))
    obj=CoxObjective(x,y,np.ones(4),.1);b=np.array([.1,.2,-.1,.05]);_,gradient=obj(b);fd=[]
    for k in range(4):
        d=np.zeros(4);d[k]=1e-6;fd.append((obj(b+d)[0]-obj(b-d)[0])/2e-6)
    check('Cox_gradient_independent',np.allclose(gradient,fd,atol=1e-8,rtol=1e-6))
    q=[.001,.0025,.005,.01,.025];points=[dict(q=v,actual_fraction=v*.8,delta=.001 if i in (2,4) else 0.,state_id=str(i)) for i,v in enumerate(q)]
    ep=path_endpoint(points,'delta',.001);check('threshold_inclusive_minimum_observed',ep['a_star']==.004 and ep['efficiency']==1-.004/.025)
    points[0]['technical_failure']=True;check('incomplete_not_zero',path_endpoint(points,'delta',.001)['efficiency'] is None)
    check('rational_area_boundary',allowed(1,1000,.001) and not allowed(2,1000,.001))
    fold=np.array([0,0,0,1,1,1,1]);idx=bootstrap_indices(fold,10000,2026103002)
    check('bootstrap_fold_strata',all(np.all(fold[idx[:,fold==f]]==f) for f in (0,1)))
    d=np.array([1.,2.,3.,-1.,0.,1.,2.]);est=paired_estimate(d,idx,.975);means=np.mean(d[idx],axis=1)
    check('bootstrap_independent',abs(est['estimate']-sum(d)/len(d))<1e-12 and np.allclose([est['lower'],est['upper']],np.quantile(means,[.0125,.9875]),atol=1e-12))
    coef=np.array([[1,0,-1],[0,-1,0]]);rr=recover(np.eye(3),.01*coef.T)
    check('blind_decoder_full_rank',np.array_equal(rr['answers'],coef.T))
    rr=recover(np.array([[1.,0,0],[0,1,0]]),np.zeros((2,1)));check('nonidentifiable_abstention',np.isnan(rr['answers'][2]).all())
    record=dict(at=now(),passed=all(r['passed'] for r in results),checks=results,
        scope='reviewed primitives and synthetic numerical fixtures; full graph reconstruction and full model pipeline fixtures pending',
        code={str(p.relative_to(Path(__file__).parent)):sha(p) for p in Path(__file__).parent.glob('algorithms/*.py')})
    write(Path(c['work_root'])/'audit/FRONTEND_FIXTURES.json',record)
    print(json.dumps(dict(passed=record['passed'],checks=len(results))),flush=True)
