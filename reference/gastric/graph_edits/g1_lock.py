from measurement import *
from scipy.optimize import linear_sum_assignment

OPS=['G_C02_BC_CP','G_TRI_PCP_OPEN','G_TRI_PCC_OPEN','G_TRI_PPP_OPEN']
def c02_role(g,w,mask):
    ps=g.nodes[w];ids=[int(ps[j]) for j in range(len(ps)) if int(mask)&(1<<j)]
    assert len(ids)==4
    expected={(0,1):1,(0,2):2,(0,3):0,(1,2):1,(1,3):2,(2,3):1}
    mappings=[]
    for ix in itertools.permutations(ids):
        if [int(g.states[p]) for p in ix]!=[1,15,1,15]:continue
        rr=g.matrices[w];pos=g.pos[w]
        if all(int(rr[pos[ix[a]],pos[ix[b]]])==v for (a,b),v in expected.items()):mappings.append(ix)
    assert mappings,(g.patient,w,ids,'C02 colored isomorphism failure')
    roles={tuple(sorted((ix[1],ix[2]))) for ix in mappings}
    assert len(roles)==1
    return next(iter(roles)),ids,mappings

def memberships(g):
    membership=[];pools={op:set() for op in OPS};exposure=defaultdict(Counter)
    # Actual original graph AP enumeration; the historical file is used only as
    # an independent aggregate identity reference, never as an edited locus list.
    g.base_ap={}
    g.coord_index={(w['i'],w['j']):i for i,w in enumerate(g.windows)}
    tricodes={tri_numeric('S02.S02.S19|'+bg):bg for bg in ['PCP','PCC','PPP']}
    for w in range(g.nw):
        rr=g.matrices[w];ps=g.nodes[w];keys,masks=g.ap(w,rr);g.base_ap[w]=(keys,masks)
        for mask in masks[keys==4611686018567829590]:
            ab,ids,mp=c02_role(g,w,mask);pools[OPS[0]].add(ab)
            membership.append(dict(patient_id=g.patient,slide=g.record.wsi_id,operation_id=OPS[0],background='C02',a=ab[0],b=ab[1],window_ordinal=w,nodes=json.dumps(ids),original_key='4611686018567829590',canonical_mappings=json.dumps(mp)))
        if w>=g.coarse_nw:continue
        s2=[int(p) for p in ps if g.states[p]==2];s19=[int(p) for p in ps if g.states[p]==19]
        for a,b in itertools.combinations(s2,2):
            for c in s19:
                p=g.pos[w];ee=[int(rr[p[a],p[b]]),int(rr[p[a],p[c]]),int(rr[p[b],p[c]])]
                if not all(ee):continue
                assert ee[0]==2,'Same-S contact contract violation'
                num=2300000+int(canonical_lookup()[2*400+2*20+19,ee[0]+3*ee[1]+9*ee[2]])
                if num not in tricodes:continue
                bg=tricodes[num];op='G_TRI_'+bg+'_OPEN';ab=tuple(sorted((a,b)));pools[op].add(ab)
                exposure[ab][bg]+=1
                membership.append(dict(patient_id=g.patient,slide=g.record.wsi_id,operation_id=op,background=bg,a=ab[0],b=ab[1],window_ordinal=w,nodes=json.dumps([a,b,c]),original_key='S02.S02.S19|'+bg,canonical_mappings='sorted states; equal-S endpoint symmetry resolved by canonical edge code'))
    assert sum(1 for r in membership if r['background']=='C02')==int(g.record.C02_window_instance_count)
    for op,field in zip(OPS,['C02_window_instance_count','PCP_unique_locus_count','PCC_unique_locus_count','PPP_unique_locus_count']):
        assert bool(pools[op]) == (int(getattr(g.record,field))>0),(g.patient,op,'original count versus located role mismatch')
    return pools,membership,exposure

def edge_features(g,pools,exposure):
    neighbors={rel:defaultdict(set) for rel in ['C','P','U']}
    for ab,profile in g.profiles.items():
        vals=set(profile.values())
        for rel,code in [('C',1),('P',2)]:
            if code in vals:
                a,b=ab;neighbors[rel][a].add(b);neighbors[rel][b].add(a);neighbors['U'][a].add(b);neighbors['U'][b].add(a)
    candidates=[]
    for (a,b),profile in sorted(g.profiles.items()):
        ss=tuple(sorted((int(g.states[a]),int(g.states[b]))));vals=set(profile.values())
        operator='C_to_P' if ss==(1,15) and 1 in vals else 'P_to_none' if ss==(2,2) and 2 in vals else None
        if operator is None:continue
        code=1 if operator=='C_to_P' else 2
        aa,bb=(a,b) if (g.states[a],a)<=(g.states[b],b) else (b,a)
        witness=[]
        for w,v in profile.items():
            if v==code:
                e=g.edge_witness[(w,a,b)];witness.append(e['length_px']*.5 if code==1 else math.sqrt(e['distance_sq'])*.5)
        scalar=[];vectors=[];empty=[]
        for p in [aa,bb]:
            scalar.extend([math.log1p(g.parent_area[p]),math.log1p(len(neighbors['C'][p])),math.log1p(len(neighbors['P'][p]))])
            for rel in ['C','U']:
                ns=neighbors[rel][p];vectors.append(np.bincount(g.states[list(ns)],minlength=20)/len(ns) if ns else np.zeros(20));empty.append(not bool(ns))
        scalar.extend([math.log1p(float(np.median(witness))),math.log1p(len(profile))])
        candidates.append(dict(patient_id=g.patient,slide=g.record.wsi_id,a=a,b=b,endpoint_a=aa,endpoint_b=bb,states=ss,operator=operator,relation_set=tuple(sorted(vals)),scalars=np.array(scalar),vectors=np.array(vectors),empty=np.array(empty),areas=np.array([g.parent_area[aa],g.parent_area[bb]]),M_C02=(a,b) in pools[OPS[0]],M_PCP=(a,b) in pools[OPS[1]],M_PCC=(a,b) in pools[OPS[2]],M_PPP=(a,b) in pools[OPS[3]],PCC_exposure=int(exposure[(a,b)]['PCC']),PCP_exposure=int(exposure[(a,b)]['PCP']),PPP_exposure=int(exposure[(a,b)]['PPP']),coobserved_windows=tuple(sorted(profile)),window_relations=tuple(profile[w] for w in sorted(profile)),original_witness_median=float(np.median(witness))))
    return candidates

def match_cost(m,l,sd):
    if m['relation_set']!=l['relation_set']:return None
    best=None
    for flip in [False,True] if m['states'][0]==m['states'][1] else [False]:
        ix=[3,4,5,0,1,2,6,7] if flip else list(range(8));vix=[2,3,0,1] if flip else list(range(4));aix=[1,0] if flip else [0,1]
        diff=abs(m['scalars']-l['scalars'][ix]);zero=sd<=1e-15
        if np.any(diff[zero]>1e-14) or np.any(diff[~zero]>.5*sd[~zero]+1e-14):continue
        if np.any(abs(l['areas'][aix]-m['areas'])/m['areas']>.1+1e-14):continue
        if not np.array_equal(m['empty'],l['empty'][vix]):continue
        tv=.5*abs(m['vectors']-l['vectors'][vix]).sum(1)
        if np.any(tv>.25+1e-14):continue
        cost=float(np.sum((diff[~zero]/sd[~zero])**2)+tv@tv)
        cand=(cost,flip,float((diff[~zero]/sd[~zero]).max(initial=0)),float(tv.max(initial=0)))
        if best is None or cand<best:best=cand
    return best

def main():
    assert read(OUT/'G0_COMPLETE.json')['passed']
    ds=Repository();allc=[];allm=[];overlaps=[];graphs={}
    for r in ds.cases.itertuples():
        g=PatientGraph(ds,r);pools,member,exposure=memberships(g);c=edge_features(g,pools,exposure)
        allc.extend(c);allm.extend(member)
        for (a,b),e in exposure.items():overlaps.append(dict(patient_id=g.patient,slide=r.wsi_id,a=a,b=b,PCC=e['PCC'],PCP=e['PCP'],PPP=e['PPP'],target_background_count=sum(e[x]>0 for x in ['PCC','PCP','PPP']),unit='unique_physical_parent_pair; exposure counts are window instances'))
        dump(g.cache/'g1_graph.pkl',g)
        say('G1_LOCALIZED',patient=g.patient,windows=g.nw,candidates=len(c),target_edges={op:len(v) for op,v in pools.items()})
    scales={}
    for operator in ['C_to_P','P_to_none']:
        vals=[c['scalars'] for c in allc if c['operator']==operator]
        if operator=='P_to_none':vals=vals+[v[[3,4,5,0,1,2,6,7]] for v in vals]
        scales[operator]=np.std(vals,axis=0)
    js(OUT/'matching_scales.json',dict(frozen_at=now(),population='fixed 12 original training cases; all eligible candidate physical pairs; equal-state endpoints symmetrized',units='area um2, contact length um, Euclidean distance um',scalar_order=['end0_log1p_area','end0_log1p_C_unique_degree','end0_log1p_P_unique_degree','end1_log1p_area','end1_log1p_C_unique_degree','end1_log1p_P_unique_degree','log1p_relevant_window_witness_median','log1p_all_coobserved_window_count'],SD=scales))
    matches=[];capacity=[];masks=[];maskmap={};labels=[];nonestimable=[]
    def addmask(patient,op,arm,edges,kind,seed=None,b=None,k=None):
        edges=tuple(sorted(set(edges)));operator='C_to_P' if op==OPS[0] else 'P_to_none'
        if edges:
            key=(patient,operator,edges);digest=hashlib.sha256(json.dumps(clean(key),separators=(',',':')).encode()).hexdigest()[:24]
            mid='mask_'+digest
            if key not in maskmap:
                maskmap[key]=mid;masks.append(dict(mask_id=mid,patient_id=patient,operator=operator,edges=edges,unique_edges=len(edges)))
            status='executable'
        else:mid='zero_'+patient;status='zero_reference' if b==0 else 'not_intervenable_k0'
        labels.append(dict(mask_id=mid,patient_id=patient,operation_id=op,arm=arm,kind=kind,seed=seed,b=b,k=len(edges),status=status))
    for r in ds.cases.itertuples():
        candidates=[c for c in allc if c['patient_id']==r.patient_id]
        for op in OPS:
            flag={OPS[0]:'M_C02',OPS[1]:'M_PCP',OPS[2]:'M_PCC',OPS[3]:'M_PPP'}[op]
            operator='C_to_P' if op==OPS[0] else 'P_to_none'
            M=sorted([c for c in candidates if c[flag]],key=lambda c:(c['a'],c['b']))
            L=sorted([c for c in candidates if c['operator']==operator and (not c['M_C02'] if op==OPS[0] else not any(c[k] for k in ['M_PCP','M_PCC','M_PPP']))],key=lambda c:(c['a'],c['b']))
            n,m=len(M),len(L);cost=np.full((n,m+n),1e6);eligible={}
            for i,target in enumerate(M):
                for j,control in enumerate(L):
                    c=match_cost(target,control,scales[operator])
                    if c is not None:
                        # A sub-ulp deterministic tie term is not allowed to
                        # displace scientifically distinct costs. Sorted rows,
                        # columns and deterministic LAP tie handling suffice.
                        cost[i,j]=c[0];eligible[(i,j)]=c
            for i in range(n):cost[i,m+i]=10000
            aa,bb=linear_sum_assignment(cost);paired=[]
            for i,j in zip(aa,bb):
                if j>=m or (i,j) not in eligible:continue
                target,control=M[i],L[j];cc=eligible[(i,j)];row=dict(patient_id=r.patient_id,slide=r.wsi_id,operation_id=op,M_a=target['a'],M_b=target['b'],L_a=control['a'],L_b=control['b'],cost=cc[0],endpoint_flip=cc[1],max_standardized_scalar_difference=cc[2],max_neighborhood_TV=cc[3],relation_set=json.dumps(target['relation_set']))
                matches.append(row);paired.append(row)
            paired.sort(key=lambda c:(c['M_a'],c['M_b'],c['L_a'],c['L_b']))
            K=min(len(paired),8);capacity.append(dict(patient_id=r.patient_id,operation_id=op,M_unique_edges=n,L_candidates=m,eligible_pair_links=len(eligible),maximum_matching_count=len(paired),K=K,k_b0=0,k_b025=K//4,k_b05=K//2,status='matched' if paired else 'unmatched_no_specificity_claim'))
            if not paired:nonestimable.append(dict(patient_id=r.patient_id,operation_id=op,kind='strict_matching_capacity_zero',status='unmatched_no_specificity_claim',reason='No one-to-one pair satisfies all frozen exact conditions and calipers; cases and calipers unchanged'))
            probe=paired[0] if paired else None
            medge=(probe['M_a'],probe['M_b']) if probe else (M[0]['a'],M[0]['b'])
            addmask(r.patient_id,op,'M',[medge],'unit_probe')
            if probe:addmask(r.patient_id,op,'L',[(probe['L_a'],probe['L_b'])],'unit_probe')
            for seed in CFG['dose']['seeds']:
                order=np.random.default_rng(seed).permutation(len(paired))
                for b,k in [(0.,0),(.25,K//4),(.5,K//2)]:
                    for arm in ['M','L']:
                        ed=[(paired[j][arm+'_a'],paired[j][arm+'_b']) for j in order[:k]]
                        addmask(r.patient_id,op,arm,ed,'batch',seed,b,k)
    serial=[]
    for c in allc:
        d=dict(c)
        for k in ['states','relation_set','scalars','vectors','empty','areas','coobserved_windows','window_relations']:d[k]=json.dumps(clean(d[k]),separators=(',',':'))
        serial.append(d)
    save('edge_role_catalog.parquet',serial);save('edge_matching.tsv',matches);save('matching_capacity.tsv',capacity);save('edge_membership_overlap.tsv',overlaps);save('target_instance_memberships.parquet',allm)
    save('edit_masks.tsv',[dict(**{k:v for k,v in m.items() if k!='edges'},edges=json.dumps(m['edges'])) for m in masks]);save('edit_mask_labels.tsv',labels);save('nonestimable_items.tsv',nonestimable)
    dump(RUN/'inputs/locked_masks.pkl',dict(masks=masks,labels=labels,candidates=allc,matches=matches,capacity=capacity))
    lock=read(OUT/'DESIGN_LOCK.json');lock.update(status='final_locked_before_any_nonzero_prediction',G1_locked_at=now(),matching_capacity=capacity,unique_nonzero_masks=len(masks),mask_labels=len(labels),matching_scales_sha256=sha(OUT/'matching_scales.json'),edge_matching_sha256=sha(OUT/'edge_matching.tsv'),masks_sha256=sha(RUN/'inputs/locked_masks.pkl'))
    js(OUT/'DESIGN_LOCK.json',lock);js(RUN/'locks/DESIGN_LOCK.json',lock)
    js(OUT/'G1_COMPLETE.json',dict(passed=True,completed_at=now(),patients=12,operations=4,nonzero_unique_masks=len(masks),maximum_before_dedup=1056,risk_predictions_so_far=0,matching_capacity=capacity))
    say('G1_COMPLETE',unique_masks=len(masks),matched_patient_operations=sum(c['K']>0 for c in capacity))
if __name__=='__main__':main()
