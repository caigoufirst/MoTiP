"""Original-only external query/capacity lock using the original V1.21/V1.23 rules."""
from external_original import *
from design import hash_order,allowed,Q,SEEDS
from channel_oracle import gap_labels,full20_labels
from execute_support import make_ops
from input_support import audit,model_id
from engine import factor_record
from fractions import Fraction

LROOT=Path('/data/yixuandai/baseline_motif_same_permission_v1_23_20261019_170231')
RSEEDS=[2026102301,2026102302,2026102303,2026102304,2026102305]
TYPES={'PCP':2323216,'PCC':2323215,'PPP':2323219}

def original(patient):
    folder=RUN/'datasets/originals'/patient;receipt=read(folder/'COMPLETE.json');m=read(RUN/'datasets/inputs'/patient/'explicit_manifest.json')
    encoding=read(RUN/'datasets/inputs'/patient/'ENCODING_COMPLETE.json')
    for name,digest in encoding['sha256'].items():assert sha(RUN/'datasets/inputs'/patient/name)==digest,('encoded source changed',patient,name)
    src=sparse_source(m)
    path=folder/'original_runtime.pkl.gz'
    if path.exists():
        if 'original_runtime_sha256' in receipt:assert sha(path)==receipt['original_runtime_sha256']
        with gzip.open(track(path),'rb') as f:state=pickle.load(f)
        g=RebuiltGraph.__new__(RebuiltGraph);g.__dict__.update(state);g.src=src;g.ds=src.ds;g.kernel=APKernal()
    else:
        # Early engineering artifacts predate the runtime snapshot; genuine original replay, separately accounted.
        g=build('ORIGINAL_SNAPSHOT','saved_original_replay',src,src.states.copy(),'accepted_original_replay')
        with gzip.open(path,'wb',compresslevel=3) as f:pickle.dump({k:v for k,v in g.__dict__.items() if k not in ['src','ds','kernel']},f,protocol=5)
    assert g.graph_hash==receipt['graph_hash'] and g.input_hash==receipt['input_hash'] and np.array_equal(g.labels,src.states)
    return src,relation_bind(g),m

def edge_covariates(g):
    scale=read(LROOT/'results/MATCH_SCALE_LOCK.json');names=scale['covariates'];degrees={k:defaultdict(set) for k in ['C','P','U']}
    for (a,b),profile in g.profiles.items():
        codes=set(profile.values())
        for code,name in [(1,'C'),(2,'P')]:
            if code in codes:degrees[name][a].add(b);degrees[name][b].add(a)
        if codes&{1,2}:degrees['U'][a].add(b);degrees['U'][b].add(a)
    hist={}
    for p in range(g.np):
        x=np.bincount([g.states[q] for q in degrees['U'][p]],minlength=20).astype(float)
        if x.sum():x/=x.sum()
        hist[p]=x
    distances=defaultdict(list)
    for w,a,b,code,length,d in g.geometry_rows:
        if d>=0:distances[a,b].append(d)
    records=[]
    for (a,b),profile in sorted(g.profiles.items()):
        if g.states[a]!=2 or g.states[b]!=2 or 2 not in profile.values():continue
        ds=distances[a,b];gap=float(np.sqrt(min(ds))*.5) if ds else np.nan;v=sorted([np.log1p(g.parent_area[a]),np.log1p(g.parent_area[b])])
        for name in ['C','P','U']:v+=sorted([len(degrees[name][a]),len(degrees[name][b])])
        v+=[gap];v+=list((hist[a]+hist[b])/2)+list(abs(hist[a]-hist[b]));assert len(v)==len(names)
        records.append(dict(edge_id=g.patient+'|'+g.src.record.wsi_id+'|'+str(a)+'|'+str(b),a=a,b=b,**dict(zip(names,v))))
    return records,scale

def plan(patient):
    output=RUN/'datasets/design'/(patient+'.json');output.parent.mkdir(exist_ok=True)
    if output.exists():return read(output)
    src,g,m=original(patient);total=int(src.pixels[src.states==2].sum());members=defaultdict(set);role_rows=[];candidates={k:set() for k in TYPES};loci={k:[] for k in TYPES};exposure=defaultdict(Counter)
    for lid,r in enumerate(g.base_loci):
        if r[3]!=2 or r[5] not in TYPES.values():continue
        typ=next(k for k,v in TYPES.items() if v==r[5]);ns=list(r[:3]);twos=[p for p in ns if g.states[p]==2];c19=next(p for p in ns if g.states[p]==19);pair=tuple(sorted(twos));candidates[typ].add(pair);exposure[pair][typ]+=1;loci[typ].append((lid,r))
        if typ=='PCP':
            for w in r[6]:
                a=next(p for p in twos if g.matrices[w][g.pos[w][p],g.pos[w][c19]]==1)
                units=[i for i in g.unit_support(r) if g.patch_parent[i]==a]
                assert units and all(src.states[i]==2 for i in units)
                members[a].update(units);role_rows.append(dict(locus_id=lid,parent=a,patch_indices=units,windows=list(r[6])))
                break
    eligible=total>0 and bool(members);masks={};aliases=[];parentorders=[];edge_queries=[];definitions={};original_hash=ah(src.states)
    def tissue(labels,arm,seed,q,**meta):
        changed=np.flatnonzero(labels!=src.states);px=int(src.pixels[changed].sum());mid='original' if not len(changed) else patient+'_T_'+hash_order('V1.21',patient,src.record.wsi_id,original_hash,ah(labels),ah(src.ids))[:18]
        if px and mid not in masks:
            folder=RUN/'datasets/masks'/mid;folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/'labels.npz',original=src.states,edited=labels,patch_ids=src.ids,pixels=src.pixels)
            masks[mid]=dict(mask_id=mid,kind='tissue',labels_path=str(folder/'labels.npz'),labels_sha256=sha(folder/'labels.npz'),labels_hash=ah(labels),changed_pixels=px,actual_fraction_S02=px/total)
        row=dict(method=arm,seed=seed,q=q,state_id=mid,status='legal_nonzero' if px else 'no_action_within_budget',changed_pixels=px,actual_fraction_S02=px/total if total else None,**meta);aliases.append(row);return row
    def relation(pair,before=2,after=0):
        ops=make_ops(g,pair,before,after);identity=hash_order('EXT3_PHYSICAL_RELATION',patient,repr(ops));mid=patient+'_R_'+identity[:20]
        masks.setdefault(mid,dict(mask_id=mid,kind='relation',pair=list(pair),operations=ops,changed_pixels=0,actual_fraction_S02=None));return mid
    if eligible:
        d2,labels,runner=assign_features(m);assert np.array_equal(labels,src.states);gap=d2[np.arange(len(labels)),runner]-d2[np.arange(len(labels)),labels]
        distpath=RUN/'cache'/patient/'frozen_distances.npz';np.savez_compressed(distpath,squared_distances=d2,labels=labels,runner_up=runner,gap=gap,patch_ids=src.ids,pixels=src.pixels)
        for seed in SEEDS:
            order=[]
            for parent,units in members.items():
                for i in sorted(units,key=lambda i:hash_order('V1.21','patch',seed,src.record.wsi_id,int(parent),src.ids[i])):
                    if allowed(src.pixels[i],total,Q[-1]):order.append((int(parent),int(i)));break
            order.sort(key=lambda z:hash_order('V1.21','parent',seed,src.record.wsi_id,z[0]));parentorders.append(dict(seed=seed,parent_patch_sequence=order))
            for q in Q:
                chosen=[];area=0
                for parent,i in order:
                    if not allowed(area+int(src.pixels[i]),total,q):break
                    chosen.append(i);area+=int(src.pixels[i])
                lab=src.states.copy();lab[chosen]=19;tissue(lab,'M19',seed,q,selected_patch_indices=chosen)
        steps=defaultdict(list)
        for i in np.flatnonzero(src.states==2):
            h=float(gap[i]) if runner[i]<2 else float(np.nextafter(gap[i],np.inf))
            if h==0:h=float(np.nextafter(0.,np.inf))
            steps[h].append(int(i))
        cumulative=0;platforms=[dict(h=0.,pixels=0)]
        for h,units in sorted(steps.items()):cumulative+=int(src.pixels[units].sum());platforms.append(dict(h=h,pixels=cumulative))
        for q in Q:
            best=max((p for p in platforms if allowed(p['pixels'],total,q)),key=lambda p:(p['pixels'],-p['h']));lab=gap_labels(src.states,runner,gap,best['h']);assert np.array_equal(lab,full20_labels(d2,best['h']));assert int(src.pixels[lab!=src.states].sum())==best['pixels'];tissue(lab,'W',None,q,h=best['h'],h_hex=float(best['h']).hex(),complete_platform=True)
        for typ in ['PCP','PCC','PPP']:
            oid='G_TRI_'+typ+'_OPEN'
            if candidates[typ]:
                pair=min(candidates[typ],key=lambda p:hash_order('V1.21','edge',oid,patient,src.record.wsi_id,*p));mid=relation(pair);edge_queries.append(dict(slot=3+['PCP','PCC','PPP'].index(typ),background=typ,state_id=mid,pair=list(pair),status='available',exposure=dict(exposure[pair])))
            else:edge_queries.append(dict(slot=3+['PCP','PCC','PPP'].index(typ),background=typ,state_id=None,status='original_background_absent'))
        first=[next(a for a in aliases if a['method']=='M19' and a['seed']==SEEDS[0] and a['q']==q) for q in [.005,.025]]
        definitions['M-ID']=[dict(a,slot=i+1) for i,a in enumerate(first)]+edge_queries
        definitions['W']=[dict(a,slot=i+1) for i,a in enumerate(a for a in aliases if a['method']=='W')]
        pool,scale=edge_covariates(g);names=scale['covariates'];sd=np.asarray(scale['sd']);bypair={(r['a'],r['b']):r for r in pool};byid={r['edge_id']:r for r in pool};matches=[]
        for seed in RSEEDS:
            random=sorted(pool,key=lambda r:(hash_order('V1.23','R-edge',seed,patient,r['edge_id']),r['edge_id']));rr=[dict(a,slot=i+1) for i,a in enumerate(first)];ll=[dict(a,slot=i+1) for i,a in enumerate(first)];used=set()
            for j in range(3):
                rr.append(dict(slot=j+3,state_id=relation((random[j]['a'],random[j]['b'])),edge_id=random[j]['edge_id'],status='available') if j<len(random) else dict(slot=j+3,state_id=None,status='random_pool_exhausted'))
                mq=edge_queries[j]
                if not mq.get('state_id'):ll.append(dict(slot=j+3,state_id=None,status='shared_original_M_empty_slot'));continue
                target=bypair[tuple(mq['pair'])];tv=np.array([target[c] for c in names],float);options=[]
                if np.isfinite(tv[:9]).all():
                    for row in pool:
                        if row['edge_id']==target['edge_id'] or row['edge_id'] in used:continue
                        rv=np.array([row[c] for c in names],float)
                        if not np.array_equal(np.isnan(tv),np.isnan(rv)):continue
                        finite=np.isfinite(tv)&np.isfinite(rv);zero=(sd==0)&finite
                        if np.any(tv[zero]!=rv[zero]):continue
                        delta=np.zeros(len(sd));nz=(sd>0)&finite;delta[nz]=(rv[nz]-tv[nz])/sd[nz]
                        if np.any(abs(delta[:9])>1):continue
                        distance=float(np.mean(delta[:9]**2)+np.mean(delta[9:]**2));options.append((distance,row['edge_id']))
                options.sort();top=options[:10]
                if top:
                    distance,eid=min(top,key=lambda z:(hash_order('V1.23','L-edge',seed,patient,j+3,z[1]),z[1]));used.add(eid);row=byid[eid];ll.append(dict(slot=j+3,state_id=relation((row['a'],row['b'])),edge_id=eid,target_edge_id=target['edge_id'],distance=distance,status='available'))
                else:ll.append(dict(slot=j+3,state_id=None,target_edge_id=target['edge_id'],status='mandatory_original_metadata_missing' if not np.isfinite(tv[:9]).all() else 'no_caliper_matched_alternative'))
                matches.append(dict(seed=seed,caliper_candidates=len(options),top_k=len(top),**ll[-1]))
            definitions['R-edge/'+str(seed)]=rr;definitions['L-edge/'+str(seed)]=ll
        pd.DataFrame(pool).to_parquet(RUN/'cache'/patient/'edge_covariates.parquet',index=False);pd.DataFrame(matches).to_csv(RUN/'cache'/patient/'match_availability.tsv',sep='\t',index=False)
    # Four states include every original PCC holder, independently of A/B applicability.
    four=None
    if loci['PCC']:
        preferred=next((q.get('pair') for q in edge_queries if q.get('background')=='PCC' and q.get('pair')),None);options=[]
        for lid,r in loci['PCC']:
            ns=list(r[:3]);c=next(p for p in ns if g.states[p]==19);ab=sorted((p for p in ns if g.states[p]==2),key=lambda p:g.parent_identity[p]);a,b=ab
            if preferred is not None and sorted([a,b])!=sorted(preferred):continue
            w=min(r[6],key=lambda w:hash_order('OPT_witness',patient,src.record.wsi_id,str((g.windows[w]['i'],g.windows[w]['j']))));identity='|'.join(g.parent_identity[p] for p in [a,b,c])+'|'+str(tuple(r[6]));key=hash_order('OPT4_PCC',patient,src.record.wsi_id,identity);options.append((key,a,b,c,w,lid,identity))
        _,a,b,c,w,lid,identity=min(options);x=make_ops(g,(a,b),2,0);z=make_ops(g,(b,c),1,2);xid=relation((a,b));states={'00':'original','10':xid}
        for tag,ops in [('01',z),('11',x+z)]:
            mid=patient+'_R_'+hash_order('EXT3_PHYSICAL_RELATION',patient,repr(ops))[:20];masks.setdefault(mid,dict(mask_id=mid,kind='relation',operations=ops,changed_pixels=0,actual_fraction_S02=None));states[tag]=mid
        four=dict(nodes=[a,b,c],witness_window=w,original_locus_id=lid,support_identity=identity,states=states,operations_X=x,operations_Z=z,shares_A_X=eligible and any(q.get('state_id')==xid for q in edge_queries))
    # C02/C03 definitions are input count replacements, distinct from geometric edits.
    n02=int(g.base_features['AP_counts'][1]);n03=int(g.base_features['AP_counts'][2]);common=min(n02,n03);pair=dict(applicable=common>0,budget=common,k=common-int(np.floor(.5*common)),N_C02=n02,N_C03=n03)
    record=dict(at=now(),patient_id=patient,wsi_id=src.record.wsi_id,AB_applicable=eligible,S02_pixels=total,PCP_role_parents=len(members),PCP_role_unique_patches=len(set().union(*members.values())) if members else 0,raw_motif_counts={k:len(v) for k,v in loci.items()},parent_orders=parentorders,tissue_aliases=aliases,edge_queries=edge_queries,identification_queries=definitions,masks=list(masks.values()),four_state=four,C02_C03_pair=pair,C02_graph='pending_original_target_and_matching_extraction',baseline_factors=factor_record(g),original_input_hash=g.input_hash,original_graph_hash=g.graph_hash,original_manifest_sha256=sha(RUN/'datasets/inputs'/patient/'explicit_manifest.json'),query_selection_read_new_responses=False,scientific_nonzero_states_before_lock=0)
    record['geometry_path']=str(src.cache/'patch_primitives.pkl.gz');record['geometry_sha256']=sha(src.cache/'patch_primitives.pkl.gz');record['encoding_receipt_sha256']=sha(RUN/'datasets/inputs'/patient/'ENCODING_COMPLETE.json')
    pd.DataFrame(role_rows).to_parquet(RUN/'cache'/patient/'PCP_ROLE_FOOTPRINTS.parquet',index=False);js(output,record);say('EXTERNAL_ORIGINAL_QUERY_PLAN',patient=patient,AB_applicable=eligible,unique_nonzero_masks=len(masks),four_state=bool(four),C02_C03_common=common)
    return record

if __name__=='__main__':plan(sys.argv[1])
