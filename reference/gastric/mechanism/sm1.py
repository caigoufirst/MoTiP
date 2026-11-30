"""Read-only four-state structure, transformations and exact linear accounting."""
from common import *
from original_numeric import canonical_lookup,decode_type
STATES=['00','10','01','11'];SIGNS=np.array([1.,-1.,-1.,1.])
BLOCKS=['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags']
def numeric(key):
    ss,ee=key.split('|');s=[int(x[1:]) for x in ss.split('.')];e=['0CP'.index(x) for x in ee]
    return 2300000+int(canonical_lookup()[s[0]*400+s[1]*20+s[2],e[0]+3*e[1]+9*e[2]])
def q(v):return np.tensordot(SIGNS,np.asarray(v),axes=1)
def effective_parts(path,mult=1.):
    b=load(path);f=b['features'];out=[]
    if 'generators' in f:
        g=load(Path(b['context'])/'generators'/(f['generators'][0]+'.pkl'))
        return effective_parts(g['full_model_path'],mult*float(b['model'].coef_[0]/g['scale']))
    pos=0
    for bank,keep in zip(f['banks'],f['keeps']):
        st=load(Path(b['context'])/'transforms'/(bank+'.pkl'));L=np.zeros((len(st['positions']),len(st['factor_groups'])));start=0
        for bb in st['blocks']:
            k=bb['loadings'].shape[1];L[np.ix_(bb['positions'],np.arange(start,start+k))]=bb['loadings'];start+=k
        L=L[:,keep];beta=b['model'].coef_[pos:pos+L.shape[1]];pos+=L.shape[1]
        out.append((bank,st,L@beta,mult,str(Path(b['context'])/'transforms'/(bank+'.pkl'))))
    return out
def family_counts(loci,states,fam,roots):
    lut={(r.block,r.root_S,*sorted(json.loads(r.other_S_json))):r.feature_index for r in fam.itertuples()}
    rootmap={(v*3+s,int(t)):i for i,(vv,ss,t) in enumerate(roots) for v in [['contact_only','proximity_only','typed_union'].index(vv)] for s in [['dyad','open_path','triangle'].index(ss)]}
    counts=np.zeros(len(fam),int);rootcounts=np.zeros(len(roots),int)
    for r in loci.itertuples():
        ns=[r.a,r.b]+([r.c] if r.c>=0 else []);e=[r.relation_code%3,(r.relation_code//3)%3,(r.relation_code//9)%3]
        if len(ns)==2:block=r.view*3;use=[0,1]
        else:
            ne=sum(x>0 for x in e);block=r.view*3+(2 if ne==3 else 1);deg=[int(e[0]>0)+int(e[1]>0),int(e[0]>0)+int(e[2]>0),int(e[1]>0)+int(e[2]>0)];use=list(range(3)) if ne==3 else [i for i,d in enumerate(deg) if d==2]
        for j in use:
            s=int(states[ns[j]]);g=rootmap[(block,s)];rootcounts[g]+=1
            idx=lut.get((block,s,*sorted(int(states[n]) for k,n in enumerate(ns) if j!=k)))
            if idx is not None:counts[idx]+=1
    return counts,rootcounts
def one(r):
    patient=r['patient_id'];root=Path(r['saved_state_root']);folder=RUN/'datasets/M1'/patient;folder.mkdir(parents=True,exist_ok=True)
    fam=frame(RUN/'protocol/FAMILY_DICTIONARY.tsv');roots=read(RUN/'protocol/ROOT_GROUPS.json');cg=fam.root_group_index.to_numpy(int)
    target=read(r['original_lock'])['target'];assert target['support_identity']==r['original_support_identity']
    witness=frame(root/'WITNESS_STATES.tsv',dtype={'state':str});assert dict(zip(witness.state,witness.motif))==dict(zip(STATES,['PCC','0CC','PCP','0CP']))
    feats=[];struct=[];raw=[];ident=[];counts=[];rootcts=[]
    baseline=frame(root/'00/all_pair_decisions.parquet').sort_values(['window_ordinal','a','b']).reset_index(drop=True)
    baseparent=frame(root/'00/parents.parquet');statearr=baseparent.sort_values('parent_id').state.to_numpy(int)
    area_mm2=float(baseparent.support_pixels.sum()*.25/1e6)
    for state in STATES:
        p=root/state;f=load(p/'features.pkl.gz');feats.append(f)
        pair=frame(p/'all_pair_decisions.parquet').sort_values(['window_ordinal','a','b']).reset_index(drop=True)
        expected=baseline.relation_code.to_numpy().copy();index={(int(z.window_ordinal),int(z.a),int(z.b)):i for i,z in enumerate(baseline.itertuples())}
        for edit in (target['operations']['X'] if state[0]=='1' else [])+(target['operations']['Z'] if state[1]=='1' else []):
            i=index[(edit['window_ordinal'],edit['a'],edit['b'])];assert expected[i]==edit['before'];expected[i]=edit['after']
        assert np.array_equal(expected,pair.relation_code)
        assert baseline.drop(columns='relation_code').equals(pair.drop(columns='relation_code'))
        for name in ['parents.parquet','windows.parquet','window_nodes.parquet']:assert sha(root/'00'/name)==sha(p/name)
        with np.load(track(p/'full_inputs.npz')) as z:
            for k in ['patch_labels','patch_parent','parent_states']:
                with np.load(track(root/'00/full_inputs.npz')) as zb:assert np.array_equal(z[k],zb[k])
            for k,v in f.items():
                if isinstance(v,np.ndarray):assert np.array_equal(z[k],v)
        loci=frame(p/'loci.parquet');aps=frame(p/'ap_instances.parquet')
        assert Counter(map(int,loci.type_numeric))==f['type_counts'];assert Counter(map(int,aps.canonical_key))==f['AP_all_counts']
        orders=(aps.canonical_key.to_numpy(np.uint64)>>np.uint64(60)).astype(int)
        assert np.array_equal([(orders==k).sum() for k in [4,5,6]],f['opportunities'])
        fc,rc=family_counts(loci,statearr,fam,roots);counts.append(fc);rootcts.append(rc)
        w=target['witness_window'];a,b,c=target['nodes'];pdct={(int(x.a),int(x.b)):int(x.relation_code) for x in pair[pair.window_ordinal.eq(w)].itertuples()}
        motif=''.join('0CP'[pdct[tuple(sorted(e))]] for e in [(a,b),(a,c),(b,c)]);assert motif==dict(zip(STATES,['PCC','0CC','PCP','0CP']))[state]
        ident.append(dict(patient_id=patient,state=state,motif=motif,graph_hash=read(p/'identity.json')['graph_hash'],full_pair_manifest_exact=True,labels_partition_geometry_equal=True,locus_counts_saved_equal=True,AP_counts_saved_equal=True,n_loci=len(loci),n_AP_instances=len(aps)))
        # Keep physical node-support / window lineage, without forced matching.
        supp=dict(zip(baseparent.parent_id,baseparent.support_identity))
        six={numeric('S02.S02.S19|'+s):s for s in ['PCC','PCP','PPP','0CC','0CP','0PP']}
        for z in loci[loci.type_numeric.isin(six)].itertuples():struct.append(dict(patient_id=patient,state=state,nodes=json.dumps([supp[int(x)] for x in [z.a,z.b,z.c]]),parent_ids=json.dumps([z.a,z.b,z.c]),type=six[z.type_numeric],windows=json.dumps(list(map(int,z.windows))),area_px=z.area_px,x_moment2=z.x_moment2,y_moment2=z.y_moment2,locus_id=z.locus_id))
    # Exhaustive stored enumeration supports zero fill only for absent count keys.
    for kind in ['area','den','coverage','concentration','valid','empty','AP_counts','opportunities','type_counts','AP_all_counts']:
        vals=[f[kind] for f in feats]
        keys=sorted(set().union(*[set(v) for v in vals])) if isinstance(vals[0],dict) else range(len(vals[0]))
        for k in keys:
            vv=[v.get(k,0) if isinstance(v,dict) else v[k] for v in vals]
            raw.append(dict(patient_id=patient,measurement=kind,coordinate=str(k),**dict(zip(['r'+s for s in STATES],vv)),Q_r=float(q(vv)),complete_count_enumeration=kind in ['type_counts','AP_all_counts','AP_counts','opportunities']))
    raw.append(dict(patient_id=patient,measurement='tissue_area_mm2',coordinate='scalar',**{'r'+s:area_mm2 for s in STATES},Q_r=0.,complete_count_enumeration=False))
    save(folder/'RAW_MEASUREMENTS.parquet',raw);save(folder/'TARGET_INSTANCES.parquet',struct);save(folder/'STATE_IDENTITY.tsv',ident)
    save(folder/'FAMILY_COUNT_PRECURSORS.parquet',[dict(patient_id=patient,family_index=j,**dict(zip(['n'+s for s in STATES],v)),Q_count=int(q(v))) for j,v in enumerate(np.array(counts).T)])
    models=frame(RUN/'protocol/MODEL_REFERENCES.tsv').head(2);coord=[];lineage=[];responses=[];rangerecs=[]
    rng=frame(OPT/'results/frozen_training_input_ranges.parquet')
    origm=load(read(RUN/'protocol/UPSTREAM_GRAPH_CONFIG.json')['sources']['original_measurements']);keys9=origm['fixed_keys'][:9]
    for mr in models.itertuples():
        b=load(mr.path);st=b['state'];pred=[load(root/s/('prediction_'+mr.model_identity.replace('/','_')+'.pkl')) for s in STATES]
        eta=np.array([p['eta'] for p in pred]);risk=np.array([p['risk730'] for p in pred]);targetcols=set()
        for g in st['groups']:
            if g['composition']=='S02_S02_S19':targetcols.update([int(g['a_col']),*map(int,g['x_cols'])])
        coef=np.zeros(len(pred[0]['raw']));coef[st['keep']]=b['beta']/st['scale']
        for z in st.get('zero_design_positions',[]):coef[st['keep'][z]]=0
        raw_rebuilt=[]
        for f in feats:
            n=f['AP_counts'][:9];orders=(keys9>>np.uint64(60)).astype(int)-4
            ar=list(np.r_[np.log1p(n/area_mm2),np.sqrt(div(n,f['opportunities'][orders]))]);amount=[];alloc=[]
            for g in st['groups']:
                ns=np.array([f['type_counts'].get(numeric(k),0) for k in g['keys']]);total=ns.sum();a=np.log1p(total/area_mm2);prop=ns/total if total else g['pi'];amount.append(a);alloc.extend(a*((prop-g['pi'])@g['H']))
            raw_rebuilt.append(np.r_[ar,amount,alloc])
        assert np.allclose(raw_rebuilt,[p['raw'] for p in pred],rtol=1e-12,atol=1e-10)
        for j,name in enumerate(st['raw_columns']):
            v=np.array([p['raw'][j] for p in pred]);dep=[];countq=[];otherq=[]
            if j<18:
                k=j%9;order=int(keys9[k]>>np.uint64(60))-4;countq=[q([f['AP_counts'][k] for f in feats])];otherq=[0 if j<9 else q([f['opportunities'][order] for f in feats])];dep=['AP_counts:'+str(k),'tissue_area_mm2' if j<9 else 'opportunities:'+str(order)];transform='log1p(count/tissue_area_mm2)' if j<9 else 'sqrt(count/opportunity)'
            else:
                g=next(g for g in st['groups'] if j==g['a_col'] or j in g['x_cols']);nums=[numeric(k) for k in g['keys']];countq=[q([f['type_counts'].get(k,0) for f in feats]) for k in nums];dep=['type_counts:'+str(k) for k in nums]+['tissue_area_mm2'];otherq=[0];transform='A=log1p(sum(counts)/area); allocation=A*((counts/sum-pi)@H), frozen pi/H'
            qr=float(q(v));cl='a_raw_structure_nonadditive' if any(abs(x)>1e-10 for x in countq) else 'b_support_denominator_nonadditive' if any(abs(x)>1e-10 for x in otherq) else 'c_transform_induced' if abs(qr)>1e-12 else 'additive_or_numerical_zero'
            block=BLOCKS[0] if j in targetcols else BLOCKS[1]
            coord.append(dict(patient_id=patient,model_identity=mr.model_identity,block=block,coordinate=name,raw_index=j,**dict(zip(['x'+s for s in STATES],v)),Q_x=qr,coefficient=coef[j],I_component=coef[j]*qr,mechanism=cl,predecessor_Q_max=max(abs(x) for x in countq+otherq)))
            lineage.append(dict(model_identity=mr.model_identity,coordinate=name,block=block,family_index=-1,root_index=-1,order='AP4to6' if j<18 else 'triangle',precursors=json.dumps(dep),transform=transform+' -> frozen standardization -> beta',coefficient=coef[j],mapping_complete=True,local_raw_gap=False))
        parts=effective_parts(b['bone_path'])
        for partidx,(bank,trans,weight,mult,path) in enumerate(parts):
            p0=pred[0]['bone']['parts'][partidx];assert bank==p0['bank'];assert np.allclose(weight,p0['standardized_coefficients'],atol=1e-12,rtol=1e-12);assert mult==p0['delta_multiplier']
            ids=np.asarray(trans['ids']);pos=np.asarray(trans['positions']);nf=len(ids)
            raws=[]
            for f in feats:
                if bank=='area':
                    rr=np.array(trans['prior']).copy();np.divide(f['area'][ids],f['den'][cg[ids]],out=rr,where=f['den'][cg[ids]]>0);rr=np.sqrt(rr)
                else:rr=np.r_[f['coverage'][ids],f['concentration'][ids],f['valid'],f['empty']]
                raws.append(rr)
            assert np.allclose(raws,[p['bone']['parts'][partidx]['raw'] for p in pred],atol=1e-10,rtol=1e-12)
            z=np.array([p['bone']['parts'][partidx]['standardized'] for p in pred]);assert np.allclose((np.array(raws)[:,pos]-trans['mean'])/trans['scale'],z,atol=1e-10,rtol=1e-12)
            for j,k in enumerate(pos):
                if bank=='area':fid=int(ids[k]);rid=int(cg[fid]);kind='area';name='family_'+str(fid)
                elif k<2*nf:fid=int(ids[k%nf]);rid=int(cg[fid]);kind='coverage' if k<nf else 'concentration';name=kind+'_family_'+str(fid)
                else:fid=-1;rid=int((k-2*nf)%len(roots));kind='valid' if k<2*nf+len(roots) else 'empty';name=kind+'_root_'+str(rid)
                rawv=np.array(raws)[:,k];qq=float(q(rawv));co=float(weight[j]*mult/trans['scale'][j]);islocal=bank!='area'
                if not islocal:
                    cqq=float(q(np.array(counts)[:,fid]));aq=float(q([f['area'][fid] for f in feats]));dq=float(q([f['den'][rid] for f in feats]));premax=max(abs(cqq),abs(aq),abs(dq))
                    cl='a_raw_structure_nonadditive' if abs(cqq)>1e-10 else 'b_support_denominator_nonadditive' if max(abs(aq),abs(dq))>1e-10 else 'c_transform_induced' if abs(qq)>1e-12 else 'additive_or_numerical_zero'
                    deps=['family_locus_count:'+str(fid),'area:'+str(fid),'den:'+str(rid)]
                else:
                    premax=np.nan;cl='mixed_unresolved_local_precursors' if abs(qq)>1e-12 else 'additive_or_numerical_zero';deps=[kind+':'+str(fid if fid>=0 else rid),'loci area/centroid -> two 1000um grids origins 0/500; root count >=5; root/family bin sums']
                coord.append(dict(patient_id=patient,model_identity=mr.model_identity,block=BLOCKS[2] if not islocal else BLOCKS[3],coordinate=bank+':'+name,raw_index=int(k),**dict(zip(['x'+s for s in STATES],rawv)),Q_x=qq,coefficient=co,I_component=float(q(z[:,j])*weight[j]*mult),mechanism=cl,predecessor_Q_max=premax))
                order='dyad' if (int(fam.iloc[fid].block)%3==0 if fid>=0 else roots[rid][1]=='dyad') else 'higher'
                lineage.append(dict(model_identity=mr.model_identity,coordinate=bank+':'+name,block=BLOCKS[2] if not islocal else BLOCKS[3],family_index=fid,root_index=rid,order=order,precursors=json.dumps(deps),transform=('sqrt(area/den; frozen prior when den=0)' if not islocal else kind+' from two local grids')+' -> standardize -> block PCA -> frozen beta -> generator multiplier',transform_path=path,coefficient=co,mapping_complete=True,local_raw_gap=islocal))
        ecc=eta[1]-eta[0];ecp=eta[3]-eta[2];inter=q(eta);cc=[x for x in coord if x['model_identity']==mr.model_identity];err=abs(sum(x['I_component'] for x in cc)-inter);assert err<=1e-10,(patient,err)
        saved=frame(root/'RESPONSES.tsv');sr=saved[saved.model_identity.eq(mr.model_identity)].iloc[0]
        assert max(abs(ecc-sr.E_CC),abs(ecp-sr.E_CP),abs(inter-sr.I_eta))<=1e-10
        responses.append(dict(patient_id=patient,source_id=r['source_id'],model_identity=mr.model_identity,E_CC=ecc,E_CP=ecp,I_eta=inter,I_risk_pp=100*q(risk),raw_sign_reversal=ecc*ecp<0,reversal_outside_near_zero=ecc*ecp<0 and min(abs(ecc),abs(ecp))>.001,ledger_error=err,raw_transform_replay=True,**{'eta_'+s:eta[i] for i,s in enumerate(STATES)},**{'risk730_'+s:risk[i] for i,s in enumerate(STATES)}))
        for component,rg in rng[rng.model_identity.eq(mr.model_identity)].groupby('component'):
            rg=rg.sort_values('coordinate_index');lo=rg.training_min.to_numpy();hi=rg.training_max.to_numpy();consume=rg.retained_model_coordinate.to_numpy(bool)
            vals=np.array([p['raw'] if component=='AP_registered_raw' else next(pp['standardized'] for pp in p['bone']['parts'] if component==pp['bank']+'_standardized') for p in pred]);outside=((vals<lo-1e-12)|(vals>hi+1e-12))&consume
            for si,s in enumerate(STATES):rangerecs.append(dict(task='M1',patient_id=patient,model_identity=mr.model_identity,state=s,component=component,dimensions=int(consume.sum()),baseline_outside=int(outside[0].sum()),state_outside=int(outside[si].sum()),newly_outside=int((outside[si]&~outside[0]).sum()),both_within=not outside[0].any() and not outside[si].any()))
    save(folder/'COORDINATE_LEDGER.parquet',coord);save(folder/'FEATURE_LINEAGE.parquet',lineage);save(folder/'RESPONSES.tsv',responses);save(folder/'RANGE.tsv',rangerecs)
    c=pd.DataFrame(coord);save(folder/'BLOCK_LEDGER.tsv',c.groupby(['patient_id','model_identity','block'],as_index=False).I_component.sum())
    save(folder/'MECHANISM_LEDGER.tsv',c.groupby(['patient_id','model_identity','block','mechanism'],as_index=False).agg(I_component=('I_component','sum'),absolute_activity=('I_component',lambda x:abs(x).sum()),coordinates=('coordinate','size')))
    # Reuse complete, saved instance correspondence, including ambiguous mappings.
    for s in STATES[1:]:
        src=root/s/'MOTIF_TRANSITIONS.parquet';dest=folder/('INSTANCE_TRANSITIONS_'+s+'.parquet')
        import shutil;shutil.copyfile(track(src),dest)
    say('M1_PATIENT_COMPLETE',patient=patient,coordinates=len(coord),max_error=max(x['ledger_error'] for x in responses))
    return responses
def main():
    assert (OUT/'SM0_COMPLETE.json').exists()
    from concurrent.futures import ProcessPoolExecutor
    rows=frame(RUN/'protocol/PATIENTS_OPT4.tsv').to_dict('records')
    with ProcessPoolExecutor(max_workers=2) as pool:results=list(pool.map(one,rows))
    save(RUN/'tables/T2_FOUR_STATE_MECHANISM.tsv',[r for rr in results for r in rr]);js(OUT/'SM1_COMPLETE.json',dict(status='completed_with_explicit_local_lineage_gaps',patients=20,models=2,new_forwards=0,new_states=0,local_gap='Raw bin-level root/family statistics are not separately saved in original features; actual local outputs and source-locus formulas traced, classified mixed/unresolved, no pure transform attribution.'))
if __name__=='__main__':main()
