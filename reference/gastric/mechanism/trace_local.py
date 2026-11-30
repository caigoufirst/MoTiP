"""Reconstruct raw local-bin precursors from saved loci only; no graph edits/forwards."""
from common import *
STATES=['00','10','01','11']
def rooted(loci,states,fam,roots):
    ns=loci[['a','b','c']].to_numpy(int);ss=np.where(ns>=0,states[np.maximum(ns,0)],20);code=loci.relation_code.to_numpy(int)
    es=np.array([code%3,(code//3)%3,(code//9)%3]).T;nedges=(es>0).sum(1);dy=ns[:,2]<0
    block=loci.view.to_numpy(int)*3+np.where(dy,0,np.where(nedges==3,2,1))
    degree=np.c_[(es[:,0]>0).astype(int)+(es[:,1]>0),(es[:,0]>0).astype(int)+(es[:,2]>0),(es[:,1]>0).astype(int)+(es[:,2]>0)]
    lut={}
    for r in fam.itertuples():
        other=sorted(json.loads(r.other_S_json));other=other+[20] if len(other)==1 else other
        lut[((r.block*20+r.root_S)*21+other[0])*21+other[1]]=r.feature_index
    keys=np.array(sorted(lut));ids=np.array([lut[k] for k in keys]);rm=np.zeros((9,20),int)
    for j,(v,s,r) in enumerate(roots):rm[['contact_only','proximity_only','typed_union'].index(v)*3+['dyad','open_path','triangle'].index(s),int(r)]=j
    li=[];fi=[];gg=[]
    for i in range(3):
        take=(ns[:,i]>=0)&(dy|(nedges==3)|(degree[:,i]==2));idx=np.flatnonzero(take);others=np.sort(ss[:,[j for j in range(3) if j!=i]],axis=1)
        code=((block[idx]*20+ss[idx,i])*21+others[idx,0])*21+others[idx,1];loc=np.searchsorted(keys,code);safe=np.minimum(loc,len(keys)-1);known=keys[safe]==code;family=np.where(known,ids[safe],-1)
        li.extend(idx);fi.extend(family);gg.extend(rm[block[idx],ss[idx,i]])
    return np.array(li),np.array(fi),np.array(gg)
def one(rec):
    pid=rec['patient_id'];root=Path(rec['saved_state_root']);dest=RUN/'datasets/M1'/pid;fam=frame(RUN/'protocol/FAMILY_DICTIONARY.tsv');roots=read(RUN/'protocol/ROOT_GROUPS.json');cg=fam.root_group_index.to_numpy(int);nf=len(fam);ng=len(roots)
    par=frame(root/'00/parents.parquet').sort_values('parent_id');states=par.state.to_numpy(int);root_tables=[];family_tables=[];audits=[]
    for state in STATES:
        loci=frame(root/state/'loci.parquet');features=load(root/state/'features.pkl.gz');li,fi,gg=rooted(loci,states,fam,roots);known=fi>=0
        ar=loci.area_px.to_numpy()*.25;xy=loci[['x_moment2','y_moment2']].to_numpy()/(4*loci.area_px.to_numpy()[:,None]);local=[]
        for origin in [0,500]:
            bxy=np.floor((xy-origin)/1000).astype(int)
            rr=pd.DataFrame(dict(bx=bxy[li,0],by=bxy[li,1],root_index=gg,area=ar[li],count=1)).groupby(['bx','by','root_index'],as_index=False)[['area','count']].sum()
            ff=pd.DataFrame(dict(bx=bxy[li[known],0],by=bxy[li[known],1],family_index=fi[known],area=ar[li[known]],count=1)).groupby(['bx','by','family_index'],as_index=False)[['area','count']].sum();ff['root_index']=cg[ff.family_index]
            root_tables.append(rr.assign(patient_id=pid,state=state,origin=origin));family_tables.append(ff.assign(patient_id=pid,state=state,origin=origin))
            rv=rr[rr['count']>=5];vd=np.bincount(rv.root_index,weights=rv.area,minlength=ng);den=np.bincount(rr.root_index,weights=rr.area,minlength=ng);rc=np.bincount(rr.root_index,weights=rr['count'],minlength=ng)
            mf=ff.merge(rv[['bx','by','root_index','area']],on=['bx','by','root_index'],suffixes=('_family','_root'));ix=mf.family_index.to_numpy(int)
            cov=np.bincount(ix,weights=mf.area_root,minlength=nf);mass=np.bincount(ix,weights=mf.area_family,minlength=nf);second=np.bincount(ix,weights=mf.area_family**2/mf.area_root,minlength=nf)
            local.append([div(cov,vd[cg]),div(second,mass),div(vd,den),(rc==0).astype(float)])
        for j,k in enumerate(['coverage','concentration','valid','empty']):
            calc=(local[0][j]+local[1][j])/2;err=float(abs(calc-features[k]).max(initial=0));assert np.allclose(calc,features[k],atol=1e-10,rtol=1e-12),(pid,state,k,err);audits.append(dict(patient_id=pid,state=state,measurement=k,max_error=err,complete_raw_bins=True))
        calc_ar=np.bincount(fi[known],weights=ar[li[known]],minlength=nf);calc_den=np.bincount(gg,weights=ar[li],minlength=ng);assert np.array_equal(calc_ar,features['area']) and np.array_equal(calc_den,features['den'])
    rr=pd.concat(root_tables,ignore_index=True);ff=pd.concat(family_tables,ignore_index=True);save(dest/'RAW_ROOT_BINS.parquet',rr);save(dest/'RAW_FAMILY_BINS.parquet',ff);save(dest/'LOCAL_PRECURSOR_VALIDATION.tsv',audits)
    maxima={}
    for kind,d,idcol in [('root',rr,'root_index'),('family',ff,'family_index')]:
        d=d.copy();d['sign']=d.state.map({'00':1,'10':-1,'01':-1,'11':1});d['q_area']=d.area*d.sign;d['q_count']=d['count']*d.sign
        qq=d.groupby(['origin','bx','by',idcol],as_index=False)[['q_area','q_count']].sum();save(dest/('Q_RAW_'+kind.upper()+'_BINS.parquet'),qq)
        qq['max_Q']=qq[['q_area','q_count']].abs().max(axis=1);maxima[kind]=qq.groupby(idcol).max_Q.max().to_dict()
    c=frame(dest/'COORDINATE_LEDGER.parquet');lineage=frame(dest/'FEATURE_LINEAGE.parquet');idx=lineage.set_index(['model_identity','coordinate']);fc=frame(dest/'FAMILY_COUNT_PRECURSORS.parquet').set_index('family_index').Q_count.to_dict()
    for i,row in c[c.block.eq('coarse_local_and_flags')].iterrows():
        lin=idx.loc[(row.model_identity,row.coordinate)];fid=int(lin.family_index);rid=int(lin.root_index);mq=max(maxima['root'].get(rid,0),maxima['family'].get(fid,0) if fid>=0 else 0);c.loc[i,'predecessor_Q_max']=mq
        cq=fc.get(fid,0) if fid>=0 else 0
        c.loc[i,'mechanism']='d_mixed_structure_local_measurement' if abs(cq)>0 and mq>1e-10 else 'b_support_denominator_local_nonadditive' if mq>1e-10 else 'c_transform_induced' if abs(row.Q_x)>1e-12 else 'additive_or_numerical_zero'
    lineage.loc[lineage.local_raw_gap,'precursors']=lineage.loc[lineage.local_raw_gap,'precursors']+'; RAW_ROOT_BINS and RAW_FAMILY_BINS: both origins, every bin root count/area and family count/area; saved loci provide exact support area and centroid'
    lineage['local_raw_gap']=False;save(dest/'FEATURE_LINEAGE.parquet',lineage);save(dest/'COORDINATE_LEDGER.parquet',c)
    save(dest/'MECHANISM_LEDGER.tsv',c.groupby(['patient_id','model_identity','block','mechanism'],as_index=False).agg(I_component=('I_component','sum'),absolute_activity=('I_component',lambda x:abs(x).sum()),coordinates=('coordinate','size')))
    say('LOCAL_TRACE_COMPLETE',patient=pid,raw_bin_rows=len(rr)+len(ff),max_error=max(x['max_error'] for x in audits));return audits
def main():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2) as pool:results=list(pool.map(one,frame(RUN/'protocol/PATIENTS_OPT4.tsv').to_dict('records')))
    save('M1_LOCAL_TRACE_VALIDATION.tsv',[x for a in results for x in a]);js(OUT/'SM1_COMPLETE.json',dict(status='completed',patients=20,models=2,new_forwards=0,new_states=0,local_precursors='all raw root/family bins independently reconstructed from saved loci; no new graph query',local_gap=None))
if __name__=='__main__':main()
