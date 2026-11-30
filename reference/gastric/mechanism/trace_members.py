"""Conservative lineage audit: do not hide member-type Q through family/root aggregation."""
from common import *
from original_numeric import decode_type
def main():
    fam=frame(RUN/'protocol/FAMILY_DICTIONARY.tsv');roots=read(RUN/'protocol/ROOT_GROUPS.json');lookup={(r.block,r.root_S,*sorted(json.loads(r.other_S_json))):r.feature_index for r in fam.itertuples()};rootmap={(['contact_only','proximity_only','typed_union'].index(v)*3+['dyad','open_path','triangle'].index(s),int(t)):i for i,(v,s,t) in enumerate(roots)};summary=[]
    for pid in frame(RUN/'protocol/PATIENTS_OPT4.tsv').patient_id:
        dest=RUN/'datasets/M1'/pid;raw=frame(dest/'RAW_MEASUREMENTS.parquet');raw=raw[raw.measurement.eq('type_counts')];records=[]
        for r in raw.itertuples():
            view,states,e=decode_type(int(r.coordinate));v=['C','P','U'].index(view);n=len(states)
            if n==2:block=v*3;use=[0,1]
            else:
                count=sum(x>0 for x in e);block=v*3+(2 if count==3 else 1);deg=[int(e[0]>0)+int(e[1]>0),int(e[0]>0)+int(e[2]>0),int(e[1]>0)+int(e[2]>0)];use=list(range(3)) if count==3 else [i for i,d in enumerate(deg) if d==2]
            for i in use:
                key=(block,states[i],*sorted(s for j,s in enumerate(states) if j!=i));rid=rootmap[(block,states[i])];records.append(dict(type_numeric=int(r.coordinate),family_index=lookup.get(key,-1),root_index=rid,Q_type_count=r.Q_r))
        d=pd.DataFrame(records);save(dest/'TYPE_FAMILY_ROOT_PRECURSORS.parquet',d);d['abs_Q']=abs(d.Q_type_count);fm=d.groupby('family_index').abs_Q.max();rm=d.groupby('root_index').abs_Q.max();lin=frame(dest/'FEATURE_LINEAGE.parquet');co=frame(dest/'COORDINATE_LEDGER.parquet');z=co.merge(lin[['model_identity','coordinate','family_index','root_index']],on=['model_identity','coordinate'],validate='one_to_one');mq=np.maximum(z.family_index.map(fm).fillna(0),z.root_index.map(rm).fillna(0));mask=z.block.isin(['coarse_global','coarse_local_and_flags']);mq=np.where(mask,mq,0)
        co['raw_member_count_Q_max']=mq;co['mechanism_at_aggregated_inputs']=co.mechanism
        change=mask & (mq>1e-10) & co.mechanism.str.startswith(('b_','c_')) & (abs(co.Q_x)>1e-12);co.loc[change,'mechanism']='d_mixed_member_counts_and_measurement';co['predecessor_Q_max']=np.maximum(co.predecessor_Q_max.fillna(0),mq)
        lin.loc[lin.block.isin(['coarse_global','coarse_local_and_flags']),'precursors']=lin.loc[lin.block.isin(['coarse_global','coarse_local_and_flags']),'precursors']+'; complete member-type counts for family and root: TYPE_FAMILY_ROOT_PRECURSORS.parquet'
        save(dest/'FEATURE_LINEAGE.parquet',lin);save(dest/'COORDINATE_LEDGER.parquet',co);save(dest/'MECHANISM_LEDGER.tsv',co.groupby(['patient_id','model_identity','block','mechanism'],as_index=False).agg(I_component=('I_component','sum'),absolute_activity=('I_component',lambda x:abs(x).sum()),coordinates=('coordinate','size')));summary.append(dict(patient_id=pid,type_membership_rows=len(d),conservative_mixed_reclassifications=int(change.sum()),no_response_changes=True))
    save('M1_MEMBER_PRECURSOR_AUDIT.tsv',summary);say('MEMBER_PRECURSORS_COMPLETE',reclassified=sum(r['conservative_mixed_reclassifications'] for r in summary))
if __name__=='__main__':main()
