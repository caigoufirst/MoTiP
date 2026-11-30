"""Explicit four-coordinate curve ledger, also for simultaneous co-reduction."""
from common import *
def main():
    frame=pd.read_parquet(OUT/'risk_responses.parquet');focus=['COUNT_C02','COUNT_C03','PAIR02_03','PAIR03_02','JOINT_C02_C03']+pd.read_csv(RUN/'protocol/C02_C03_OPERATIONS.tsv',sep='\t').operation_id.tolist();frame=frame[frame.operation.isin(focus)];blocks=[];err=0.
    h.RidgeCox.fit=lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('component ledger cannot fit'))
    for (slot,bg,rep),g in frame.groupby(['slot','bg','representation'],sort=False):
        b=load(RUN/f'models/final/s{slot:02d}/{bg}_{rep}.pkl');n=len(b['types']);w=b['raw_coefficients'];before=g.counts_before_json.map(json.loads).tolist();after=g.counts_after_json.map(json.loads).tolist();names=[list(v) for v in before];meta=g[['intervention_id','state_id','slot','bg','representation','evaluation','repeat','row_index','patient_id','source_id','operation','k','budget_scope','nominal_q_aliases','D','O4','delta_eta','delta_risk730_pp']].copy()
        parts=[]
        for arm in [0,1]:
            typ=[v[arm] if len(v)>arm else '' for v in names];old=np.array([a.get(t,0) for a,t in zip(before,typ)],float);new=np.array([a.get(t,0) for a,t in zip(after,typ)],float);a0=np.log1p(old/g.D.to_numpy());a1=np.log1p(new/g.D.to_numpy());op=g.O4.to_numpy();p0=np.sqrt(np.divide(old,op,out=np.zeros(len(g)),where=op>0));p1=np.sqrt(np.divide(new,op,out=np.zeros(len(g)),where=op>0));wa=np.array([w[b['types'].index(t)] if t else 0 for t in typ]);wp=np.array([w[b['types'].index(t)+n] if t else 0 for t in typ]);deA=(a1-a0)*wa;deP=(p1-p0)*wp;parts +=[deA,deP]
            for col,value in [('type',typ),('N_before',old),('N_after',new),('A_before',a0),('A_after',a1),('P_num_before',p0),('P_num_after',p1),('raw_coefficient_A',wa),('raw_coefficient_P_num',wp),('delta_eta_A',deA),('delta_eta_P_num',deP)]:meta[f'component{arm+1}_{col}']=value
        total=sum(parts);difference=abs(total-g.delta_eta.to_numpy());err=max(err,float(difference.max()));assert difference.max()<1e-10
        meta['component_sum_delta_eta']=total;meta['roles']=np.where(g.operation.str.startswith('JOINT'),'co_reduction_type1_and_type2','donor_and_recipient_or_single_type');blocks.append(meta)
    result=save('focused_count_component_trace.parquet',pd.concat(blocks,ignore_index=True));js(OUT/'FOCUSED_COMPONENT_TRACE_COMPLETE.json',dict(status='passed',rows=len(result),max_eta_error=err,operations=sorted(result.operation.unique()),no_fits=True,all_four_coordinates_explicit=True));say('FOCUSED_COMPONENT_TRACE_COMPLETE',rows=len(result),max_eta_error=err)
if __name__=='__main__':main()
