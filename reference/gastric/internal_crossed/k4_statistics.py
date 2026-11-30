from abl_utils import *
from analysis_core import run_analysis

def historical_reproduction():
    old=frame(H/'results/EFFICIENCY_RESULTS.parquet');old=old[old.model_identity.eq(PRIMARY)&old.patient_id.isin(PATIENTS)&old.endpoint.isin([e['id'] for e in PLAN['endpoints']])].copy()
    old['seed']=old.seed.fillna(-1).astype(int);new=frame(OUT/'PATH_ENDPOINTS.tsv').set_index(['patient_id','arm','seed','endpoint']);errors=[]
    for row in old.itertuples():
        current=new.loc[(row.patient_id,row.arm,row.seed,row.endpoint)]
        assert bool(current.hit)==bool(row.hit_within_qmax) and bool(current.hit_at_max_q)==bool(row.hit_at_max_query)
        assert pd.isna(current.a_star)==pd.isna(row.a_star)
        if pd.notna(row.a_star):assert abs(current.a_star-row.a_star)<=1e-12
        error=abs(current.E-row.score);assert error<=1e-12;errors.append(error)
    assert len(errors)==600
    oldci=frame(H/'results/EFFICIENCY_SENSITIVITY.tsv');oldci=oldci[oldci.model_identity.eq(PRIMARY)&oldci.sensitivity_endpoint.isin([e['id'] for e in PLAN['endpoints']])]
    ci=frame(OUT/'BOOTSTRAP_INTERVALS.tsv').set_index(['endpoint','contrast','bootstrap']);cierrors=[]
    for row in oldci.itertuples():
        current=ci.loc[(row.sensitivity_endpoint,'D_strategy',row.bootstrap)]
        error=max(abs(current[x]-getattr(row,x)) for x in ['estimate','lower','upper']);assert error<=1e-12;cierrors.append(error)
    assert len(cierrors)==8
    result=dict(passed=True,at=now(),historical_path_endpoint_rows=600,arms=['M19 three seeds','W deterministic','Mnext seed20261015'],
      endpoints=[e['id'] for e in PLAN['endpoints']],strategy_intervals=8,max_score_error=max(errors),max_interval_error=max(cierrors),
      original_M19_W_threshold_results_reproduced=True,first_seed_Mnext_reproduced=True)
    js(OUT/'HISTORICAL_REPRODUCTION.json',result)

if __name__=='__main__':
    assert read(OUT/'K3_COMPLETE.json')['passed'];verify_lock();run_analysis();historical_reproduction()
    js(OUT/'K4_COMPLETE.json',dict(passed=True,at=now()));say('K4_COMPLETE')
