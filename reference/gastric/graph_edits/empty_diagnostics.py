"""Materialize every empty registered sensitivity stratum as NA, never an effect of zero."""
from common import *

def complete_empty_subsets():
    from analyze import STRATA,METRICS,describe
    a=frame(OUT/'patient_seed_aggregates.tsv');p=frame(OUT/'paired_patient_seed_aggregates.tsv')
    allagg=pd.concat([a,p],ignore_index=True);ci=frame(OUT/'response_intervals.tsv');added=[]
    for analysis,filename,expected in [
        ('both_arms_before_after_within_marginal_ranges','input_support_sensitivity.tsv',allagg),
        ('same_capacity_ge4','common_capacity4_dose_summary.tsv',allagg[allagg.experiment.isin(['T','R1'])])]:
        grid=expected[STRATA].drop_duplicates();present=ci[ci.analysis==analysis][STRATA].drop_duplicates()
        missing=grid.merge(present,on=STRATA,how='left',indicator=True)
        missing=missing[missing._merge=='left_only'][STRATA]
        reason='no_patient_with_all_consumed_inputs_inside_before_and_after' if analysis.startswith('both_arms') else 'no_original_capacity_ge4_patient_in_registered_stratum'
        for meta in missing.to_dict('records'):
            for metric in METRICS:added.append(dict(meta,analysis=analysis,metric=metric,n_patients=0,n_sources=0,
                mean=np.nan,median=np.nan,ci95_low=np.nan,ci95_high=np.nan,valid_replicates=0,total_replicates=2000,
                interval_estimable=False,status=reason,resampling_unit='all_original_sources_within_slot',
                independent_unit='patient_after_seed_average',exploratory=True))
        summary=frame(OUT/filename)
        summary=grid.merge(summary,on=STRATA,how='left',validate='one_to_one')
        summary['n_patients']=summary.n_patients.fillna(0).astype(int);summary['n_sources']=summary.n_sources.fillna(0).astype(int)
        summary['sources']=summary.sources.fillna('{}');summary['subset_status']=np.where(summary.n_patients.eq(0),reason,'available')
        save(filename,summary)
    if added:ci=pd.concat([ci,pd.DataFrame(added)],ignore_index=True)
    save('response_intervals.tsv',ci);save('analysis_nonestimable_items.tsv',ci[~ci.interval_estimable])
    check=ci[ci.n_patients==0]
    assert check['mean'].isna().all() and check['median'].isna().all() and check.ci95_low.isna().all()
    js(OUT/'EMPTY_SUBSET_DIAGNOSTICS_AUDIT.json',dict(passed=True,at=now(),added_NA_interval_records=len(added),
        empty_subset_records=len(check),no_zero_effect_imputation=True,all_registered_empty_sensitivity_strata_explicit=True))
    say('EMPTY_SENSITIVITY_SUBSETS_ACCOUNTED',added_NA_records=len(added))

if __name__=='__main__':complete_empty_subsets()
