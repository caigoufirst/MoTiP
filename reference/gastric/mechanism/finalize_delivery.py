"""Finish SM6 packaging only; never queries graphs, models, or additional candidates."""
from common import *
def finalize():
    validation=read(RUN/'VALIDATION_DATA_CHECKS.json') if (RUN/'VALIDATION_DATA_CHECKS.json').exists() else read(RUN/'VALIDATION_COMPLETE.json')
    assert validation['all_applicable_checks_passed'];assert all(c['status'] in ['passed','not_applicable_by_gate'] for c in validation['checks'])
    # Independently check supplemental total and each four-state target count against saved source tables.
    p=RUN/'tables/T2_TARGET_COUNT_PATH.tsv'
    if p.exists():
        tt=frame(p);assert len(tt)==140
        for pid,g in tt.groupby('patient_id'):
            vals=g[['n00','n10','n01','n11']].to_numpy();assert np.array_equal(vals@np.array([1,-1,-1,1]),g.Q_count)
            assert np.array_equal(g[g.type.ne('composition_total')][['n00','n10','n01','n11']].sum().to_numpy(),g[g.type.eq('composition_total')][['n00','n10','n01','n11']].iloc[0].to_numpy())
    # Every code manifest entry is checked after all presentation corrections have ended.
    save(RUN/'CODE_MANIFEST.tsv',[dict(path=str(p.relative_to(RUN)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted((RUN/'code').glob('*')) if p.is_file()])
    for r in frame(RUN/'CODE_MANIFEST.tsv').itertuples():assert sha(RUN/r.path)==r.sha256
    budget=read(RUN/'BUDGET_LEDGER.json');assert budget['actual']['new_materialized_relation_states']==0 and budget['actual']['total_forward_attempts_hard']==0
    validation.update(status='completed',technical_completion=True,artifact_packaging_at=now(),stop_after='SM6');js(RUN/'VALIDATION_COMPLETE.json',validation)
    js(OUT/'SM6_COMPLETE.json',dict(status='completed',at=now(),stop=True,artifact_packaging_only_no_new_experiments=True));js(RUN/'RUN_STATUS.json',dict(status='completed',stopped_at='SM6',next_stage=None,at=now()))
    from report_sm1 import render
    render()
    excluded={'DELIVERY_MANIFEST.json','FINAL_ARTIFACT_VERIFICATION.json'}
    files=[p for p in RUN.rglob('*') if p.is_file() and p.name not in excluded and not str(p.relative_to(RUN)).startswith(('cache/','logs/','audit/inputs_','audit/runtime_'))]
    manifest=[dict(path=str(p.relative_to(RUN)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(files)]
    js(RUN/'DELIVERY_MANIFEST.json',dict(run=str(RUN),files=manifest,external_inputs='MIGRATION_INPUT_MANIFEST.tsv'))
    # Reopen the saved manifest itself, then every payload; do not validate in-memory flags.
    saved=read(RUN/'DELIVERY_MANIFEST.json');bad=[r['path'] for r in saved['files'] if sha(RUN/r['path'])!=r['sha256']]
    if bad:
        validation.update(status='artifact_validation_failed',technical_completion=False,artifact_failures=bad);js(RUN/'VALIDATION_COMPLETE.json',validation);raise AssertionError(bad)
    js(RUN/'FINAL_ARTIFACT_VERIFICATION.json',dict(passed=True,files=len(saved['files']),all_reopened_and_rehashed=True,at=now(),new_scientific_operations=0))
    say('SM6_COMPLETE_STOP',files=len(saved['files']),historical_files=validation['historical_files_rehashed'],new_operations=0)
if __name__=='__main__':finalize()
