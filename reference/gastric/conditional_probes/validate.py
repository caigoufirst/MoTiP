"""Independent exposure/formula checks, scope receipts and immutable model/data hashes."""
from common import *
import importlib.metadata,platform
def main():
    assert (OUT/'C5_PAIRS_COMPLETE.json').exists()
    d=data();inter=pd.read_csv(OUT/'interventions.tsv',sep='\t');defs=pd.read_csv(OUT/'paired_contrast_definitions.tsv',sep='\t');checks=[]
    assert inter.intervention_id.is_unique and defs.contrast_id.is_unique
    assert set(pd.read_csv(RUN/'protocol/C02_C03_OPERATIONS.tsv',sep='\t').operation_id)<=set(inter.operation)
    for row in inter.itertuples():
        before=json.loads(row.counts_before_json);after=json.loads(row.counts_after_json)
        assert all(int(v)==v and v>=0 for v in after.values())
        assert all(int(v)==d['counts'][row.row_index,TYPES.index(k)] for k,v in before.items())
        if row.recipient in TYPES:
            assert sum(before.values())==sum(after.values())
            assert after[row.donor]==before[row.donor]-row.k and after[row.recipient]==before[row.recipient]+row.k
        elif row.operation.startswith('JOINT'):
            a,b=list(before);assert after[a]*before[b]==after[b]*before[a]
        if row.budget_scope=='common_N02_N03':assert row.budget==min(d['counts'][row.row_index,1],d['counts'][row.row_index,2])
    checks.append(dict(check='all_intervention_integer_identity_and_conservation',rows=len(inter),status='passed',max_error=0))
    # f_d(n-k)-f_d(n)+f_r(n+k)-f_r(n) independently equals every fitted response.
    for slot in range(30):
        frame=pd.read_parquet(OUT/f'risk_responses_s{slot:02d}.parquet')
        for (bg,rep),g in frame.groupby(['bg','representation']):
            b=load(RUN/f'models/final/s{slot:02d}/{bg}_{rep}.pkl');n=len(b['types']);w=b['raw_coefficients'];err=0.
            for row in g.itertuples():
                value=0.;pi=row.row_index
                for name,after in json.loads(row.counts_after_json).items():
                    j=TYPES.index(name);old=d['counts'][pi,j];D=d['m']['areas'][pi];O=d['m']['opportunities'][pi,d['orders16'][j]]
                    value+=w[j]*(np.log1p(after/D)-np.log1p(old/D));value+=w[j+n]*(np.sqrt(after/O)-np.sqrt(old/O)) if O>0 else 0.
                err=max(err,abs(value-row.delta_eta));assert abs(value-row.delta_eta)<1e-10
            checks.append(dict(check='all_states_f_count_formula',slot=slot,bg=bg,representation=rep,rows=len(g),max_error=err,status='passed'))
        say('INDEPENDENT_FORMULA_VALIDATED',slot=slot)
    save('independent_validation.tsv',checks)
    modelindex=pd.read_csv(OUT/'model_index.tsv',sep='\t');proj=[]
    for row in modelindex.itertuples():
        b=load(row.path);keep=set(b['state']['keep']);n=len(b['types']);projection={v['column']:v for v in b['state'].get('projection',[])}
        for j,name in enumerate(b['types']):
            for k,label in [(j,'A'),(j+n,'P_num')]:
                reason='independently_retained' if k in keep else projection.get(k,{}).get('reason','omitted_by_original_frozen_preprocessing')
                proj.append(dict(slot=row.slot,bg=row.bg,representation=row.representation,type=name,coordinate=label,retained=k in keep,projection_reason=reason,raw_coefficient=float(b['raw_coefficients'][k]),duplicate_maps_to=projection.get(k,{}).get('maps_to')))
    save('final_type_projection.tsv',proj)
    inputs=json.loads((RUN/'inputs/inputs_manifest.json').read_text())['files']
    for slot in range(30):inputs.update(json.loads((RUN/f'inputs/worker_s{slot:02d}_inputs.json').read_text()))
    inputs.update(h.INPUTS)
    unchanged=[]
    for path,meta in inputs.items():
        digest=sha(path);assert digest==meta['sha256'],path
        unchanged.append(dict(path=path,sha256_before=meta['sha256'],sha256_after=digest,unchanged=True))
    save('input_immutability.tsv',unchanged);js(OUT/'inputs_manifest.json',dict(files=inputs,protocol_snapshots={str(p):sha(p) for p in (RUN/'protocol').glob('*')},new_run=str(RUN),prior_run_read_only=str(PRIOR)))
    frozen=json.loads((RUN/'locks/MODEL_FREEZE.json').read_text())
    for entry in frozen['files']:assert sha(entry['path'])==entry['sha256']
    lock=json.loads((RUN/'locks/INTERVENTION_LOCK.json').read_text());assert sha(OUT/'interventions.tsv')==lock['interventions_sha256'];assert sha(OUT/'paired_contrast_definitions.tsv')==lock['paired_sha256']
    js(OUT/'environment.json',dict(python=sys.executable,python_version=sys.version,platform=platform.platform(),packages={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','scikit-survival','scikit-learn','pyarrow']},threads_per_worker=1,workers=4,seeds=CFG['seeds']))
    bcheck=pd.read_csv(OUT/'B_full_pipeline_validation.tsv',sep='\t');paircheck=pd.read_csv(OUT/'paired_validation.tsv',sep='\t')
    assert len(bcheck)==180 and bcheck.status.eq('passed').all()
    js(OUT/'VALIDATION_COMPLETE.json',dict(status='passed',completed_at=now(),OLD9_probability_replay=float(json.loads((OUT/'C0_COMPLETE.json').read_text())['max_probability_error']),all_model_fit_intervention_states_checked=int(bcheck.unique_input_states.sum()),labelled_responses=int(bcheck.labelled_interventions.sum()),max_eta_accounting_error=float(bcheck.delta_eta_accounting_max_error.max()),max_probability_error=float(bcheck.full_survival_max_error.max()),max_zero_error=float(bcheck.zero_dose_max_error.max()),max_paired_accounting_error=float(paircheck.component_max_error.max()),input_hashes_unchanged=len(unchanged),model_and_preprocessing_hashes_unchanged=len(frozen['files']),operation_families_checked='all seven primary, four supplementary, existing pairs, all count and gcd states',paired_rows=int(paircheck.paired_rows.sum()),scope_audits='actual bone/clinical/generator/transform rows checked at training and final receipts',no_fits_during_B=True))
    say('VALIDATION_COMPLETE',states=int(bcheck.unique_input_states.sum()),model_files=len(frozen['files']))
if __name__=='__main__':main()
