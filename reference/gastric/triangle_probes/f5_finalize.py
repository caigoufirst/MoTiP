"""Validate the delivered scope and historical integrity, then seal all artifacts."""
from representation import *
import ast,atexit
from html.parser import HTMLParser
from urllib.parse import urlparse,unquote
import pyarrow.parquet as pq
checks=[]
def ck(name,value,**detail):
    checks.append(dict(check=name,passed=bool(value),**detail))
    if not value:js(OUT/'FINALIZATION_FAILURE.json',dict(status='failed',checks=checks));raise AssertionError(name)
class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.ids=set()
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.add(a['id'])
        for k in ['href','src']:
            if k in a:self.links.append(a[k])
def main():
    ck('all_phases_evidence',all((OUT/(x+'.json')).exists() for x in ['F0_COMPLETE','F1_COMPLETE','F2_COMPLETE','F3_COMPLETE','F4_COMPLETE','F5_NUMERIC_VALIDATION','F5_HARD_VALIDATION','F5_REPORT_COMPLETE']))
    closeout=read(OUT/'TRIANGLE_L1_CLOSEOUT.json');num=read(OUT/'F5_NUMERIC_VALIDATION.json');hard=read(OUT/'F5_HARD_VALIDATION.json');ck('closeout_earned',closeout['triangle_L1_complete'] and closeout['planned_scope_executed'] and closeout['hard_validation_passed'] and closeout['instance_trace_complete'] and num['all_passed'] and hard['all_passed']);ck('stop_boundary',closeout['stop_after']=='F5' and not closeout['layer3_started'] and not closeout['new_independent_validation_complete'])
    for n in CFG['required_outputs']:
        if n=='VALIDATION_COMPLETE.json':continue
        ck('required_output_present',(OUT/n).is_file() and (OUT/n).stat().st_size>0,artifact=n)
    ck('reproduction_code',all((RUN/'code'/n).is_file() for n in ['reproduce.py','verify_artifacts.py']))
    for p in (RUN/'code').glob('*.py'):ast.parse(p.read_text())
    freeze=read(OUT/'MODEL_FREEZE.json')
    for field,path in [('dataset_sha256',RUN/'inputs/dataset.pkl'),('preprocessing_sha256',OUT/'representation_projection.tsv'),('original_predictions_sha256',OUT/'original_predictions.parquet'),('A_evaluation_sha256',OUT/'A_EVALUATION.tsv')]:ck('frozen_anchor_unchanged',sha(path)==freeze[field],artifact=str(path))
    for f in freeze['files']:ck('frozen_model_unchanged',sha(f['path'])==f['sha256'],path=f['path'])
    expected={'input_states':175465,'interventions':808818,'state_predictions':701860,'amount_allocation_ledger':701860,'coordinate_ledger':701860,'patient_responses':432076,'training_patient_responses':2803196,'paired_context_responses':536260}
    for n,v in expected.items():ck('actual_parquet_row_count',pq.ParquetFile(OUT/(n+'.parquet')).metadata.num_rows==v,artifact=n,expected=v)
    pair=frame(OUT/'pair_evidence.tsv');z=pair[(pair.role=='heldout')&(pair.subset=='all_valid')&(pair.operation=='Q3_TRANSFER')&(pair.budget_scope=='own_donor')];ck('all23pairs_both_directions_both_reps_both_BG',len(z)==23*2*2*2 and z.groupby(['slot','pair_id']).size().eq(8).all())
    dose=frame(OUT/'dose_range_audit.tsv');ck('all_requested_doses',set(dose.q)=={0.,.1,.25,.5,.75,1.})
    figures=frame(OUT/'figure_manifest.tsv');ck('at_least5_figure_groups',figures.figure.nunique()>=5 and set(figures.format)=={'svg','pdf','png'});ck('all_figure_formats_hash',all(sha(RUN/r.path)==r.sha256 for r in figures.itertuples()));ck('original_position_reused_only',read(OUT/'reused_position_provenance.json')['new_predictions']==0 and read(OUT/'reused_position_provenance.json')['new_fits']==0)
    doseci=read(OUT/'F4_DOSE_INTERVALS_COMPLETE.json');ck('all_dose_synchronized_intervals',doseci['status']=='passed' and doseci['all_counts_and_means_match_descriptive_table'] and doseci['rows']==62216 and doseci['replicates']==2000)
    budget=read(OUT/'F5_BUDGET_FIELDS_COMPLETE.json');ck('explicit_patient_k_over_NR',budget['status']=='passed' and budget['k_over_N_registered_explicit'] and budget['new_predictions']==0)
    claims=frame(OUT/'claims.tsv');ck('all_scientific_questions_answered',len(claims)==7 and claims.conclusion.notna().all() and claims.limit.notna().all())
    # Read-only checks cover all consumed scientific assets by SHA, and old result trees by inventory.
    persist();say('F5_VERIFYING_HISTORICAL_SHA',assets=len(INPUTS))
    for j,(path,rec) in enumerate(list(INPUTS.items()),1):
        p=Path(path);st=p.stat();ck('consumed_asset_unchanged',st.st_size==rec['size'] and st.st_mtime_ns==rec['mtime_ns'] and sha(p)==rec['sha256'],path=path)
        if j%500==0:say('F5_INPUT_SHA_PROGRESS',checked=j,total=len(INPUTS))
    protected=read(RUN/'protocol/TRIANGLE_CLOSEOUT_EVIDENCE.json')['protected_artifacts']
    for rec in protected:ck('planning_protected_hash_unchanged',sha(rec['path'])==rec['sha256'],path=rec['path'])
    before=read(RUN/'inputs/historical_inventory_before.json');inventory=[]
    for root,records in before.items():
        p=Path(root);after={str(f.relative_to(p)):{'size':f.stat().st_size,'mtime_ns':f.stat().st_mtime_ns} for f in p.rglob('*') if f.is_file()};ck('historical_tree_inventory_unchanged',after==records,root=root,files=len(records));inventory.append(dict(root=root,files=len(records),unchanged=True));say('F5_HISTORY_TREE_VERIFIED',root=p.name,files=len(records))
    save('historical_integrity_validation.tsv',inventory)
    # Only currently-created final seal files are allowed to be pending link targets.
    parser=Links();parser.feed((OUT/'RESULTS.html').read_text());pending={str(RUN/'outputs_manifest.json'),str(OUT/'VALIDATION_COMPLETE.json')}
    for href in parser.links:
        u=urlparse(href)
        if href.startswith('#'):ck('html_anchor',href[1:] in parser.ids,link=href)
        elif not u.scheme:
            target=(OUT/unquote(u.path)).resolve();ck('offline_link',(target.is_file() or str(target) in pending) and target.is_relative_to(RUN),link=href)
        else:ck('no_external_report_dependency',False,link=href)
    # Shared-label transfer and quantity controls were validated from exact rational states and frozen full scores.
    v=dict(version='1.11',status='passed',completed_at=now(),F0_F5_complete=True,planned_scope_executed=True,hard_validation_passed=True,instance_trace_complete=True,triangle_L1_scope=closeout['triangle_L1_scope'],triangle_L1_complete=True,new_independent_validation_complete=False,layer3_started=False,stop_after='F5',actual_new_inner_AP_fits=144,actual_new_final_AP_fits=12,new_backbone_fits=0,nonzero_unique_model_input_predictions=410190,full_pipeline_state_replays=701860,numerical_checks=num['check_count'],hard_checks=hard['check_count'],delivery_integrity_checks=len(checks),all_passed=all(q['passed'] for q in checks),max_numerical_error=max(num['max_errors'].values()),protected_files=len(protected),consumed_scientific_assets=len(INPUTS),historical_tree_files=sum(r['files'] for r in inventory),historical_assets_read_only=True,graph_edits=0,tissue_edits=0,C02_C03_rerun=False,candidate_scope_expanded=False,figure_visual_review='7 groups inspected; original P endpoint tuples reshaped and point-touch explicitly plotted',checks=checks)
    js(OUT/'VALIDATION_COMPLETE.json',v);js(OUT/'F5_COMPLETE.json',dict(status='passed',completed_at=now(),triangle_L1_complete=True,layer3_started=False,stop_after='F5',validation_sha256=sha(OUT/'VALIDATION_COMPLETE.json')))
    persist();atexit.unregister(persist)
    artifacts=[]
    for p in sorted(RUN.rglob('*')):
        if not p.is_file() or p==RUN/'outputs_manifest.json' or p.is_relative_to(RUN/'cache') or p.is_relative_to(RUN/'logs'):continue
        artifacts.append(dict(path=str(p.relative_to(RUN)),bytes=p.stat().st_size,sha256=sha(p)))
    js(RUN/'outputs_manifest.json',dict(sealed_at=now(),artifacts=artifacts,excluded='self-referential manifest, transient cache and live runtime logs only',triangle_L1_complete=True,layer3_started=False))
    say('F5_COMPLETE',checks=len(checks),artifacts=len(artifacts),consumed_assets=len(INPUTS),historical_files=v['historical_tree_files'],triangle_L1_complete=True)
if __name__=='__main__':main()
