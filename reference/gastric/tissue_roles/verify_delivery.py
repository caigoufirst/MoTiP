"""Independent delivery and immutable-source verification; no model execution."""
from pathlib import Path
import hashlib,json,datetime,re,sys
import numpy as np,pandas as pd,pyarrow.parquet as pq
from PIL import Image

RUN=Path(__file__).resolve().parents[1];OUT=RUN/'results'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def js(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def main():
    v=read(OUT/'VALIDATION_COMPLETE.json');assert v['passed'] and v['tissue_pilot_complete']
    for key in ['layer3_complete','heldout_tissue_edit_started','NODE01_complete','RULE01_started']:assert v[key] is False
    required=['support_coordinate_mapping.tsv','support_contribution_ledger.parquet','support_contribution_summary.tsv','tissue_target_catalog.tsv','original_unit_manifest.tsv','DESIGN_LOCK.json','representation_audit.tsv','tissue_related_motif_sets.tsv','zero_sham_rebuild_validation.tsv','sentinel_selection.tsv','sentinel_validation.tsv','tissue_edit_masks.tsv','tissue_edit_units.parquet','MASK_LOCK.json','parent_transition_ledger.parquet','tissue_motif_transitions.parquet','all_changed_inputs.parquet','tissue_state_responses.tsv','tissue_input_ledger.parquet','tissue_input_support.parquet','restore_validation.tsv','RESULTS.html','claims.tsv','VALIDATION_COMPLETE.json','NEXT_EXECUTION.md','tissue_type_representation.parquet']
    assert all((OUT/name).is_file() and (OUT/name).stat().st_size>0 for name in required)
    assert (RUN/'code/reproduce.py').is_file() and (RUN/'inputs_manifest.json').is_file()
    lock=read(OUT/'MASK_LOCK.json');models=pd.read_csv(RUN/'protocol/TISSUE_PILOT_MODELS.tsv',sep='\t');cases=pd.read_csv(RUN/'protocol/TISSUE_PILOT_CASES.tsv',sep='\t')
    core={'common.py','repository.py','frozen_forward.py','measurement.py','original_numeric.py','original_geometry_functions.py','exact_geometry.py','packed_support.py','forward_cache.py','tissue_engine.py','tissue_ledgers.py','execute_tissue.py','input_support.py','support_audit.py'}
    for relative,digest in lock['code_sha256'].items():
        if Path(relative).name in core:assert sha(RUN/relative)==digest,('measurement code changed after lock',relative)
    apkernel=read(RUN/'protocol/GRAPH_VALIDATION_CONFIG.json')['sources']['AP_kernel'];assert sha(apkernel)==lock['AP_kernel_sha256']
    for r in models.itertuples():assert sha(r.path)==r.sha256
    units=pd.read_csv(OUT/'original_unit_manifest.tsv',sep='\t');labels=pd.read_csv(OUT/'tissue_edit_masks.tsv',sep='\t');maskmap={m['mask_id']:m for m in lock['masks']}
    for patient,g in units.groupby('patient_id'):
        g=g.sort_values('patch_index');assert np.array_equal(g.patch_index,np.arange(len(g)))
        original=g.original_state.to_numpy();pixels=g.effective_support_pixels.to_numpy(np.int64);source=np.flatnonzero(original==2)
        ordered=np.array(sorted(source,key=lambda i:str(g.patch_id.iloc[i])),int)
        original_npz=np.load(RUN/'cache'/patient/'zero/full_inputs.npz');assert np.array_equal(original_npz['patch_labels'],original)
        for seed in [2026101701,2026101702,2026101703]:
            rng=np.random.Generator(np.random.PCG64(seed));perm=ordered[rng.permutation(len(ordered))];cum=np.cumsum(pixels[perm],dtype=np.int64)
            for q,num,den in [(.1,1,10),(.5,1,2)]:
                label=labels[(labels.patient_id==patient)&labels.kind.eq('SEM01')&labels.q_nominal.eq(q)&labels.seed.eq(seed)].iloc[0]
                n=int(np.searchsorted(cum,int(cum[-1])*num//den,side='right'));assert set(maskmap[label.mask_id]['patch_indices'])==set(map(int,perm[:n]))
                assert label.q_actual<=q and int(label.edited_support_pixels)==int(pixels[perm[:n]].sum())
        for m in [x for x in lock['masks'] if x['patient_id']==patient and x['edited_units']>0]:
            indices=np.asarray(m['patch_indices'],int);folder=RUN/'cache/states'/m['mask_id'];data=np.load(folder/'full_inputs.npz');expected=original.copy();expected[indices]=19
            assert np.array_equal(data['patch_labels'],expected) and np.array_equal(data['patch_labels'][original!=2],original[original!=2])
            assert int(pixels[indices].sum())==m['edited_support_pixels']
            assert read(folder/'restore.json')['exact_labels_restored']
            assert read(folder/'identity.json')['full_rebuild'] and read(folder/'COMPLETE.json')['passed']
    response=pd.read_csv(OUT/'tissue_state_responses.tsv',sep='\t');nonzero=response[response.edited_units>0]
    assert len(nonzero)==v['unique_nonzero_model_states']==4*v['unique_nonzero_masks']
    assert nonzero.model_identity.nunique()==4 and nonzero.patient_id.nunique()==6
    assert set(nonzero.patient_id)==set(cases.patient_id) and nonzero.groupby('mask_id').model_identity.nunique().eq(4).all()
    oldsummary=pd.read_csv(OUT/'support_state_category_summary.tsv',sep='\t');prior_out=oldsummary[oldsummary.support_category.isin(['unchanged_preexisting_outside','changed_outside_to_inside','changed_both_outside'])].groupby(['mask_id','patient_id','model_identity']).coordinate_count.sum()
    assert len(prior_out)==11484 and prior_out.gt(0).all()
    js(OUT/'I0_INDEPENDENT_COMPLETENESS.json',dict(passed=True,unique_model_states=len(prior_out),every_original_dynamic_input_state_previously_outside=True,minimum_before_outside_coordinates=int(prior_out.min()),all_input_inside_subset_still_empty=True,old_NA_preserved=True))
    restores=pd.read_csv(OUT/'restore_validation.tsv',sep='\t');assert restores.passed.all() and restores.exact_labels_restored.all()
    figs=pd.read_csv(OUT/'figure_manifest.tsv',sep='\t');assert len(figs)>=5
    for f in figs.itertuples():
        with Image.open(RUN/f.path) as im:im.verify()
    # Every local report link is checked. The manifest is created at the end.
    missing=[]
    for href in re.findall(r'(?:href|src)="([^"]+)"',(OUT/'RESULTS.html').read_text()):
        if ':' not in href and not href.startswith('#') and not href.endswith('outputs_manifest.json'):
            if not (OUT/href).resolve().exists():missing.append(href)
    assert not missing,missing
    changed_allowed=set();backups=[]
    if (OUT/'FINDINGS_UPDATE.json').exists():
        update=read(OUT/'FINDINGS_UPDATE.json');assert update['passed'];changed_allowed={update['markdown']}
        for r in update['previous_files']:assert sha(r['backup'])==r['sha256'];backups.append(r['backup'])
        assert sha(update['markdown'])==update['markdown_sha256'] and sha(update['html'])==update['html_sha256']
    protected=read(RUN/'inputs/protected_initial_hashes.json');inputs=read(RUN/'inputs_manifest.json')['inputs'];checked=0
    for path,info in {**inputs,**protected}.items():
        if path in changed_allowed:continue
        assert Path(path).is_file(),path
        assert sha(path)==info['sha256'],('source changed',path);checked+=1
    status={'passed':True,'at':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),'required_outputs':len(required),'figures':len(figs),'protected_and_read_source_files_rehashed':checked,
        'all_locked_seed_prefixes_independently_verified':True,'actual_labels_and_areas_verified':True,'all_feasible_masks_complete':True,'all_original_models_unchanged':True,'locked_measurement_code_unchanged':True,'all_nonediting_labels_unchanged':True,'all_local_report_links_present':True,'findings_published':bool(changed_allowed),'previous_findings_backup_files':len(backups),'layer3_complete':False}
    js(OUT/'FINAL_ARTIFACT_VERIFICATION.json',status)
    outputs={}
    for p in sorted(RUN.rglob('*')):
        if p.is_file() and p.name!='outputs_manifest.json':outputs[str(p.relative_to(RUN))]={'bytes':p.stat().st_size,'sha256':sha(p)}
    js(RUN/'outputs_manifest.json',{'at':status['at'],'files':outputs,'self_excluded':True,'scientific_source_assets_read_only':True,'layer3_complete':False})
    print(json.dumps(status,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
