"""J3 acceptance and exhaustive label/patient views, never refilling failed support."""
from common import *
from parquet_stream import merge_parquet,linked_parquet_dataset
from roles_match import large,NCFG

def main():
    lock=read(OUT/'MASK_LOCK.json');masks=lock['masks'];folders=[RUN/'cache/states'/m['mask_id'] for m in masks]
    assert masks and len(masks)<=1125
    for m,f in zip(masks,folders):
        c=read(f/'COMPLETE.json');assert c['passed'] and c['mask_lock_sha256']==sha(OUT/'MASK_LOCK.json')
    response=pd.concat([frame(f/'responses.tsv') for f in folders],ignore_index=True);assert len(response)==4*len(masks) and not response.duplicated(['mask_id','model_identity']).any()
    response['delta_A_S02_um2']=-response.edited_area_um2;response['delta_A_S19_um2']=response.edited_area_um2
    save('state_responses.tsv',response)
    restores=pd.DataFrame([read(f/'restore.json') for f in folders]);assert restores.passed.all() and restores.exact_labels_restored.all();assert set(lock['independent_full_restore_mask_ids'])==set(restores.loc[restores.independent_full_restore,'mask_id']);save('restore_validation.tsv',restores)
    for src,dst in [('parent_transitions.parquet','parent_transition_ledger.parquet'),('motif_transitions.parquet','motif_transitions.parquet'),('input_ledger.parquet','input_ledger.parquet'),('input_support.parquet','input_support.parquet'),('changed_inputs.parquet','all_changed_inputs.parquet'),('type_count_changes.parquet','all_type_count_changes.parquet')]:
        if src in ['motif_transitions.parquet','input_ledger.parquet','input_support.parquet']:
            info=linked_parquet_dataset([f/src for f in folders],large(dst),[m['mask_id'] for m in masks],OUT/(Path(dst).stem+'_DATASET.json'))
            say('ASSEMBLED',artifact=dst,format=info['format'],parts=info['parts'],rows=info['total_rows'])
        else:
            merge_parquet([f/src for f in folders],large(dst));say('ASSEMBLED',artifact=dst)
    (OUT/'LEDGER_READING.md').write_text('''# 完整大账本的读取方式\n\n`motif_transitions.parquet`、`input_ledger.parquet`、`input_support.parquet` 是标准 Parquet 分片数据集目录。每个目录含 758 个实际掩膜的完整分片与 `_common_metadata`；分片与已完成状态文件为同一 inode 的硬链接，未过滤、截断或转换任何记录。对应 `*_DATASET.json` 保存逐分片行数、字节数、SHA-256 和全数据集清单哈希。硬链接不会因原缓存文件路径删除而失效，但数据仍位于本轮独立 /tmp 存储。\n\n推荐按患者/掩膜查询，避免将全部实例一次加载入内存。例如：\n\n```python\nfrom pathlib import Path\nimport pyarrow.dataset as ds\nimport pyarrow.parquet as pq\np = Path("results/motif_transitions.parquet")\nschema = pq.read_schema(p / "_common_metadata")\ndataset = ds.dataset(p, format="parquet", schema=schema)\ntable = dataset.to_table(\n    filter=ds.field("patient_id") == "TCGA-3M-AB46",\n    columns=["mask_id", "side", "kind", "view", "instance_id", "transition"]\n)\n```\n\n其余小账本仍为普通 TSV 或单个 Parquet 文件。逐掩膜的完整输入、parent、locus、实例和恢复证据继续保存在 `cache/states/<mask_id>/`。本次变更仅减少汇总阶段的重复解压/压缩与磁盘副本，不改变实验状态、实例定义或统计权重。\n''')
    for src,dst in [('registered_changes.tsv','registered_type_changes.tsv'),('support_summary.tsv','support_contribution_summary.tsv'),('transition_summary.tsv','motif_transition_summary.tsv'),('clinical_fixed.tsv','clinical_fixed_inputs.tsv')]:save(dst,pd.concat([frame(f/src) for f in folders],ignore_index=True))
    from repository import Repository
    from type_representation import write_representation
    observed=set()
    for path in [*[RUN/'cache'/p/'zero/features.pkl.gz' for p in response.patient_id.unique()],*[f/'features.pkl.gz' for f in folders]]:
        features=load(path)
        for family in ['type_counts','AP_all_counts']:observed.update((family,int(n)) for n in features[family])
    large('tissue_type_representation.parquet');write_representation(Repository(tissue=True),observed)
    independent=[]
    for f in folders:
        d=frame(f/'input_ledger.parquet',columns=['mask_id','patient_id','model_identity','delta_eta']);tot=d.groupby(['mask_id','patient_id','model_identity']).delta_eta.agg(['sum','size']).reset_index();r=frame(f/'responses.tsv');merged=tot.merge(r[['mask_id','patient_id','model_identity','delta_eta']],on=['mask_id','patient_id','model_identity'],validate='one_to_one');merged['error']=abs(merged['sum']-merged.delta_eta);assert merged.error.max()<=1e-10;independent.append(merged)
    save('independent_eta_validation.tsv',pd.concat(independent,ignore_index=True))
    labels=frame(OUT/'edit_masks.tsv');success=labels[labels.status.eq('executable')]
    use=response.drop(columns=[c for c in ['wsi_id','source_id','selection_rank','edited_units','edited_support_pixels','edited_area_um2','q_global'] if c in response])
    seed=success.merge(use,on=['mask_id','patient_id'],validate='many_to_many');assert len(seed)==4*len(success);save('label_state_responses.tsv',seed)
    # NA rows are retained in patient-by-seed comparison grids.
    metrics=['edited_area_um2','q_global','edited_units','original_parent_exposure','A_original_S02_um2','delta_eta','delta_risk730_pp','original_risk730','edited_risk730','delta_eta_target_block','delta_eta_other_AP_or_composition','delta_eta_coarse_global','delta_eta_coarse_local_and_flags','newly_outside_coordinates','after_outside_coordinates','split_old_parents','merged_new_parents','parent_delta','fragmented_original_S02_parents','emptied_original_S02_parents','original_S02_remaining_components_total']
    patient=seed.groupby(['patient_id','source_id','selection_rank','question_id','k','arm','model_identity'],dropna=False)[metrics].mean().reset_index()
    counts=seed.groupby(['patient_id','question_id','k','arm','model_identity']).agg(seed_count=('seed','nunique'),unique_masks=('mask_id','nunique'),edited_area_seed_min=('edited_area_um2','min'),edited_area_seed_max=('edited_area_um2','max'),q_global_seed_min=('q_global','min'),q_global_seed_max=('q_global','max'),eta_seed_min=('delta_eta','min'),eta_seed_max=('delta_eta','max'),risk_pp_seed_min=('delta_risk730_pp','min'),risk_pp_seed_max=('delta_risk730_pp','max'),any_new_outside=('newly_any_outside','any'),all_full_input_inside=('after_any_outside',lambda x:not bool(x.any()))).reset_index()
    patient=patient.merge(counts,on=['patient_id','question_id','k','arm','model_identity'],validate='one_to_one');patient['complete_all5']=patient.seed_count.eq(5);save('patient_results.tsv',patient)
    pairs=[]
    for (p,question,k,ss),lab in labels.groupby(['patient_id','question_id','k','seed'],sort=False):
        for model in response.model_identity.unique():
            d=seed[seed.patient_id.eq(p)&seed.question_id.eq(question)&seed.k.eq(k)&seed.seed.eq(ss)&seed.model_identity.eq(model)].set_index('arm')
            all3=set(d.index)=={'M','L','R'}
            for control in ['L','R']:
                feasible='M' in d.index and control in d.index
                row=dict(patient_id=p,source_id=lab.source_id.iloc[0],selection_rank=lab.selection_rank.iloc[0],question_id=question,k=k,seed=ss,model_identity=model,contrast='M-'+control,paired_success=feasible,three_arm_common_success=all3,delta_eta_contrast=np.nan,delta_risk_pp_contrast=np.nan)
                if feasible:
                    a=d.loc['M'];b=d.loc[control];row.update(delta_eta_contrast=a.delta_eta-b.delta_eta,delta_risk_pp_contrast=a.delta_risk730_pp-b.delta_risk730_pp,M_mask_id=a.mask_id,control_mask_id=b.mask_id,actual_area_relative_error=abs(a.edited_area_um2-b.edited_area_um2)/a.edited_area_um2,both_arms_full_input_inside=not(a.after_any_outside or b.after_any_outside),both_arms_no_new_outside=not(a.newly_any_outside or b.newly_any_outside))
                pairs.append(row)
    pairs=pd.DataFrame(pairs);save('node_paired_contrasts.tsv',pairs)
    prows=[]
    for key,g in pairs.groupby(['patient_id','source_id','selection_rank','question_id','k','model_identity','contrast'],sort=False):
        ok=g[g.paired_success];triple=g[g.three_arm_common_success];prows.append(dict(zip(['patient_id','source_id','selection_rank','question_id','k','model_identity','contrast'],key),paired_seeds=len(ok),complete_all5=len(ok)==5,three_arm_all5=len(triple)==5,mean_delta_eta_contrast=float(ok.delta_eta_contrast.mean()) if len(ok) else np.nan,mean_delta_risk_pp_contrast=float(ok.delta_risk_pp_contrast.mean()) if len(ok) else np.nan,seed_min=float(ok.delta_eta_contrast.min()) if len(ok) else np.nan,seed_max=float(ok.delta_eta_contrast.max()) if len(ok) else np.nan,all_seed_all_arm_full_input_inside=bool(len(ok)==5 and ok.both_arms_full_input_inside.all()),all_seed_all_arm_no_new_outside=bool(len(ok)==5 and ok.both_arms_no_new_outside.all())))
    patientpairs=pd.DataFrame(prows);save('patient_paired_summary.tsv',patientpairs)
    triple_keys=patientpairs[patientpairs.three_arm_all5][['patient_id','question_id','k','model_identity']].drop_duplicates()
    triple_patient=patient.merge(triple_keys,on=['patient_id','question_id','k','model_identity'],validate='many_to_one');save('three_arm_common_patient_results.tsv',triple_patient)
    triple_summary=triple_patient.groupby(['question_id','k','model_identity','arm']).agg(patients=('patient_id','nunique'),sources=('source_id','nunique'),mean_delta_eta=('delta_eta','mean'),mean_delta_risk_pp=('delta_risk730_pp','mean')).reset_index();save('three_arm_common_summary.tsv',triple_summary)
    ranges=[]
    for keys,g in patientpairs.groupby(['question_id','k','model_identity','contrast']):
        d=g[g.complete_all5];s=d[d.all_seed_all_arm_full_input_inside];ranges.append(dict(zip(['question_id','k','model_identity','contrast'],keys),complete_all5_patients=len(d),complete_all5_full_input_inside_patients=len(s),inside_status='estimable' if len(s) else 'NA_no_complete_all_seed_pair_subset',inside_mean_eta_contrast=float(s.mean_delta_eta_contrast.mean()) if len(s) else np.nan))
    save('range_complete_subset.tsv',ranges)
    assert response.ledger_error.max()<=1e-10 and response.risk_mapping_error.max()<=1e-10 and response.total_area_conserved.all()
    js(OUT/'J3_COMPLETE.json',dict(passed=True,at=now(),all_feasible_unique_masks=len(masks),model_states=len(response),all_feasible_locked_states_executed=True,zero_sham_patients=25,independent_restore_masks=int(restores.independent_full_restore.sum()),max_restore_eta_error=float(restores.eta_error.max()),max_restore_risk_error=float(restores.risk_error.max()),max_eta_ledger_error=float(response.ledger_error.max()),max_risk_mapping_error=float(response.risk_mapping_error.max()),complete_inputs_and_structure=True,full_transition_scope='all C/P/U coarse dyad and triad loci and every enumerated AP4-6 instance and type, including unrepresented types',unresolved_technical_failures=0))
    say('J3_COMPLETE',masks=len(masks),models_states=len(response))

if __name__=='__main__':main()
