"""Fixed V16-2H source-removal and size-matched-control pipeline."""
from __future__ import annotations

import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from contextmotifsurv_v16.v16_1_single_patch import engineering as base
from contextmotifsurv_v16.v16_2 import pipeline as historical_pipeline
from contextmotifsurv_v16.v16_2h import common as c


def _save_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    os.replace(temporary, path)


def register_resource_monitor_recovery_if_needed()->None:
    """Version registered code after the one-CPU endpoint quantization repair."""
    if not c.REGISTRATION.exists():return
    registration=c.load_yaml(c.REGISTRATION);current=c.code_hashes()
    if registration.get("code_sha256")==current:return
    failure=c.LOG/"resource_H2_slot_fit_tss_CD_source_attempt001.json"
    if not failure.exists():raise RuntimeError("registered code changed without the expected preserved technical failure")
    evidence=c.load_json(failure);violations=evidence.get("resource",{}).get("cpu200_violations",[]);pid_rows=evidence.get("resource",{}).get("per_pid_evidence",[])
    one_cpu=all(all(len(str(value).split(","))==1 for value in row.get("affinity_values",[]) if value) for row in pid_rows)
    if evidence.get("status")!="failed" or len(violations)!=1 or violations[0].get("reason")!="cpu_percent_over_200" or not one_cpu:
        raise RuntimeError("technical recovery evidence does not match endpoint quantization case")
    prior=c.PROVENANCE/"registration_v1_before_resource_monitor_recovery.yaml"
    if not prior.exists():shutil.copy2(c.REGISTRATION,prior)
    snapshot=c.PROVENANCE/"code_snapshot_v2_endpoint_monitor_recovery"
    for source in [*c.code_paths(),c.CONFIG]:
        target=snapshot/source.relative_to(c.ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    registration["initial_code_sha256"]=registration.get("code_sha256")
    registration["code_sha256"]=current;registration["code_snapshot"]=str(snapshot.relative_to(c.ROOT))
    registration["status"]="locked_technical_monitor_endpoint_fix_before_recovery_fit"
    registration["technical_recovery"]={"reason":"one_CPU_affinity_exit_sample_CPU_clock_quantization","scientific_configuration_changed":False,
        "patient_sets_changed":False,"random_controls_redrawn":False,"preserved_failed_attempt":str(failure.relative_to(c.ROOT)),
        "raw_observed_CPU_percent":violations[0].get("observed"),"hard_affinity_CPU_count":1,"fix":"minimum_0p25_second_final_monitor_interval",
        "recovery_slot":"tss_CD_source","recovery_requirement":"full_same_configuration_refit"}
    c.write_yaml(c.REGISTRATION,registration)


def inputs() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    rows = pd.read_parquet(c.SOURCE_F / "inputs/local_cluster_rows.parquet")
    matrix = np.load(c.SOURCE_F / "inputs/descriptors_18100x3072.float64.npy", mmap_mode="r", allow_pickle=False)
    order = pd.read_csv(c.PATIENT_ORDER, sep="\t").sort_values("development_order", kind="stable").reset_index(drop=True)
    if len(rows) != c.ALL_ROWS or matrix.shape != (c.ALL_ROWS, 3072) or len(order) != c.P:
        raise RuntimeError("frozen source dimensions changed")
    training = rows.iloc[:c.TRAINING_ROWS]
    if not training.role.eq("training").all() or not rows.iloc[c.TRAINING_ROWS:].role.eq("old_reference").all():
        raise RuntimeError("training/reference row role boundary changed")
    if training.patient_id.astype(str).drop_duplicates().tolist() != order.patient_id.astype(str).tolist():
        raise RuntimeError("frozen development patient order is not aligned")
    return rows, matrix, order


def patient_balanced_weights(frame: pd.DataFrame) -> np.ndarray:
    """Equal patient mass, actual local area within each patient."""
    weights = np.zeros(len(frame), dtype=np.float64)
    patients = frame.patient_id.astype(str).to_numpy()
    unique = frame.patient_id.astype(str).drop_duplicates().tolist()
    if not unique:
        return weights
    for patient in unique:
        selected = patients == patient
        area = frame.loc[selected, "effective_area_um2"].to_numpy(np.float64)
        total = math.fsum(area)
        if not total > 0:
            raise RuntimeError(f"patient has no positive local area: {patient}")
        weights[selected] = area / total / len(unique)
    return weights


def physical_reference_weights(reference: pd.DataFrame) -> np.ndarray:
    weights = np.zeros(len(reference), dtype=np.float64)
    patients = reference.patient_id.astype(str).to_numpy()
    unique = reference.patient_id.astype(str).drop_duplicates().tolist()
    for patient in unique:
        selected = patients == patient
        area = reference.loc[selected, "effective_valid_tissue_area_um2"].to_numpy(np.float64)
        weights[selected] = area / math.fsum(area) / len(unique)
    return weights


def freeze_inputs_and_slots() -> dict[str, Any]:
    completion = c.RESULT / "H0_input_and_slot_summary.json"
    if completion.exists():
        return c.load_json(completion)
    c.ensure_roots(); rows, matrix, order = inputs()
    if order.tss.isna().any() or order.tss.astype(str).str.len().eq(0).any() or order.tss.nunique() != 21:
        raise RuntimeError("expected 21 nonempty frozen TSS")
    training = rows.iloc[:c.TRAINING_ROWS]
    per_patient = training.groupby("patient_id").agg(WSI=("wsi_id", "nunique"), local_rows=("local_id", "size"))
    if not (per_patient.WSI.eq(1).all() and per_patient.local_rows.eq(50).all()):
        raise RuntimeError("development patients are not one WSI and 50 local rows each")
    reference = pd.read_csv(c.REFERENCE_POSITIONS, sep="\t")
    if len(reference) != c.REFERENCE_PATCHES or reference.patient_id.nunique() != 6:
        raise RuntimeError("fixed physical reference denominator changed")
    roles = pd.read_csv(c.ROLE_MANIFEST, sep="\t")
    confirmation = set(roles.loc[roles.role.eq("confirmation"), "patient_id"].astype(str))
    if len(confirmation) != 6 or confirmation & set(rows.patient_id.astype(str)):
        raise RuntimeError("confirmation patient isolation failed")
    if not all(np.isfinite(matrix[start:start+256, :1536]).all() for start in range(0, len(matrix), 256)):
        raise RuntimeError("mean-only descriptor block contains nonfinite values")
    patient_ids = order.patient_id.astype(str).to_numpy()
    tss_values = sorted(order.tss.astype(str).unique())
    slots=[]; members=[]; counts=[]
    for rank, tss in enumerate(tss_values):
        source_removed = set(order.loc[order.tss.astype(str).eq(tss), "patient_id"].astype(str))
        n = len(source_removed); rng = np.random.RandomState(20260914 + rank)
        selected_indices = set(int(value) for value in rng.choice(c.P, size=n, replace=False))
        random_removed = {str(patient_ids[index]) for index in selected_indices}
        counts.append({"tss":tss,"tss_rank":rank,"patients":n,"cohort_fraction":n/c.P})
        for kind, removed in (("source_removed", source_removed), ("random_size_matched", random_removed)):
            slot_id = f"tss_{tss}_{'source' if kind=='source_removed' else 'random'}"
            retained = [patient for patient in patient_ids if patient not in removed]
            slots.append({
                "slot_id":slot_id,"target_tss":tss,"tss_rank":rank,"removal_kind":kind,
                "control_seed":None if kind=="source_removed" else 20260914+rank,
                "removed_patients":n,"retained_patients":len(retained),"fit_rows":len(retained)*50,
                "source_control_intersection":len(source_removed & removed),
                "removed_patient_order_hash":c.ordered_hash([patient for patient in patient_ids if patient in removed]),
                "retained_patient_order_hash":c.ordered_hash(retained),
                "task_status":"planned_new_scaler_PCA_and_main_fit",
            })
            for patient in patient_ids:
                members.append({"slot_id":slot_id,"target_tss":tss,"removal_kind":kind,
                    "patient_id":str(patient),"development_order":int(order.loc[order.patient_id.astype(str).eq(str(patient)),"development_order"].iloc[0]),
                    "patient_tss":str(order.loc[order.patient_id.astype(str).eq(str(patient)),"tss"].iloc[0]),
                    "membership":"removed" if patient in removed else "retained"})
    slot_frame=pd.DataFrame(slots);member_frame=pd.DataFrame(members)
    if len(slot_frame)!=42 or int((member_frame.membership=="removed").sum())!=712:
        raise RuntimeError("fixed 42-slot design did not freeze as expected")
    c.write_tsv(c.MANIFEST/"TSS_counts.tsv",pd.DataFrame(counts))
    c.write_tsv(c.MANIFEST/"fixed_42_slot_manifest.tsv",slot_frame)
    c.write_parquet(c.MANIFEST/"fixed_42_slot_patient_membership.parquet",member_frame)
    c.write_tsv(c.MANIFEST/"confirmation_seal.tsv",pd.DataFrame({"patient_id":sorted(confirmation),"V16_2H_header_reads":0,"V16_2H_pixel_reads":0,"seal_status":"fully_sealed"}))
    input_manifest=pd.DataFrame([
        {"input_id":"descriptors","path":str((c.SOURCE_F/"inputs/descriptors_18100x3072.float64.npy").relative_to(c.ROOT)),"role":"frozen_mean_plus_population_std_use_first_1536","shape_or_rows":"18100x3072"},
        {"input_id":"local_rows","path":str((c.SOURCE_F/"inputs/local_cluster_rows.parquet").relative_to(c.ROOT)),"role":"frozen_patient_WSI_local_keys_area","shape_or_rows":str(len(rows))},
        {"input_id":"patient_order","path":str(c.PATIENT_ORDER.relative_to(c.ROOT)),"role":"frozen_development_order_and_TSS","shape_or_rows":str(len(order))},
        {"input_id":"baseline_B_seed37","path":str(c.source_model_dir("B_mean_only",37).relative_to(c.ROOT)),"role":"read_only_alignment_baseline","shape_or_rows":"18100 local"},
        {"input_id":"all_G_models","path":str(c.SOURCE_G.relative_to(c.ROOT)),"role":"read_only_source_statistics_and_recurrence","shape_or_rows":"15 models"},
        {"input_id":"reference_positions","path":str(c.REFERENCE_POSITIONS.relative_to(c.ROOT)),"role":"evaluation_only","shape_or_rows":str(len(reference))},
    ])
    c.write_tsv(c.MANIFEST/"input_manifest.tsv",input_manifest)
    snapshot=c.PROVENANCE/"code_snapshot_v1"
    for source in [*c.code_paths(),c.CONFIG]:
        target=snapshot/source.relative_to(c.ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    registration={
        "schema_version":"contextmotifsurv.v16.V16_2H.registration.1.0.0","registration_id":c.RUN_ID,
        "created_at":c.now(),"status":"locked_before_42_new_scaler_PCA_and_main_fits","run_id":c.RUN_ID,
        "configuration":str(c.CONFIG.relative_to(c.ROOT)),"configuration_sha256":c.sha256_file(c.CONFIG),
        "code_sha256":c.code_hashes(),"code_snapshot":str(snapshot.relative_to(c.ROOT)),
        "training_patients":356,"training_rows":17800,"reference_rows":300,"reference_positions":52896,
        "TSS_order":tss_values,"TSS_counts":{row["tss"]:row["patients"] for row in counts},
        "patient_order_hash":c.ordered_hash(patient_ids),"slots":42,"new_scaler_PCA_fits":42,"new_main_fits":42,
        "representation":"mean_only","columns_half_open":[0,1536],"PCA":32,"G":20,"seed":37,
        "random_rule":"RandomState(20260914+tss_rank).choice(356,n_tss,replace=False)",
        "fit_scope":"retained_patients_only_physical_row_exclusion","alignment_scope":"retained_patients_only_then_locked",
        "new_WSI_reads":0,"new_UNI":0,"new_K50":0,"manual_review":"not_required_by_user","GPU_used":False,
        "formal_selected_G":None,"freeze_a_reached":False,"freeze_b_reached":False,"analysis_authorized":False,
    }
    c.write_yaml(c.REGISTRATION,registration)
    result={"status":"complete","training_patients":356,"TSS":21,"slots":42,"membership_rows":len(member_frame),
        "total_source_removed_memberships":356,"total_random_removed_memberships":356,"reference_positions":len(reference),
        "confirmation_patients_fully_sealed":6,"new_WSI_header_reads":0,"new_WSI_pixel_reads":0}
    c.write_json(completion,result);return result


def source_statistics() -> dict[str,Any]:
    completion=c.RESULT/"source_statistics/source_statistics_summary.json"
    if completion.exists():return c.load_json(completion)
    _,_,order=inputs(); patient_to_tss=order.set_index(order.patient_id.astype(str)).tss.astype(str).to_dict()
    tss_counts=order.tss.astype(str).value_counts().to_dict();all_tss=sorted(tss_counts)
    detail=[];patients_all=[];concentrations=[]
    support_all=pd.read_csv(c.SOURCE_G/"evaluation/all_model_state_support.tsv",sep="\t")
    for arm in c.ARMS:
        for seed in c.SEEDS:
            contribution=pd.read_csv(c.source_model_dir(arm,seed)/"training_state_patient_contribution.tsv",sep="\t")
            contribution["patient_id"]=contribution.patient_id.astype(str)
            contribution["tss"]=contribution.patient_id.map(patient_to_tss)
            if contribution.tss.isna().any() or len(contribution)!=20*356:
                raise RuntimeError(f"source contribution identity failed: {arm} seed{seed}")
            contribution.insert(0,"seed",seed);contribution.insert(0,"arm",arm)
            patients_all.append(contribution[["arm","seed","global_state_id","patient_id","tss","local_clusters","patient_balanced_area_weight","fraction_within_state","fraction_within_patient"]])
            for state in range(20):
                subset=contribution.loc[contribution.global_state_id.eq(state)]
                present=subset.loc[(subset.local_clusters>0)&(subset.patient_balanced_area_weight>0)]
                state_patients=len(present);state_area=math.fsum(subset.patient_balanced_area_weight)
                source_fractions=[]
                for tss in all_tss:
                    site=subset.loc[subset.tss.eq(tss)];site_present=present.loc[present.tss.eq(tss)]
                    area=math.fsum(site.patient_balanced_area_weight);area_fraction=area/state_area if state_area else 0
                    baseline=tss_counts[tss]/356
                    source_fractions.append(area_fraction)
                    detail.append({"arm":arm,"seed":seed,"global_state_id":state,"tss":tss,
                        "appearing_patients_in_TSS":len(site_present),"TSS_patients_in_cohort":tss_counts[tss],
                        "TSS_appearance_rate":len(site_present)/tss_counts[tss],"state_appearing_patients":state_patients,
                        "state_patient_fraction_from_TSS":len(site_present)/state_patients if state_patients else None,
                        "patient_balanced_state_area_from_TSS":area,"state_patient_balanced_area":state_area,
                        "state_area_fraction_from_TSS":area_fraction,"TSS_cohort_patient_fraction":baseline,
                        "area_fraction_to_cohort_fraction_enrichment":area_fraction/baseline,
                        "presence_requires_positive_local_and_area":True})
                positive=[value for value in source_fractions if value>0];hhi=math.fsum(value*value for value in source_fractions)
                entropy=-math.fsum(value*math.log(value) for value in positive)
                support=support_all.loc[(support_all.arm.eq(arm))&(support_all.seed.eq(seed))&(support_all.global_state_id.eq(state))].iloc[0]
                concentrations.append({"arm":arm,"seed":seed,"global_state_id":state,"state_patients":state_patients,
                    "state_below_historical_72":state_patients<72,"positive_TSS":len(positive),
                    "maximum_TSS_area_fraction":max(source_fractions),"TSS_area_HHI":hhi,
                    "effective_TSS_number":1/hhi if hhi else None,"normalized_TSS_area_entropy":entropy/math.log(len(all_tss)) if positive else None,
                    "historical_supported":str(support.supported).lower() in {"true","1"}})
    detail_frame=pd.DataFrame(detail);patient_frame=pd.concat(patients_all,ignore_index=True);concentration=pd.DataFrame(concentrations)
    arm_summary=concentration.groupby("arm",as_index=False).agg(
        model_states=("global_state_id","size"),mean_maximum_TSS_area_fraction=("maximum_TSS_area_fraction","mean"),
        median_maximum_TSS_area_fraction=("maximum_TSS_area_fraction","median"),mean_TSS_area_HHI=("TSS_area_HHI","mean"),
        mean_effective_TSS_number=("effective_TSS_number","mean"),mean_normalized_TSS_area_entropy=("normalized_TSS_area_entropy","mean"),
        states_below_historical_72=("state_below_historical_72","sum"))
    medoid_summary=concentration.loc[concentration.apply(lambda row:int(row.seed)==c.MEDOIDS[str(row.arm)],axis=1)].groupby("arm",as_index=False).agg(
        medoid_mean_maximum_TSS_area_fraction=("maximum_TSS_area_fraction","mean"),medoid_mean_TSS_area_HHI=("TSS_area_HHI","mean"),
        medoid_mean_effective_TSS_number=("effective_TSS_number","mean"))
    arm_summary=arm_summary.merge(medoid_summary,on="arm",validate="one_to_one")
    c.write_parquet(c.RESULT/"source_statistics/site_state_composition_15_models.parquet",detail_frame)
    c.write_parquet(c.RESULT/"source_statistics/patient_state_area_fraction_15_models.parquet",patient_frame)
    c.write_tsv(c.RESULT/"source_statistics/state_concentration_15_models.tsv",concentration)
    c.write_tsv(c.RESULT/"source_statistics/arm_concentration_summary.tsv",arm_summary)
    cg=detail_frame.loc[(detail_frame.arm=="B_mean_only")&(detail_frame.seed==37)&(detail_frame.global_state_id==16)&(detail_frame.tss=="CG")].iloc[0]
    if int(cg.appearing_patients_in_TSS)!=24 or not math.isclose(float(cg.state_area_fraction_from_TSS),1.0,abs_tol=1e-15):
        raise RuntimeError("preidentified B seed37 state16/CG source composition did not reproduce")
    result={"schema_version":"contextmotifsurv.v16.V16_2H.source_statistics.1.0.0","status":"complete",
        "models":15,"states":300,"state_TSS_rows":len(detail_frame),"patient_state_rows":len(patient_frame),"TSS":21,
        "B_seed37_state16_CG_appearing_patients":int(cg.appearing_patients_in_TSS),
        "B_seed37_state16_CG_state_area_fraction":float(cg.state_area_fraction_from_TSS),
        "arm_summary":arm_summary.set_index("arm").to_dict(orient="index"),"TSS_not_interpreted_as_scanner_or_staining_batch":True}
    c.write_json(completion,result);return result


def align_area_matrix(area:np.ndarray) -> tuple[pd.DataFrame,float,bool]:
    """Maximum-area one-to-one alignment with absent/unmatched status."""
    from scipy.optimize import linear_sum_assignment
    area=np.asarray(area,dtype=np.float64)
    row_index,column_index=linear_sum_assignment(area,maximize=True)
    optimum=math.fsum(area[row_index,column_index]);left_area=area.sum(axis=1);right_area=area.sum(axis=0)
    rows=[];global_ambiguous=False
    for left,right in zip(row_index,column_index,strict=True):
        alternative=area.copy();alternative[left,right]=-1.0
        arow,acol=linear_sum_assignment(alternative,maximize=True)
        alternative_total=math.fsum(area[arow,acol]);ambiguous=math.isclose(alternative_total,optimum,rel_tol=0,abs_tol=1e-15)
        global_ambiguous=global_ambiguous or ambiguous
        intersection=float(area[left,right]);union=float(left_area[left]+right_area[right]-intersection)
        if left_area[left]<=0:status="absent_in_alignment_training"
        elif intersection<=0:status="unmatched"
        else:status="matched"
        rows.append({"baseline_state_id":int(left),"matched_slot_state_id":int(right) if status=="matched" else pd.NA,
            "alignment_status":status,"baseline_alignment_area":float(left_area[left]),"slot_alignment_area":float(right_area[right]),
            "intersection":intersection,"area_Jaccard":intersection/union if union>0 and status=="matched" else None,
            "baseline_retained_fraction":intersection/left_area[left] if left_area[left]>0 and status=="matched" else None,
            "slot_retained_fraction":intersection/right_area[right] if right_area[right]>0 and status=="matched" else None,
            "matched_edge_tied_in_global_optimum":ambiguous,"alternative_optimum_excluding_edge":alternative_total})
    return pd.DataFrame(rows),optimum,global_ambiguous


def recurrence_complete_denominator() -> dict[str,Any]:
    completion=c.RESULT/"recurrence/recurrence_complete_denominator_summary.json"
    if completion.exists():return c.load_json(completion)
    original=pd.read_csv(c.SOURCE_G/"recurrence/medoid_state_recurrence.tsv",sep="\t")
    comparisons=[];summaries=[]
    for arm in c.ARMS:
        medoid=c.MEDOIDS[arm]
        for other in c.SEEDS:
            if other==medoid:continue
            left=min(medoid,other);right=max(medoid,other)
            path=c.SOURCE_G/f"recurrence/matrices/{arm}_seed{left:03d}_seed{right:03d}.npz"
            stored=np.load(path);area=stored["patient_balanced_area_overlap"]
            if medoid>other:area=area.T
            matched,optimum,ambiguous=align_area_matrix(area)
            matched.insert(0,"other_seed",other);matched.insert(0,"medoid_seed",medoid);matched.insert(0,"arm",arm)
            matched["Jaccard_full_denominator_contribution"]=matched.area_Jaccard.fillna(0)
            matched["retained_full_denominator_contribution"]=matched.baseline_retained_fraction.fillna(0)
            matched["global_optimum_ambiguous"]=ambiguous;matched["optimal_total_overlap"]=optimum
            comparisons.append(matched)
        block=pd.concat([value for value in comparisons if value.arm.iloc[0]==arm],ignore_index=True)
        for state in range(20):
            values=block.loc[block.baseline_state_id.eq(state)]
            successful=values.loc[values.alignment_status.eq("matched")]
            source=original.loc[(original.arm.eq(arm))&original.medoid_state.eq(state)].iloc[0]
            conditional=float(successful.area_Jaccard.mean()) if len(successful) else None
            full=math.fsum(values.Jaccard_full_denominator_contribution)/4
            if conditional is not None and not math.isclose(conditional,float(source.area_Jaccard_mean),rel_tol=0,abs_tol=2e-15):
                raise RuntimeError(f"conditional recurrence did not reproduce G: {arm} state{state}")
            summaries.append({"arm":arm,"medoid_seed":medoid,"medoid_state":state,
                "historical_distinct_patients":int(source.medoid_distinct_patients),"historical_below_72":bool(source.medoid_below_72_patients),
                "successful_matches":len(successful),"unmatched_or_absent_count":4-len(successful),"fixed_comparison_denominator":4,
                "conditional_Jaccard_mean_successful_only":conditional,"full_denominator_Jaccard_mean_unmatched_zero":full,
                "conditional_baseline_retained_mean":float(successful.baseline_retained_fraction.mean()) if len(successful) else None,
                "full_denominator_baseline_retained_mean_unmatched_zero":math.fsum(values.retained_full_denominator_contribution)/4,
                "any_matching_ambiguity":bool(values.global_optimum_ambiguous.any())})
    comparison=pd.concat(comparisons,ignore_index=True);summary=pd.DataFrame(summaries)
    c.write_parquet(c.RESULT/"recurrence/medoid_vs_other_seed_complete_denominator.parquet",comparison)
    c.write_tsv(c.RESULT/"recurrence/medoid_state_recurrence_complete_denominator.tsv",summary)
    result={"schema_version":"contextmotifsurv.v16.V16_2H.recurrence_denominator.1.0.0","status":"complete",
        "arms":3,"state_rows":len(summary),"comparison_rows":len(comparison),"fixed_denominator":4,
        "unmatched_contribution":0,"conditional_summary_retained":True,
        "B_state0_full_mean":float(summary.loc[(summary.arm=="B_mean_only")&(summary.medoid_state==0),"full_denominator_Jaccard_mean_unmatched_zero"].iloc[0]),
        "B_state17_full_mean":float(summary.loc[(summary.arm=="B_mean_only")&(summary.medoid_state==17),"full_denominator_Jaccard_mean_unmatched_zero"].iloc[0])}
    c.write_json(completion,result);return result


def _slot_spec(slot_id:str) -> tuple[pd.Series,pd.DataFrame]:
    manifest=c.load_slot_manifest();matches=manifest.loc[manifest.slot_id.eq(slot_id)]
    if len(matches)!=1:raise RuntimeError(f"unknown slot {slot_id}")
    members=pd.read_parquet(c.MANIFEST/"fixed_42_slot_patient_membership.parquet")
    return matches.iloc[0],members.loc[members.slot_id.eq(slot_id)].sort_values("development_order",kind="stable")


def _training_state_support(frame:pd.DataFrame,labels:np.ndarray,weights:np.ndarray)->pd.DataFrame:
    patients=frame.patient_id.astype(str).to_numpy();unique=frame.patient_id.astype(str).drop_duplicates().tolist();output=[]
    for state in range(20):
        selected=labels==state;state_area=math.fsum(weights[selected]);patient_amounts=[]
        for patient in unique:patient_amounts.append(math.fsum(weights[selected&(patients==patient)]))
        patient_count=sum(value>0 for value in patient_amounts)
        output.append({"slot_state_id":state,"local_clusters":int(selected.sum()),"distinct_patients":patient_count,
            "patient_fraction_of_retained":patient_count/len(unique),"patient_balanced_area":state_area,
            "max_single_patient_contribution":max(patient_amounts)/state_area if state_area else 1.0,
            "historical_72_patient_pass":patient_count>=72,"historical_72_role":"comparison_only_not_H_execution_gate"})
    return pd.DataFrame(output)


def _evaluate_label_set(
    set_name:str, baseline_labels:np.ndarray, slot_labels:np.ndarray,
    weights:np.ndarray, mapping:pd.DataFrame,
) -> tuple[dict[str,Any],pd.DataFrame]:
    from sklearn.metrics import adjusted_rand_score
    baseline=np.asarray(baseline_labels,dtype=np.int32);slot=np.asarray(slot_labels,dtype=np.int32);weights=np.asarray(weights,dtype=np.float64)
    if len(baseline)!=len(slot) or len(weights)!=len(slot) or len(slot)==0:raise RuntimeError(f"invalid evaluation set {set_name}")
    if not math.isclose(math.fsum(weights),1,rel_tol=0,abs_tol=5e-14):raise RuntimeError(f"evaluation weights do not sum to one: {set_name}")
    area=np.zeros((20,20),dtype=np.float64);counts=np.zeros((20,20),dtype=np.int64)
    np.add.at(area,(baseline,slot),weights);np.add.at(counts,(baseline,slot),1)
    baseline_area=area.sum(axis=1);slot_area=area.sum(axis=0);state_rows=[]
    map_index=mapping.set_index("baseline_state_id")
    for state in range(20):
        alignment_status=str(map_index.loc[state,"alignment_status"]);matched_value=map_index.loc[state,"matched_slot_state_id"]
        matched=None if pd.isna(matched_value) else int(matched_value)
        if baseline_area[state]<=0:
            evaluation_status="not_evaluable_baseline_absent_in_set";intersection=0.0;new_area=None;jaccard=None;left_retained=None;right_retained=None
        elif matched is None:
            evaluation_status=alignment_status;intersection=0.0;new_area=0.0;jaccard=0.0;left_retained=0.0;right_retained=None
        else:
            evaluation_status="evaluated";intersection=float(area[state,matched]);new_area=float(slot_area[matched]);union=float(baseline_area[state]+new_area-intersection)
            jaccard=intersection/union if union>0 else None;left_retained=intersection/baseline_area[state];right_retained=intersection/new_area if new_area>0 else None
        state_rows.append({"evaluation_set":set_name,"baseline_state_id":state,"matched_slot_state_id":matched,
            "alignment_training_status":alignment_status,"state_evaluation_status":evaluation_status,
            "baseline_area":float(baseline_area[state]),"matched_slot_area":new_area,"intersection_area":intersection,
            "area_Jaccard":jaccard,"baseline_retained_fraction":left_retained,"slot_retained_fraction":right_retained,
            "baseline_local_count":int(np.sum(baseline==state)),"matched_slot_local_count":int(np.sum(slot==matched)) if matched is not None else 0})
    states=pd.DataFrame(state_rows);evaluable=states.baseline_area>0;matched_eval=evaluable&states.state_evaluation_status.eq("evaluated")
    jaccard_sum=math.fsum(states.area_Jaccard.fillna(0));intersection_sum=math.fsum(states.intersection_area)
    summary={"evaluation_set":set_name,"rows_or_positions":len(slot),"patients":None,
        "ordinary_unweighted_ARI":float(adjusted_rand_score(baseline,slot)),"fixed_state_slots":20,
        "baseline_nonempty_states":int(evaluable.sum()),"not_evaluable_baseline_empty_states":int((~evaluable).sum()),
        "alignment_absent_states":int(mapping.alignment_status.eq("absent_in_alignment_training").sum()),
        "alignment_unmatched_states":int(mapping.alignment_status.eq("unmatched").sum()),
        "matched_evaluable_states":int(matched_eval.sum()),
        "Jaccard_sum_div_fixed20_missing_zero":jaccard_sum/20,
        "Jaccard_mean_over_baseline_nonempty_unmatched_zero":jaccard_sum/int(evaluable.sum()) if evaluable.any() else None,
        "conditional_Jaccard_mean_matched_evaluable":float(states.loc[matched_eval,"area_Jaccard"].mean()) if matched_eval.any() else None,
        "baseline_area_mapping_coverage":intersection_sum/math.fsum(baseline_area),
        "slot_area_mapping_coverage":intersection_sum/math.fsum(slot_area),
        "not_evaluable_states_are_not_filled_with_one":True}
    return summary,states


def _reference_expansion(rows:pd.DataFrame,baseline_all:np.ndarray,slot_all:np.ndarray)->pd.DataFrame:
    reference=pd.read_csv(c.REFERENCE_POSITIONS,sep="\t")
    local=rows.iloc[c.TRAINING_ROWS:][["patient_id","wsi_id","local_dictionary_version","local_id"]].copy()
    local["baseline_state_id"]=baseline_all[c.TRAINING_ROWS:];local["slot_state_id"]=slot_all[c.TRAINING_ROWS:]
    joined=reference.merge(local,on=["patient_id","wsi_id","local_dictionary_version","local_id"],how="left",validate="many_to_one",sort=False)
    if joined.baseline_state_id.isna().any() or joined.slot_state_id.isna().any() or joined.patch_id.astype(str).tolist()!=reference.patch_id.astype(str).tolist():
        raise RuntimeError("fixed physical reference expansion failed")
    return joined


def _patient_ari_table(rows:pd.DataFrame,baseline_all:np.ndarray,slot_all:np.ndarray,removed:set[str],reference_expanded:pd.DataFrame)->pd.DataFrame:
    from sklearn.metrics import adjusted_rand_score
    output=[]
    training=rows.iloc[:c.TRAINING_ROWS]
    for patient,group in training.groupby("patient_id",sort=False):
        index=group.index.to_numpy(int);output.append({"patient_id":str(patient),"patient_role":"development","evaluation_unit":"local_cluster",
            "development_membership":"removed" if str(patient) in removed else "retained","observations":len(index),
            "ordinary_unweighted_ARI":float(adjusted_rand_score(baseline_all[index],slot_all[index]))})
    reference_rows=rows.iloc[c.TRAINING_ROWS:]
    for patient,group in reference_rows.groupby("patient_id",sort=False):
        index=group.index.to_numpy(int);output.append({"patient_id":str(patient),"patient_role":"old_reference","evaluation_unit":"local_cluster",
            "development_membership":"not_applicable","observations":len(index),
            "ordinary_unweighted_ARI":float(adjusted_rand_score(baseline_all[index],slot_all[index]))})
    for patient,group in reference_expanded.groupby("patient_id",sort=False):
        output.append({"patient_id":str(patient),"patient_role":"old_reference","evaluation_unit":"physical_reference_position",
            "development_membership":"not_applicable","observations":len(group),
            "ordinary_unweighted_ARI":float(adjusted_rand_score(group.baseline_state_id,group.slot_state_id))})
    return pd.DataFrame(output)


def _slot_composition(rows:pd.DataFrame,labels:np.ndarray)->pd.DataFrame:
    local=rows[["patient_id","wsi_id","role","local_id","effective_area_um2"]].copy();local["slot_state_id"]=labels
    grouped=local.groupby(["patient_id","wsi_id","role","slot_state_id"],as_index=False).agg(local_clusters=("local_id","size"),actual_local_area_um2=("effective_area_um2","sum"))
    totals=grouped.groupby("wsi_id").actual_local_area_um2.sum().to_dict();identities=local[["patient_id","wsi_id","role"]].drop_duplicates("wsi_id")
    keys=pd.MultiIndex.from_product([identities.wsi_id.astype(str),range(20)],names=["wsi_id","slot_state_id"]).to_frame(index=False)
    output=keys.merge(identities,on="wsi_id",how="left",validate="many_to_one").merge(grouped,on=["patient_id","wsi_id","role","slot_state_id"],how="left",validate="one_to_one")
    output[["local_clusters","actual_local_area_um2"]]=output[["local_clusters","actual_local_area_um2"]].fillna(0)
    output["actual_local_area_fraction"]=np.asarray([float(value)/totals[str(wsi)] for value,wsi in zip(output.actual_local_area_um2,output.wsi_id,strict=True)])
    return output


def fit_slot(slot_id:str)->dict[str,Any]:
    output=c.slot_dir(slot_id);completion=output/"run_summary.json"
    if completion.exists():return c.load_json(completion)
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    spec,members=_slot_spec(slot_id);rows,matrix,_=inputs();training=rows.iloc[:c.TRAINING_ROWS]
    removed=set(members.loc[members.membership.eq("removed"),"patient_id"].astype(str));retained=set(members.loc[members.membership.eq("retained"),"patient_id"].astype(str))
    fit_mask=training.patient_id.astype(str).isin(retained).to_numpy();fit_index=np.flatnonzero(fit_mask);fit_frame=training.iloc[fit_index].copy()
    if len(fit_index)!=int(spec.fit_rows) or fit_frame.patient_id.nunique()!=int(spec.retained_patients):raise RuntimeError(f"slot retained denominator mismatch: {slot_id}")
    weights=patient_balanced_weights(fit_frame);x=np.asarray(matrix[fit_index,:1536],dtype=np.float64)
    mean=np.einsum("i,ij->j",weights,x,optimize=False);delta=x-mean
    variance=np.einsum("i,ij,ij->j",weights,delta,delta,optimize=False);std=np.sqrt(variance);constant=std==0;std[constant]=1.0
    weighted=(delta/std)*np.sqrt(weights[:,None]);del delta
    with threadpool_limits(limits=1):
        started=time.monotonic();u,singular,vt=np.linalg.svd(weighted,full_matrices=False);svd_seconds=time.monotonic()-started
        del u,weighted
        vt=historical_pipeline._canonicalize_svd_rows(vt,singular)
    threshold=max(x.shape)*np.finfo(np.float64).eps*float(singular[0]);rank=int(np.count_nonzero(singular>threshold))
    if rank<32:raise RuntimeError(f"slot {slot_id} weighted PCA rank {rank} below 32")
    basis=np.ascontiguousarray(vt[:32],dtype=np.float64);del vt,x
    scores=np.empty((c.ALL_ROWS,32),dtype=np.float64)
    with threadpool_limits(limits=1):
        for begin in range(0,c.ALL_ROWS,256):
            end=min(begin+256,c.ALL_ROWS);scores[begin:end]=((np.asarray(matrix[begin:end,:1536])-mean)/std)@basis.T
        started=time.monotonic();model=KMeans(n_clusters=20,init="k-means++",n_init=20,algorithm="lloyd",max_iter=300,tol=1e-4,random_state=37,copy_x=True).fit(
            np.ascontiguousarray(scores[fit_index]),sample_weight=weights)
        fit_seconds=time.monotonic()-started;centers=np.asarray(model.cluster_centers_,dtype=np.float64)
        fit_labels,fit_distances=base.nearest_centers(np.asarray(scores[fit_index]),centers)
        all_labels,all_distances=base.nearest_centers(scores,centers)
    if np.count_nonzero(np.bincount(fit_labels,minlength=20))!=20:raise RuntimeError(f"slot {slot_id} has empty fitted state")
    baseline_local=pd.read_parquet(c.source_model_dir("B_mean_only",37)/"local_to_global.parquet")
    baseline_all=baseline_local.global_state_id.to_numpy(np.int32)
    alignment_area=np.zeros((20,20),dtype=np.float64);alignment_counts=np.zeros((20,20),dtype=np.int64)
    np.add.at(alignment_area,(baseline_all[fit_index],fit_labels),weights);np.add.at(alignment_counts,(baseline_all[fit_index],fit_labels),1)
    mapping,optimum,ambiguous=align_area_matrix(alignment_area)
    for state,row in mapping.set_index("baseline_state_id").iterrows():
        matched=row.matched_slot_state_id
        mapping.loc[mapping.baseline_state_id.eq(state),"local_count_intersection"]=0 if pd.isna(matched) else int(alignment_counts[state,int(matched)])
    output.mkdir(parents=True,exist_ok=True)
    _save_npy(output/"scaler_mean.float64.npy",mean);_save_npy(output/"scaler_std.float64.npy",std)
    _save_npy(output/"singular_values.float64.npy",singular);_save_npy(output/"pca_basis_32.float64.npy",basis)
    _save_npy(output/"all_scores_18100x32.float64.npy",scores);_save_npy(output/"global_centers_PCA32.float64.npy",centers)
    _save_npy(output/"all_labels.int32.npy",all_labels);_save_npy(output/"all_distances.float64.npy",all_distances)
    np.savez_compressed(output/"alignment_overlap.npz",patient_balanced_area_overlap=alignment_area,local_count_overlap=alignment_counts)
    c.write_tsv(output/"alignment_state_mapping.tsv",mapping)
    local=rows[["descriptor_row","patient_id","wsi_id","role","development_order","local_dictionary_version","local_id","local_key","effective_area_um2"]].copy()
    local["slot_state_id"]=all_labels;local["distance_to_slot_center"]=all_distances;c.write_parquet(output/"local_to_global.parquet",local)
    support=_training_state_support(fit_frame,fit_labels,weights);c.write_tsv(output/"retained_training_state_support.tsv",support)
    reference_expanded=_reference_expansion(rows,baseline_all,all_labels)
    removed_index=np.flatnonzero(training.patient_id.astype(str).isin(removed).to_numpy())
    evaluation_specs=[
        ("retained_development_local",fit_index,patient_balanced_weights(training.iloc[fit_index])),
        ("removed_development_local",removed_index,patient_balanced_weights(training.iloc[removed_index])),
        ("all356_development_local",np.arange(c.TRAINING_ROWS),patient_balanced_weights(training)),
        ("old_reference_local",np.arange(c.TRAINING_ROWS,c.ALL_ROWS),patient_balanced_weights(rows.iloc[c.TRAINING_ROWS:])),
    ]
    summaries=[];state_tables=[]
    for set_name,index,set_weights in evaluation_specs:
        summary,states=_evaluate_label_set(set_name,baseline_all[index],all_labels[index],set_weights,mapping)
        summary["patients"]=int(rows.iloc[index].patient_id.nunique());summaries.append(summary);state_tables.append(states)
    physical_summary,physical_states=_evaluate_label_set("old_reference_physical",reference_expanded.baseline_state_id.to_numpy(np.int32),reference_expanded.slot_state_id.to_numpy(np.int32),physical_reference_weights(reference_expanded),mapping)
    physical_summary["patients"]=6;summaries.append(physical_summary);state_tables.append(physical_states)
    evaluation=pd.DataFrame(summaries);state_evaluation=pd.concat(state_tables,ignore_index=True)
    patient_ari=_patient_ari_table(rows,baseline_all,all_labels,removed,reference_expanded)
    composition=_slot_composition(rows,all_labels)
    for frame in (evaluation,state_evaluation,patient_ari,composition):frame.insert(0,"removal_kind",str(spec.removal_kind));frame.insert(0,"target_tss",str(spec.target_tss));frame.insert(0,"slot_id",slot_id)
    c.write_tsv(output/"evaluation_set_summary.tsv",evaluation);c.write_parquet(output/"evaluation_state_metrics.parquet",state_evaluation)
    c.write_parquet(output/"patient_ARI.parquet",patient_ari);c.write_parquet(output/"WSI_area_composition.parquet",composition)
    explained=singular**2;explained_fraction=math.fsum(explained[:32])/math.fsum(explained)
    result={"schema_version":"contextmotifsurv.v16.V16_2H.slot.1.0.0","status":"complete","slot_id":slot_id,
        "target_tss":str(spec.target_tss),"removal_kind":str(spec.removal_kind),"removed_patients":len(removed),"retained_patients":len(retained),
        "fit_rows":len(fit_index),"reference_fit_weight":0,"removed_patient_fit_weight":0,"physically_excluded_fit_rows":len(removed_index),
        "PCA":32,"G":20,"seed":37,"rank":rank,"constant_features":int(constant.sum()),"explained_variance_32":explained_fraction,
        "svd_wall_seconds":svd_seconds,"kmeans_wall_seconds":fit_seconds,"kmeans_inertia":float(model.inertia_),"kmeans_iterations":int(model.n_iter_),
        "alignment_scope":"retained_patients_only","alignment_optimal_total_overlap":optimum,"alignment_global_ambiguity":ambiguous,
        "absent_baseline_states_in_alignment_training":int(mapping.alignment_status.eq("absent_in_alignment_training").sum()),
        "unmatched_baseline_states_in_alignment_training":int(mapping.alignment_status.eq("unmatched").sum()),
        "fitted_states_nonempty":20,"WSI_compositions":int(composition.wsi_id.nunique()),"local_rows_assigned":len(local),
        "old_reference_physical_ARI":float(physical_summary["ordinary_unweighted_ARI"]),
        "old_reference_physical_mapping_coverage":float(physical_summary["baseline_area_mapping_coverage"]),
        "new_WSI_reads":0,"new_UNI":0,"new_K50":0,"GPU_used":False,
        "hashes":{"scaler_mean":c.sha256_file(output/"scaler_mean.float64.npy"),"scaler_std":c.sha256_file(output/"scaler_std.float64.npy"),
            "basis":c.sha256_file(output/"pca_basis_32.float64.npy"),"centers":c.sha256_file(output/"global_centers_PCA32.float64.npy")}}
    c.write_json(completion,result);return result


def consolidate_slots() -> dict[str,Any]:
    completion=c.RESULT/"evaluation/consolidation_summary.json"
    if completion.exists():return c.load_json(completion)
    manifest=c.load_slot_manifest();summaries=[];evaluations=[];states=[];patients=[];compositions=[];mappings=[]
    for item in manifest.itertuples(index=False):
        directory=c.slot_dir(str(item.slot_id));summaries.append(c.load_json(directory/"run_summary.json"))
        evaluations.append(pd.read_csv(directory/"evaluation_set_summary.tsv",sep="\t"))
        states.append(pd.read_parquet(directory/"evaluation_state_metrics.parquet"));patients.append(pd.read_parquet(directory/"patient_ARI.parquet"))
        compositions.append(pd.read_parquet(directory/"WSI_area_composition.parquet"))
        mapping=pd.read_csv(directory/"alignment_state_mapping.tsv",sep="\t");mapping.insert(0,"removal_kind",item.removal_kind);mapping.insert(0,"target_tss",item.target_tss);mapping.insert(0,"slot_id",item.slot_id);mappings.append(mapping)
    evaluation=pd.concat(evaluations,ignore_index=True);state=pd.concat(states,ignore_index=True);patient=pd.concat(patients,ignore_index=True);composition=pd.concat(compositions,ignore_index=True);mapping=pd.concat(mappings,ignore_index=True)
    c.write_tsv(c.RESULT/"evaluation/all_slot_set_summary.tsv",evaluation)
    c.write_parquet(c.RESULT/"evaluation/all_slot_state_metrics.parquet",state)
    c.write_parquet(c.RESULT/"evaluation/all_patient_ARI.parquet",patient)
    c.write_parquet(c.RESULT/"composition/all_slot_WSI_area_composition.parquet",composition)
    c.write_parquet(c.RESULT/"matching/all_slot_alignment_state_mapping.parquet",mapping)
    metric_names=("ordinary_unweighted_ARI","Jaccard_sum_div_fixed20_missing_zero","Jaccard_mean_over_baseline_nonempty_unmatched_zero","conditional_Jaccard_mean_matched_evaluable","baseline_area_mapping_coverage","slot_area_mapping_coverage")
    pair_rows=[]
    for tss in sorted(manifest.target_tss.astype(str).unique()):
        source_slot=str(manifest.loc[(manifest.target_tss.astype(str)==tss)&manifest.removal_kind.eq("source_removed"),"slot_id"].iloc[0])
        random_slot=str(manifest.loc[(manifest.target_tss.astype(str)==tss)&manifest.removal_kind.eq("random_size_matched"),"slot_id"].iloc[0])
        base={"target_tss":tss,"source_slot_id":source_slot,"random_slot_id":random_slot,
            "removed_patients":int(manifest.loc[manifest.slot_id.eq(source_slot),"removed_patients"].iloc[0]),
            "source_control_removed_patient_intersection":int(manifest.loc[manifest.slot_id.eq(random_slot),"source_control_intersection"].iloc[0])}
        for set_name in ("retained_development_local","removed_development_local","all356_development_local","old_reference_local","old_reference_physical"):
            left=evaluation.loc[(evaluation.slot_id.eq(source_slot))&evaluation.evaluation_set.eq(set_name)].iloc[0]
            right=evaluation.loc[(evaluation.slot_id.eq(random_slot))&evaluation.evaluation_set.eq(set_name)].iloc[0]
            for metric in metric_names:
                base[f"{set_name}__source__{metric}"]=left[metric]
                base[f"{set_name}__random__{metric}"]=right[metric]
                base[f"{set_name}__source_minus_random__{metric}"]=float(left[metric]-right[metric]) if pd.notna(left[metric]) and pd.notna(right[metric]) else None
        pair_rows.append(base)
    pairs=pd.DataFrame(pair_rows);c.write_tsv(c.RESULT/"evaluation/source_vs_random_size_matched_pairs.tsv",pairs)
    _make_figures(pairs)
    source_summaries=[item for item in summaries if item["removal_kind"]=="source_removed"]
    random_summaries=[item for item in summaries if item["removal_kind"]=="random_size_matched"]
    result={"schema_version":"contextmotifsurv.v16.V16_2H.consolidation.1.0.0","status":"complete","slots":len(summaries),
        "source_removal_slots":len(source_summaries),"random_size_matched_slots":len(random_summaries),
        "new_scaler_PCA":len(summaries),"new_main_fits":len(summaries),"evaluation_set_rows":len(evaluation),
        "state_evaluation_rows":len(state),"patient_ARI_rows":len(patient),"WSI_composition_rows":len(composition),
        "alignment_state_rows":len(mapping),"source_random_pairs":len(pairs),
        "failed_slots":sum(item.get("status")!="complete" for item in summaries),
        "absent_alignment_training_state_rows":int(mapping.alignment_status.eq("absent_in_alignment_training").sum()),
        "unmatched_alignment_training_state_rows":int(mapping.alignment_status.eq("unmatched").sum()),
        "no_p_values_or_confidence_intervals":True,"descriptive_single_random_control_per_TSS":True}
    c.write_json(completion,result);return result


def _make_figures(pairs:pd.DataFrame)->None:
    from PIL import Image,ImageDraw
    output=c.FIGURE/"diagnostics";output.mkdir(parents=True,exist_ok=True)
    arm=pd.read_csv(c.RESULT/"source_statistics/arm_concentration_summary.tsv",sep="\t")
    concentration=pd.read_csv(c.RESULT/"source_statistics/state_concentration_15_models.tsv",sep="\t")
    recurrence=pd.read_csv(c.RESULT/"recurrence/medoid_state_recurrence_complete_denominator.tsv",sep="\t")
    def bar(values:list[float],labels:list[str],title:str,path:Path,ymax:float|None=None)->None:
        finite=[float(value) for value in values if pd.notna(value)];limit=ymax or max(finite+[1e-12])*1.08
        image=Image.new("RGB",(1100,600),"white");draw=ImageDraw.Draw(image);left,right,top,bottom=70,1060,60,510
        draw.text((20,18),title,fill="black");draw.rectangle((left,top,right,bottom),outline="black",width=2);width=(right-left)/len(values)
        for index,(value,label) in enumerate(zip(values,labels,strict=True)):
            value=float(value);x0=int(left+index*width+5);x1=int(left+(index+1)*width-5);y=int(bottom-min(value/limit,1)*(bottom-top))
            color=((47+index*37)%220,(98+index*53)%220,(145+index*29)%220);draw.rectangle((x0,y,x1,bottom),fill=color)
            draw.text((x0,bottom+8),str(label),fill="black");draw.text((x0,max(top,y-17)),f"{value:.3f}",fill="black")
        image.save(path,format="PNG")
    bar(arm.medoid_mean_maximum_TSS_area_fraction.tolist(),arm.arm.tolist(),"Medoid states: mean maximum TSS area fraction",output/"arm_medoid_source_concentration.png",1)
    b=concentration.loc[(concentration.arm=="B_mean_only")&(concentration.seed==37)].sort_values("global_state_id")
    bar(b.maximum_TSS_area_fraction.tolist(),b.global_state_id.astype(str).tolist(),"B seed37 state maximum TSS area fraction",output/"B_seed37_state_source_concentration.png",1)
    key="old_reference_physical__source_minus_random__ordinary_unweighted_ARI"
    bar((pairs[key]+1).tolist(),pairs.target_tss.tolist(),"Fixed-reference ARI source-minus-random delta shifted +1 (zero delta=1)",output/"paired_reference_ARI_delta.png",2)
    key="retained_development_local__source_minus_random__baseline_area_mapping_coverage"
    bar((pairs[key]+1).tolist(),pairs.target_tss.tolist(),"Retained alignment coverage source-minus-random shifted +1",output/"paired_retained_mapping_coverage_delta.png",2)
    low=b.loc[b.state_below_historical_72].merge(recurrence.loc[recurrence.arm.eq("B_mean_only")],left_on="global_state_id",right_on="medoid_state",validate="one_to_one")
    bar(low.full_denominator_Jaccard_mean_unmatched_zero.tolist(),low.global_state_id.astype(str).tolist(),"B seed37 low-coverage states: four-comparison Jaccard",output/"B_low_coverage_full_denominator_recurrence.png",1)


def resource_summary()->dict[str,Any]:
    records=[c.load_json(path) for path in sorted(c.LOG.glob("resource_*_attempt*.json"))];peaks=[];rss=[];cpu_seconds=0.0;wall=0.0
    for record in records:
        evidence=record.get("resource",{});wall+=float(evidence.get("phase_wall_seconds",0));cpu_seconds+=float(evidence.get("observed_process_tree_cpu_seconds_lower_bound",0))
        if evidence.get("peak_process_tree_rss_bytes") is not None:rss.append(float(evidence["peak_process_tree_rss_bytes"]))
        for item in evidence.get("per_pid_evidence",[]):
            if item.get("cpu_percent_peak") is not None:peaks.append(float(item["cpu_percent_peak"]))
    latest={}
    for record in records:
        key=(record.get("phase"),record.get("subject"));latest[key]=max(latest.get(key,record),record,key=lambda item:int(item.get("attempt",0)))
    raw_flags=[];adjudicated=[];validated=[]
    for record in records:
        for violation in record.get("resource",{}).get("cpu200_violations",[]):
            entry={"phase":record.get("phase"),"subject":record.get("subject"),"attempt":record.get("attempt"),**violation};raw_flags.append(entry)
            pid_rows=record.get("resource",{}).get("per_pid_evidence",[]);one_cpu=all(all(len(str(value).split(","))==1 for value in row.get("affinity_values",[]) if value) for row in pid_rows)
            recovered=latest.get((record.get("phase"),record.get("subject")),{}).get("status")=="complete" and int(latest[(record.get("phase"),record.get("subject"))].get("attempt",0))>int(record.get("attempt",0))
            if violation.get("reason")=="cpu_percent_over_200" and one_cpu and recovered:adjudicated.append(entry)
            else:validated.append(entry)
    all_latest_complete=all(item.get("status")=="complete" for item in latest.values())
    return {"schema_version":"contextmotifsurv.v16.V16_2H.resources.1.0.0","status":"complete_with_preserved_recovered_failure" if all_latest_complete and any(item.get("status")=="failed" for item in records) else ("complete" if all_latest_complete else "incomplete_or_unrecovered_failure"),
        "attempt_records":len(records),"complete_attempts":sum(item.get("status")=="complete" for item in records),"failed_attempts":sum(item.get("status")=="failed" for item in records),
        "phase_wall_seconds_sum":wall,"observed_process_tree_CPU_seconds_lower_bound":cpu_seconds,"maximum_recorded_PID_CPU_percent":max(peaks,default=None),
        "peak_process_tree_rss_bytes":max(rss,default=None),"CPU200_violations":len(validated),"raw_CPU200_flags":len(raw_flags),
        "adjudicated_endpoint_quantization_flags":len(adjudicated),"raw_CPU200_flag_details":raw_flags,"all_phase_subjects_latest_attempt_complete":all_latest_complete,
        "monitor_errors":sum(len(item.get("resource",{}).get("monitor_errors",[])) for item in records),"GPU_used":False,"GPU_count":0,
        "maximum_parallel_compute_workers":1,"library_threads":1,"affinity_CPUs_per_PID":1,"new_scaler_PCA_fits":42,"new_global_main_fits":42,
        "new_WSI_reads":0,"new_UNI":0,"new_local_K50_fits":0}


def finalize(independent_status:str="pending")->dict[str,Any]:
    source=c.load_json(c.RESULT/"source_statistics/source_statistics_summary.json");recurrence=c.load_json(c.RESULT/"recurrence/recurrence_complete_denominator_summary.json")
    consolidation=c.load_json(c.RESULT/"evaluation/consolidation_summary.json");resources=resource_summary();c.write_json(c.RESULT/"resource_summary.json",resources)
    summary={"schema_version":"contextmotifsurv.v16.V16_2H.run_summary.1.0.0","run_id":c.RUN_ID,
        "status":"complete" if independent_status=="passed" else "automatic_products_complete_verification_pending",
        "H0_complete":(c.RESULT/"H0_input_and_slot_summary.json").exists(),"H1_source_statistics_complete":source["status"]=="complete",
        "H1_recurrence_denominator_complete":recurrence["status"]=="complete","H2_42_slots_complete":consolidation["slots"]==42 and consolidation["failed_slots"]==0,
        "H3_reports_complete":True,"new_scaler_PCA_fits":42,"new_global_main_fits":42,"source_removal_models":21,"random_size_matched_models":21,
        "failed_model_slots":consolidation["failed_slots"],"independent_verification_status":independent_status,
        "source_statistics_models":15,"source_statistics_states":300,"recurrence_state_rows":60,"recurrence_comparison_rows":240,
        "all_slot_local_assignments":42*18100,"all_slot_WSI_compositions":42*362,"reference_positions_per_slot":52896,
        "absent_alignment_training_state_rows":consolidation["absent_alignment_training_state_rows"],"unmatched_alignment_training_state_rows":consolidation["unmatched_alignment_training_state_rows"],
        "single_random_control_per_TSS":True,"p_values_or_confidence_intervals_computed":False,"independent_validation_claimed":False,"pathology_accuracy_claimed":False,
        "historical_72_patient_gate_role":"comparison_only_not_H_execution_gate","formal_selected_G":None,"freeze_a_reached":False,"freeze_b_reached":False,
        "analysis_authorized":False,"V16_3_authorized":False,"confirmation_access_authorized":False,"manual_review_status":"not_required_by_user",
        "bootstrap_runs":0,"permutation_runs":0,"shift_runs":0,"cell_runs":0,"motif_runs":0,"OS_runs":0,
        "new_WSI_header_reads":0,"new_WSI_pixel_reads":0,"UNI_extractions":0,"local_K50_fits":0,"GPU_used":False,
        "resource_status":resources["status"],"unresolved_engineering_blockers":[]}
    c.write_json(c.RESULT/"run_summary.json",summary);_write_reports(summary);return summary


def _write_reports(summary:dict[str,Any])->None:
    arm=pd.read_csv(c.RESULT/"source_statistics/arm_concentration_summary.tsv",sep="\t").set_index("arm")
    concentration=pd.read_csv(c.RESULT/"source_statistics/state_concentration_15_models.tsv",sep="\t")
    detail=pd.read_parquet(c.RESULT/"source_statistics/site_state_composition_15_models.parquet")
    recurrence=pd.read_csv(c.RESULT/"recurrence/medoid_state_recurrence_complete_denominator.tsv",sep="\t")
    pairs=pd.read_csv(c.RESULT/"evaluation/source_vs_random_size_matched_pairs.tsv",sep="\t")
    mapping=pd.read_parquet(c.RESULT/"matching/all_slot_alignment_state_mapping.parquet")
    resources=c.load_json(c.RESULT/"resource_summary.json")
    reference_delta=pairs["old_reference_physical__source_minus_random__ordinary_unweighted_ARI"]
    retained_delta=pairs["retained_development_local__source_minus_random__baseline_area_mapping_coverage"]
    all_delta=pairs["all356_development_local__source_minus_random__ordinary_unweighted_ARI"]
    b=concentration.loc[(concentration.arm=="B_mean_only")&(concentration.seed==37)]
    low=b.loc[b.state_below_historical_72].merge(recurrence.loc[recurrence.arm.eq("B_mean_only")],left_on="global_state_id",right_on="medoid_state",validate="one_to_one")
    top=detail.loc[(detail.arm=="B_mean_only")&(detail.seed==37)].sort_values("state_area_fraction_from_TSS",ascending=False).head(8)
    top_lines=[f"| {int(row.global_state_id)} | {row.tss} | {int(row.appearing_patients_in_TSS)}/{int(row.state_appearing_patients)} | {row.state_area_fraction_from_TSS:.4f} |" for row in top.itertuples(index=False)]
    absent=mapping.loc[mapping.alignment_status.eq("absent_in_alignment_training"),["slot_id","target_tss","removal_kind","baseline_state_id"]]
    unmatched=mapping.loc[mapping.alignment_status.eq("unmatched"),["slot_id","target_tss","removal_kind","baseline_state_id"]]
    b_jointly_more=(arm.loc["B_mean_only","medoid_mean_maximum_TSS_area_fraction"]>max(arm.loc["A_mean_std","medoid_mean_maximum_TSS_area_fraction"],arm.loc["C_std_only","medoid_mean_maximum_TSS_area_fraction"]) and arm.loc["B_mean_only","medoid_mean_TSS_area_HHI"]>max(arm.loc["A_mean_std","medoid_mean_TSS_area_HHI"],arm.loc["C_std_only","medoid_mean_TSS_area_HHI"]))
    concentration_answer="B的medoid状态在平均最大TSS面积份额和平均HHI两项上均高于A/C，显示更强的来源集中" if b_jointly_more else "B在平均最大TSS面积份额与HHI上未同时高于A/C，来源集中证据是混合的"
    absent_listing="；".join(f"{row.slot_id}:baseline_state{int(row.baseline_state_id)}" for row in absent.itertuples(index=False)) if len(absent) else "无"
    unmatched_listing="；".join(f"{row.slot_id}:baseline_state{int(row.baseline_state_id)}" for row in unmatched.itertuples(index=False)) if len(unmatched) else "无"
    reference_direction="来源剔除平均造成更低的固定参考ARI" if reference_delta.mean()<0 else "来源剔除平均未造成比同人数随机剔除更低的固定参考ARI"
    report=f"""# V16-2H 来源依赖诊断报告

## 固定设计与结论边界

固定`mean-only/PCA32/G20/seed37`的21个TSS来源剔除与21个同人数单次随机剔除均完成。每槽在保留患者上独立重拟合scaler、加权full-SVD PCA32和KMeans；共严格42个新PCA与42个主fit。匹配只用保留患者学习并锁定到剔除患者和旧参考。这里是开发字典敏感性诊断，不是独立准确率验证；TSS不是扫描仪或染色批次标签。

## A/B/C来源集中

| 支路 | medoid状态平均最大TSS面积占比 | medoid平均TSS HHI | medoid平均有效TSS数 |
|---|---:|---:|---:|
| A mean+std | {arm.loc['A_mean_std','medoid_mean_maximum_TSS_area_fraction']:.6f} | {arm.loc['A_mean_std','medoid_mean_TSS_area_HHI']:.6f} | {arm.loc['A_mean_std','medoid_mean_effective_TSS_number']:.3f} |
| B mean-only | {arm.loc['B_mean_only','medoid_mean_maximum_TSS_area_fraction']:.6f} | {arm.loc['B_mean_only','medoid_mean_TSS_area_HHI']:.6f} | {arm.loc['B_mean_only','medoid_mean_effective_TSS_number']:.3f} |
| C std-only | {arm.loc['C_std_only','medoid_mean_maximum_TSS_area_fraction']:.6f} | {arm.loc['C_std_only','medoid_mean_TSS_area_HHI']:.6f} | {arm.loc['C_std_only','medoid_mean_effective_TSS_number']:.3f} |

这些连续指标同时提供了来源面积份额、队列人数基线和富集分子/分母；大TSS天然人数多不会仅凭计数被叫作富集。就预定的聚合描述而言，{concentration_answer}；这不是病理或技术原因裁决，也没有转成新的来源硬门。

| B seed37状态 | 最大面积TSS | 出现患者/状态患者 | 该TSS面积占比 |
|---:|---|---:|---:|
{chr(10).join(top_lines)}

B状态16仍精确表现为24/24个出现患者来自CG、患者均衡状态面积100%来自CG。B低于历史72患者的{len(low)}个medoid状态，最大TSS面积份额均值为`{low.maximum_TSS_area_fraction.mean():.6f}`、范围`[{low.maximum_TSS_area_fraction.min():.6f},{low.maximum_TSS_area_fraction.max():.6f}]`。因此“高seed重现的低覆盖状态”中确有不同程度的来源集中，但来源集中不能单独证明技术伪影或生物亚型。

## 重现完整分母

G的原条件均值保留；H为每个medoid状态固定4次比较并将unmatched贡献记0。B状态0/17的完整分母Jaccard分别为`{float(recurrence.loc[(recurrence.arm=='B_mean_only')&(recurrence.medoid_state==0),'full_denominator_Jaccard_mean_unmatched_zero'].iloc[0]):.6f}`/`{float(recurrence.loc[(recurrence.arm=='B_mean_only')&(recurrence.medoid_state==17),'full_denominator_Jaccard_mean_unmatched_zero'].iloc[0]):.6f}`。B低于历史72患者的{len(low)}个状态，条件均值的状态间均值为`{low.conditional_Jaccard_mean_successful_only.mean():.6f}`，完整四次分母均值为`{low.full_denominator_Jaccard_mean_unmatched_zero.mean():.6f}`。固定seed重现与来源覆盖继续分开解释。

## 来源剔除与同人数对照

21个固定参考配对的“来源剔除−随机剔除”物理位置ARI差：均值`{reference_delta.mean():+.6f}`、中位数`{reference_delta.median():+.6f}`、范围`[{reference_delta.min():+.6f},{reference_delta.max():+.6f}]`；按均值方向，{reference_direction}。保留患者匹配面积覆盖差：均值`{retained_delta.mean():+.6f}`、范围`[{retained_delta.min():+.6f},{retained_delta.max():+.6f}]`。全356开发local ARI差：均值`{all_delta.mean():+.6f}`、范围`[{all_delta.min():+.6f},{all_delta.max():+.6f}]`。

每个来源只有一个随机对照，以上是描述性配对，不提供p值、置信区间或独立同分布重复。两支的“剔除患者”人群不同，其剔除集指标在表中并列但不当作同一测试集上的因果效应。逐来源、逐集合和逐状态的完整值见`results/v16_2h_source_dependence_v1/evaluation/`。

## 缺失、失败匹配与分母

42槽×20状态全部保留。对齐训练中baseline完全缺失状态记录`{len(absent)}`行（{absent_listing}）；零重叠unmatched记录`{len(unmatched)}`行（{unmatched_listing}）。评价表同时给固定20槽均值、baseline实际非空状态分母、成功匹配条件均值和面积覆盖；评价集中baseline为空的状态记`not_evaluable`，不填1；有baseline面积但无法转移的状态贡献0损失，未在评价集重匹配。

## 边界与停止

旧72患者门只作历史列，未阻断任何H槽，也未回填G的候选结论。未读取新WSI/header/H&E，未做人工评分、UNI、K50、bootstrap、置换、shift、细胞、motif、OS或V16-3/4。`selected_G=null`、Freeze A/B=false、`analysis_authorized=false`。后续方向只能由总窗口基于连续来源依赖证据决定，本任务不自动追加纠偏或稳定性实验。
"""
    handoff=f"""# V16-2H handoff

V16-2H H0–H3自动任务完成：15个既有A/B/C模型的300状态来源组成、60状态/240比较的重现完整分母、21来源剔除和21同人数随机剔除均已交付。严格完成42个新scaler/PCA32和42个seed37/G20主fit；每槽只用保留患者拟合与学习匹配，随后才评价剔除患者及52,896个旧参考位置。

42槽全部状态、训练缺失/失败匹配、五类评价集合、患者内ARI、362 WSI local面积组成和来源—随机配对差均保存。每来源仅一个随机对照，未计算显著性，也未宣称独立验证或病理准确率。科学解释见`reports/V16_2H_SOURCE_DEPENDENCE_REPORT.md`。

资源：CPU顺序执行、单CPU affinity、库线程1、GPU 0；最高原始采样PID CPU `{resources['maximum_recorded_PID_CPU_percent']}`%，有效CPU200违规 `{resources['CPU200_violations']}`、监控错误 `{resources['monitor_errors']}`。保留了`{resources['raw_CPU200_flags']}`条端点量化原始旗标及同配置恢复记录；新WSI/UNI/K50均为0，确认6患者继续完全封存。

独立核验：`logs/v16_2h_source_dependence_v1/verification.json`。

只读复核：

```bash
V16_2H_VERIFY_MODE=readonly bash scripts/run_python.sh < scripts/v16_2h_stdin_bootstrap.py
```

`selected_G=null`、Freeze A/B=false、`analysis_authorized=false`；未进入任何下游阶段。
"""
    for relative,text in (("reports/V16_2H_SOURCE_DEPENDENCE_REPORT.md",report),("reports/V16_2H_HANDOFF.md",handoff)):
        path=c.ROOT/relative;temporary=path.with_name(path.name+f".tmp.{os.getpid()}");temporary.write_text(text,encoding="utf-8");os.replace(temporary,path)
