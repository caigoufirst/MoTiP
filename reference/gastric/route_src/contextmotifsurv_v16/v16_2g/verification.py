"""Targeted independent recomputation of V16-2G scientific products."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from contextmotifsurv_v16.v16_1_single_patch import engineering as base
from contextmotifsurv_v16.v16_2g import common as c


def verify_products() -> dict[str,Any]:
    checks=[]
    def check(name:str,passed:bool,observed:Any=None)->None:
        checks.append({"name":name,"passed":bool(passed),"observed":c.json_ready(observed)})
    registration=c.load_yaml(c.REGISTRATION);rows=pd.read_parquet(c.SOURCE_RESULT/"inputs/local_cluster_rows.parquet")
    matrix=np.load(c.SOURCE_RESULT/"inputs/descriptors_18100x3072.float64.npy",mmap_mode="r",allow_pickle=False)
    shared_rows=pd.read_parquet(c.SOURCE_RESULT/"shared/local_cluster_inputs.parquet");weights=shared_rows.fit_weight.to_numpy(float)[:c.TRAINING_ROWS]
    check("registration_locked_before_new_models",registration.get("status")=="locked_before_new_PCA_or_global_fit")
    check("configuration_identity",c.sha256_file(c.CONFIG)==registration.get("configuration_sha256"))
    check("registered_code_identity",c.code_hashes()==registration.get("code_sha256"))
    check("source_matrix_shape",matrix.shape==(18100,3072),list(matrix.shape))
    check("source_row_identity",len(rows)==18100 and not rows.local_key.duplicated().any())
    check("training_17800_reference_300",int((rows.role=="training").sum())==17800 and int((rows.role=="old_reference").sum())==300)
    check("patient_weights_sum_one",math.isclose(math.fsum(weights),1,rel_tol=0,abs_tol=5e-15))
    patient_sums=pd.DataFrame({"patient_id":rows.iloc[:17800].patient_id,"weight":weights}).groupby("patient_id").weight.sum()
    check("each_patient_weight_1_over_356",float(np.max(np.abs(patient_sums.to_numpy()-1/356)))<5e-15)
    confirmation=pd.read_csv(c.MANIFEST/"confirmation_seal.tsv",sep="\t")
    check("confirmation_six_fully_sealed",len(confirmation)==6 and set(confirmation.seal_status)=={"fully_sealed"})
    check("confirmation_zero_access",int(confirmation.V16_2G_header_reads.sum()+confirmation.V16_2G_pixel_reads.sum())==0)
    check("confirmation_disjoint",not(set(confirmation.patient_id.astype(str))&set(rows.patient_id.astype(str))))
    tasks=pd.read_csv(c.MANIFEST/"fixed_15_model_tasks.tsv",sep="\t")
    check("fixed_15_model_tasks",len(tasks)==15 and int((tasks.task_status=="reused_read_only_complete").sum())==5 and int((tasks.task_status=="planned_new_fit").sum())==10)

    source_mean=np.load(c.SOURCE_RESULT/"shared/scaler_mean.float64.npy",allow_pickle=False)
    source_std=np.load(c.SOURCE_RESULT/"shared/scaler_std.float64.npy",allow_pickle=False)
    for arm in c.NEW_ARMS:
        begin,end=c.ARM_SLICES[arm];training=np.asarray(matrix[:17800,begin:end])
        mean=np.zeros(end-begin);variance=np.zeros(end-begin)
        for start in range(0,17800,256):
            stop=min(start+256,17800);mean+=np.einsum("i,ij->j",weights[start:stop],training[start:stop],optimize=False)
        for start in range(0,17800,128):
            stop=min(start+128,17800);delta=training[start:stop]-mean
            variance+=np.einsum("i,ij,ij->j",weights[start:stop],delta,delta,optimize=False)
        std=np.sqrt(variance);std[std==0]=1
        stored_mean=np.load(c.shared_dir(arm)/"scaler_mean.float64.npy",allow_pickle=False)
        stored_std=np.load(c.shared_dir(arm)/"scaler_std.float64.npy",allow_pickle=False)
        basis=np.load(c.shared_dir(arm)/"pca_basis_32.float64.npy",allow_pickle=False)
        scores=np.load(c.shared_dir(arm)/"all_scores_18100x32.float64.npy",mmap_mode="r",allow_pickle=False)
        check(f"{arm}_scaler_mean_is_F_slice",np.array_equal(stored_mean,source_mean[begin:end]))
        check(f"{arm}_scaler_std_is_F_slice",np.array_equal(stored_std,source_std[begin:end]))
        check(f"{arm}_scaler_mean_recomputed",np.allclose(stored_mean,mean,rtol=1e-12,atol=1e-12),float(np.max(np.abs(stored_mean-mean))))
        check(f"{arm}_scaler_std_recomputed",np.allclose(stored_std,std,rtol=1e-12,atol=1e-12),float(np.max(np.abs(stored_std-std))))
        check(f"{arm}_basis_shape_orthonormal",basis.shape==(32,1536) and float(np.max(np.abs(basis@basis.T-np.eye(32))))<1e-10)
        residual=0.0
        for start in range(0,18100,256):
            stop=min(start+256,18100);expected=((np.asarray(matrix[start:stop,begin:end])-stored_mean)/stored_std)@basis.T
            residual=max(residual,float(np.max(np.abs(expected-scores[start:stop]))))
        check(f"{arm}_all_scores_recomputed",residual<1e-10,residual)
        summary=c.load_json(c.shared_dir(arm)/"shared_summary.json")
        check(f"{arm}_weighted_full_SVD_rank",summary.get("weighted_full_SVD") is True and int(summary.get("rank",0))>=32)
    check("exactly_two_new_PCA_products",len(list((c.RESULT/"arms").glob("*/shared/shared_summary.json")))==2)
    check("exactly_ten_new_model_products",len(list((c.RESULT/"arms").glob("*/fits/seed*/run_summary.json")))==10)

    model_labels={};support_flags={};reference=pd.read_csv(c.REFERENCE_POSITIONS_PATH,sep="\t");reference_labels={}
    for arm in c.ARMS:
        model_labels[arm]={};support_flags[arm]={};reference_labels[arm]={}
        scores=np.load(c.shared_dir(arm)/"all_scores_18100x32.float64.npy",mmap_mode="r",allow_pickle=False)
        for seed in c.SEEDS:
            path=c.model_dir(arm,seed);summary=c.load_json(path/"run_summary.json");centers=np.load(path/"global_centers_PCA32.float64.npy",allow_pickle=False)
            computed,distances=base.nearest_centers(np.asarray(scores),centers);local=pd.read_parquet(path/"local_to_global.parquet")
            check(f"{arm}_seed{seed}_nearest_assignments",np.array_equal(computed,local.global_state_id.to_numpy(np.int32)))
            check(f"{arm}_seed{seed}_all_states_nonempty",np.count_nonzero(np.bincount(computed[:17800],minlength=20))==20)
            support=_support_recompute(rows.iloc[:17800],computed[:17800],weights);stored=pd.read_csv(path/"training_state_support.tsv",sep="\t")
            check(f"{arm}_seed{seed}_support_patient_counts",np.array_equal(support.distinct_patients.to_numpy(int),stored.distinct_patients.to_numpy(int)))
            check(f"{arm}_seed{seed}_support_flags",np.array_equal(support.supported.to_numpy(bool),c.boolean_series(stored.supported).to_numpy()))
            supported=support.supported.to_numpy(bool);fraction=float(np.mean(supported));coverage=math.fsum(weights[supported[computed[:17800]]]);gate=fraction>=.8 and coverage>=.9
            check(f"{arm}_seed{seed}_support_fraction",abs(fraction-float(summary["support_qualified_state_fraction"]))<1e-12)
            check(f"{arm}_seed{seed}_support_area",abs(coverage-float(summary["supported_patient_balanced_training_area"]))<1e-12)
            check(f"{arm}_seed{seed}_support_gate",gate==bool(summary["support_gate_passed"]));support_flags[arm][seed]=gate;model_labels[arm][seed]=computed[:17800]
            ref=local.loc[local.role.eq("old_reference"),["patient_id","wsi_id","local_dictionary_version","local_id","global_state_id"]]
            joined=reference.merge(ref,on=["patient_id","wsi_id","local_dictionary_version","local_id"],how="left",validate="many_to_one",sort=False)
            check(f"{arm}_seed{seed}_fixed_reference_join",not joined.global_state_id.isna().any())
            reference_labels[arm][seed]=joined.global_state_id.to_numpy(np.int32)

    from sklearn.metrics import adjusted_rand_score
    evaluation=pd.read_csv(c.RESULT/"evaluation/arm_evaluation.tsv",sep="\t").set_index("arm");metric_recomputed={}
    ref_patients=reference.patient_id.astype(str).to_numpy();ref_weights=np.zeros(len(reference))
    for patient in reference.patient_id.astype(str).drop_duplicates():
        selected=ref_patients==patient;areas=reference.loc[selected,"effective_valid_tissue_area_um2"].to_numpy(float);ref_weights[selected]=(1/6)*areas/math.fsum(areas)
    for arm in c.ARMS:
        means={seed:[] for seed in c.SEEDS};aris=[]
        for index,left in enumerate(c.SEEDS):
            for right in c.SEEDS[index+1:]:
                value=float(adjusted_rand_score(reference_labels[arm][left],reference_labels[arm][right]));aris.append(value);means[left].append(value);means[right].append(value)
        medoid=min(c.SEEDS,key=lambda seed:(-math.fsum(means[seed])/4,seed));support=_support_recompute(rows.iloc[:17800],model_labels[arm][medoid],weights);supported=support.supported.to_numpy(bool)
        arm_scores=np.load(c.shared_dir(arm)/"all_scores_18100x32.float64.npy",mmap_mode="r",allow_pickle=False)
        c_ref=math.fsum(ref_weights[supported[reference_labels[arm][medoid]]])
        silhouette=_silhouette_independent(np.asarray(arm_scores[:17800]),model_labels[arm][medoid],weights)
        mean_ari=math.fsum(aris)/10;minimum=min(aris);score=.5*mean_ari+.3*(silhouette+1)/2+.2*c_ref
        stored=evaluation.loc[arm]
        check(f"{arm}_ten_reference_ARIs",len(aris)==10)
        check(f"{arm}_medoid_recomputed",medoid==int(stored.medoid_seed),medoid)
        check(f"{arm}_mean_ARI_recomputed",abs(mean_ari-float(stored.A_seed_mean_pairwise_ARI))<1e-12)
        check(f"{arm}_minimum_ARI_recomputed",abs(minimum-float(stored.minimum_pairwise_ARI))<1e-12)
        check(f"{arm}_silhouette_recomputed",abs(silhouette-float(stored.silhouette))<1e-11,silhouette)
        check(f"{arm}_C_ref_recomputed",abs(c_ref-float(stored.C_ref))<1e-12)
        check(f"{arm}_Score_pre_recomputed",abs(score-float(stored.Score_pre))<1e-11)
        expected=[]
        if not all(support_flags[arm].values()):expected.append("not_all_five_runs_pass_support")
        if mean_ari<.8:expected.append("mean_pairwise_ARI_below_0p8")
        if minimum<.6:expected.append("minimum_pairwise_ARI_below_0p6")
        check(f"{arm}_unchanged_eligibility_rules","|".join(expected)==str(stored.failure_reasons) and bool(stored.eligible)==(not expected))
        metric_recomputed[arm]={"medoid_seed":medoid,"A_seed_mean_pairwise_ARI":mean_ari,"minimum_pairwise_ARI":minimum,"silhouette":silhouette,"C_ref":c_ref,"Score_pre":score}

    state_support=pd.read_csv(c.RESULT/"evaluation/all_model_state_support.tsv",sep="\t",keep_default_na=False)
    check("all_300_model_states_retained",len(state_support)==300)
    check("all_state_failure_reasons_explicit","state_support_failure_reasons" in state_support and not state_support.state_support_failure_reasons.isna().any())
    low=state_support.loc[state_support.distinct_patients<72]
    check("low_coverage_states_retained",len(low)>0 and bool((low.patient_support_pass==False).all()),len(low))
    check("low_coverage_not_relabelled_single_patient",not state_support.state_support_failure_reasons.astype(str).str.contains("single_patient_state").any())

    recurrence=pd.read_csv(c.RESULT/"recurrence/pair_summary.tsv",sep="\t")
    matched=pd.read_parquet(c.RESULT/"recurrence/matched_state_metrics_and_patient_sets.parquet")
    long=pd.read_parquet(c.RESULT/"recurrence/all_overlap_matrices_long.parquet")
    check("recurrence_30_seed_pairs",len(recurrence)==30 and len(matched)==600 and len(long)==12000)
    recurrence_failures=[]
    for item in recurrence.itertuples(index=False):
        left=model_labels[item.arm][int(item.seed_left)];right=model_labels[item.arm][int(item.seed_right)]
        area=np.zeros((20,20));counts=np.zeros((20,20),dtype=np.int64);np.add.at(area,(left,right),weights);np.add.at(counts,(left,right),1)
        stored=np.load(c.ROOT/item.matrix_path)
        if not np.allclose(area,stored["patient_balanced_area_overlap"],rtol=0,atol=1e-15) or not np.array_equal(counts,stored["local_count_overlap"]):recurrence_failures.append(f"{item.arm}:{item.seed_left}:{item.seed_right}:matrix")
        expected_rows,expected_columns,expected_total=_alignment_independent(area)
        group=matched.loc[(matched.arm==item.arm)&(matched.seed_left==item.seed_left)&(matched.seed_right==item.seed_right)].sort_values("left_state")
        if not np.array_equal(group.left_state.to_numpy(int),expected_rows) or not np.array_equal(group.matched_right_state.fillna(-1).to_numpy(int),np.where(area[expected_rows,expected_columns]>0,expected_columns,-1)):recurrence_failures.append(f"{item.arm}:{item.seed_left}:{item.seed_right}:match")
        if abs(expected_total-float(item.optimal_total_overlap))>1e-15:recurrence_failures.append(f"{item.arm}:{item.seed_left}:{item.seed_right}:total")
    check("all_recurrence_matrices_and_matches_recomputed",not recurrence_failures,recurrence_failures[:10])
    rng=np.random.RandomState(4);synthetic_left=np.repeat(np.arange(20),5);synthetic_right=synthetic_left.copy();rng.shuffle(synthetic_right);synthetic_w=np.linspace(1,2,len(synthetic_left));synthetic_w/=synthetic_w.sum()
    area=np.zeros((20,20));np.add.at(area,(synthetic_left,synthetic_right),synthetic_w);_,_,total1=_alignment_independent(area);permutation=rng.permutation(20);area2=np.zeros((20,20));np.add.at(area2,(synthetic_left,permutation[synthetic_right]),synthetic_w);_,_,total2=_alignment_independent(area2)
    check("alignment_label_permutation_invariant",abs(total1-total2)<1e-15,(total1,total2))
    medoid_recurrence=pd.read_csv(c.RESULT/"recurrence/medoid_state_recurrence.tsv",sep="\t")
    check("all_60_medoid_states_retained",len(medoid_recurrence)==60 and bool((medoid_recurrence.groupby("arm").size()==20).all()))
    check("below72_medoid_states_explicit",bool((medoid_recurrence.medoid_below_72_patients==(medoid_recurrence.medoid_distinct_patients<72)).all()))

    mapping_manifest=pd.read_csv(c.MANIFEST/"local_mapping_manifest_15_models.tsv",sep="\t");composition=pd.read_parquet(c.RESULT/"composition/all_WSI_local_area_composition.parquet")
    check("15_models_each_map_362_WSI",len(mapping_manifest)==15 and bool((mapping_manifest.WSI==362).all()) and bool((mapping_manifest.local_rows==18100).all()))
    check("composition_full_denominator",len(composition)==15*362*20 and bool((composition.groupby(["arm","seed","wsi_id"]).size()==20).all()))
    check("composition_fractions_sum_one",float((composition.groupby(["arm","seed","wsi_id"]).actual_local_area_fraction.sum()-1).abs().max())<1e-10)
    check("no_repeated_full_patch_tables",not any("patch" in path.name.lower() for path in c.RESULT.rglob("*.parquet")))
    spatial=pd.read_csv(c.MANIFEST/"fixed6_spatial_comparison_manifest.tsv",sep="\t")
    check("fixed_six_spatial_only",len(spatial)==6 and set(spatial.wsi_id.astype(str))==set(pd.read_csv(c.DISPLAY_WSI_PATH,sep="\t").wsi_id.astype(str)))
    check("six_spatial_figures_exist",all((c.ROOT/path).is_file() and (c.ROOT/path).stat().st_size>0 for path in spatial.figure_path))
    check("spatial_zero_new_HE_reads",int(spatial.new_HE_pixel_reads.sum())==0)

    variance=pd.read_csv(c.RESULT/"diagnostics/arm_between_within_variance.tsv",sep="\t")
    identity=variance.loc[variance.space.ne("PCA32_explained_variance")]
    check("variance_all_arms_spaces",len(variance)==12 and set(variance.arm)==set(c.ARMS))
    check("variance_T_equals_B_plus_W",float(identity.T_minus_B_plus_W.abs().max())<1e-8)
    check("arm_specific_explained_variance_labelled",bool(variance.loc[variance.space.eq("PCA32_explained_variance"),"variance_denominator_note"].str.contains("arm_specific").all()))

    run=c.load_json(c.RESULT/"run_summary.json");resource_files=sorted(c.LOG.glob("resource_*_attempt*.json"));resources=[c.load_json(path) for path in resource_files]
    check("resource_records_present",len(resource_files)>=16,len(resource_files))
    check("resource_no_monitor_errors",all(not item.get("resource",{}).get("monitor_errors") for item in resources))
    check("resource_no_CPU200_violations",all(not item.get("resource",{}).get("cpu200_violations") for item in resources))
    check("GPU_never_used",all(item.get("gpu_uuid") is None for item in resources))
    check("manual_review_not_required",run.get("manual_review_status")=="not_required_by_user")
    check("std_only_not_promoted",run.get("std_only_role")=="dispersion_diagnostic_not_automatic_Core_replacement")
    check("selected_G_null",run.get("formal_selected_G") is None)
    check("downstream_unauthorized",run.get("analysis_authorized") is False and run.get("V16_3_authorized") is False)
    failures=[item for item in checks if not item["passed"]]
    return {"schema_version":"contextmotifsurv.v16.V16_2G.verification.1.0.0","run_id":c.RUN_ID,
        "mode":"targeted_independent_product_recompute","status":"passed" if not failures else "failed",
        "check_count":len(checks),"failed_count":len(failures),"checks":checks,"failed_checks":failures,
        "independent_recomputed_arm_metrics":metric_recomputed,"verified_recurrence_pairs":len(recurrence),
        "verified_model_state_rows":len(state_support),"verified_composition_rows":len(composition)}


def _support_recompute(frame:pd.DataFrame,labels:np.ndarray,weights:np.ndarray)->pd.DataFrame:
    patients=frame.patient_id.astype(str).to_numpy();unique=frame.patient_id.astype(str).drop_duplicates().tolist();rows=[]
    for state in range(20):
        selected=labels==state;total=math.fsum(weights[selected]);amounts=[math.fsum(weights[selected&(patients==patient)]) for patient in unique]
        local_count=int(selected.sum());patient_count=sum(value>0 for value in amounts);maximum=max(amounts)/total if total else 1
        rows.append({"global_state_id":state,"distinct_local_clusters":local_count,"distinct_patients":patient_count,
            "max_single_patient_contribution":maximum,"supported":local_count>=10 and patient_count>=72 and maximum<=.35})
    return pd.DataFrame(rows)


def _silhouette_independent(scores:np.ndarray,labels:np.ndarray,weights:np.ndarray)->float:
    from scipy.spatial.distance import cdist
    x=np.asarray(scores,float);y=np.asarray(labels,np.int32);w=np.asarray(weights,float);members=[np.flatnonzero(y==state) for state in range(20)];totals=np.asarray([math.fsum(w[index]) for index in members]);values=np.zeros(len(x))
    for start in range(0,len(x),160):
        stop=min(start+160,len(x));distance=cdist(x[start:stop],x);by_state=np.column_stack([distance[:,index]@w[index]/totals[state] for state,index in enumerate(members)])
        for offset,index in enumerate(range(start,stop)):
            state=int(y[index]);denominator=totals[state]-w[index];own=float(np.dot(distance[offset,members[state]],w[members[state]])/denominator) if denominator>0 else 0
            by_state[offset,state]=np.inf;other=float(np.min(by_state[offset]));scale=max(own,other);values[index]=(other-own)/scale if scale else 0
    return math.fsum(w*values)/math.fsum(w)


def _alignment_independent(area:np.ndarray)->tuple[np.ndarray,np.ndarray,float]:
    from scipy.optimize import linear_sum_assignment
    rows,columns=linear_sum_assignment(np.asarray(area,float),maximize=True)
    return rows.astype(int),columns.astype(int),math.fsum(np.asarray(area)[rows,columns])
