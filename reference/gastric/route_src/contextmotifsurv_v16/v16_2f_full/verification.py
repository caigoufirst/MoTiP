"""Independent product-level verification for the fixed V16-2F run."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from contextmotifsurv_v16.v16_1_single_patch import engineering as base
from contextmotifsurv_v16.v16_2f_full import common as c


def verify_products() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, observed: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "observed": c.json_ready(observed)})

    registration = c.load_yaml(c.REGISTRATION)
    assets = pd.read_parquet(c.MANIFEST / "asset_input_manifest.parquet")
    order = pd.read_csv(c.MANIFEST / "development_patient_order_356.tsv", sep="\t")
    reference_roles = pd.read_csv(c.MANIFEST / "reference_patients_6.tsv", sep="\t")
    confirmation = pd.read_csv(c.MANIFEST / "confirmation_patient_seal.tsv", sep="\t")
    rows = pd.read_parquet(c.RESULT / "inputs/local_cluster_rows.parquet")
    matrix = np.load(c.RESULT / "inputs/descriptors_18100x3072.float64.npy", mmap_mode="r", allow_pickle=False)
    check("registration_locked_before_fit", registration.get("status") == "locked_before_full_shared_fit")
    check("configuration_identity", c.sha256_file(c.CONFIG) == registration.get("configuration_sha256"))
    check("code_identity", c.code_hashes() == registration.get("code_sha256"))
    check("asset_denominator_362", len(assets) == 362 and assets.wsi_id.nunique() == 362)
    check("training_role_denominator_356", int((assets.role == "training").sum()) == 356)
    check("reference_role_denominator_6", int((assets.role == "old_reference").sum()) == 6)
    check("development_order_denominator_356", len(order) == 356 and order.patient_id.nunique() == 356)
    check("ordered_development_identity", c.ordered_identity_hash(order.patient_id.astype(str)) == registration.get("development_patient_order_hash"))
    check("reference_role_identity", set(reference_roles.patient_id.astype(str)) == set(assets.loc[assets.role.eq("old_reference"), "patient_id"].astype(str)))
    check("confirmation_six_fully_sealed", len(confirmation) == 6 and set(confirmation.seal_status) == {"fully_sealed"})
    check("confirmation_zero_reads", int(confirmation.V16_2F_header_or_pixel_reads.sum()) == 0)
    check("confirmation_disjoint_all_assets", not (set(confirmation.patient_id.astype(str)) & set(assets.patient_id.astype(str))))
    check("local_rows_17800_plus_300", len(rows) == 18100 and int((rows.role == "training").sum()) == 17800 and int((rows.role == "old_reference").sum()) == 300)
    check("local_keys_unique", not rows.local_key.duplicated().any())
    check("descriptor_matrix_shape", matrix.shape == (18100, 3072), list(matrix.shape))
    finite = all(np.isfinite(matrix[start:start+256]).all() for start in range(0, len(matrix), 256))
    check("descriptor_matrix_finite", finite)

    shared = c.load_json(c.RESULT / "shared/shared_summary.json")
    shared_rows = pd.read_parquet(c.RESULT / "shared/local_cluster_inputs.parquet")
    weights = shared_rows.fit_weight.to_numpy(dtype=np.float64)[:17800]
    training = np.asarray(matrix[:17800], dtype=np.float64)
    patient_sums = pd.DataFrame({"patient_id": shared_rows.iloc[:17800].patient_id, "weight": weights}).groupby("patient_id").weight.sum()
    check("weight_sum_one", math.isclose(math.fsum(weights), 1.0, rel_tol=0.0, abs_tol=5e-15), math.fsum(weights))
    check("all_patient_weights_1_over_356", float(np.max(np.abs(patient_sums.to_numpy() - 1/356))) <= 5e-15)
    check("reference_fit_weights_zero", bool(np.all(shared_rows.fit_weight.to_numpy(dtype=float)[17800:] == 0.0)))
    recomputed_mean = np.zeros(3072, dtype=np.float64)
    for index in range(len(training)):
        recomputed_mean += weights[index] * training[index]
    recomputed_variance = np.zeros(3072, dtype=np.float64)
    for start in range(0, len(training), 128):
        stop = min(start + 128, len(training))
        delta = training[start:stop] - recomputed_mean
        recomputed_variance += np.einsum("i,ij,ij->j", weights[start:stop], delta, delta, optimize=False)
    recomputed_std = np.sqrt(recomputed_variance)
    recomputed_std[recomputed_std == 0.0] = 1.0
    mean = np.load(c.RESULT / "shared/scaler_mean.float64.npy", allow_pickle=False)
    std = np.load(c.RESULT / "shared/scaler_std.float64.npy", allow_pickle=False)
    basis = np.load(c.RESULT / "shared/pca_basis_32x3072.float64.npy", allow_pickle=False)
    scores = np.load(c.RESULT / "shared/all_scores_18100x32.float64.npy", mmap_mode="r", allow_pickle=False)
    check("scaler_mean_independent_recompute", np.allclose(mean, recomputed_mean, rtol=1e-12, atol=1e-12), float(np.max(np.abs(mean-recomputed_mean))))
    check("scaler_std_independent_recompute", np.allclose(std, recomputed_std, rtol=1e-12, atol=1e-12), float(np.max(np.abs(std-recomputed_std))))
    check("PCA32_basis_shape", basis.shape == (32,3072), list(basis.shape))
    check("PCA_basis_orthonormal", float(np.max(np.abs(basis @ basis.T - np.eye(32)))) < 1e-10)
    score_residual = 0.0
    for start in range(0, len(matrix), 256):
        stop = min(start + 256, len(matrix))
        expected = ((np.asarray(matrix[start:stop]) - mean) / std) @ basis.T
        score_residual = max(score_residual, float(np.max(np.abs(expected - scores[start:stop]))))
    check("all_PCA_scores_recomputed", score_residual <= 1e-10, score_residual)
    check("weighted_full_SVD_recorded", shared.get("weighted_full_SVD") is True and shared.get("whitening") is False)
    check("PCA_rank_at_least_32", int(shared.get("rank", 0)) >= 32, shared.get("rank"))

    model_dirs = sorted((c.RESULT / "fits").glob("seed*/run_summary.json"))
    check("exactly_five_new_global_fits", len(model_dirs) == 5, [str(path.parent.name) for path in model_dirs])
    reference = pd.read_csv(c.HISTORICAL_MANIFEST / "fixed_reference_positions.tsv", sep="\t")
    check("fixed_reference_52896", len(reference) == 52896 and reference.patient_id.nunique() == 6)
    reference_assignments: dict[int, np.ndarray] = {}
    support_flags: dict[int, bool] = {}
    all_labels: dict[int, np.ndarray] = {}
    for seed in c.SEEDS:
        path = c.RESULT / f"fits/seed{seed:03d}"
        summary = c.load_json(path / "run_summary.json")
        centers = np.load(path / "global_centers_PCA32.float64.npy", allow_pickle=False)
        stored_labels = np.load(path / "training_labels.int32.npy", allow_pickle=False)
        computed, distances = base.nearest_centers(np.asarray(scores), centers)
        local = pd.read_parquet(path / "local_to_global.parquet")
        check(f"seed{seed}_centers_shape", centers.shape == (20,32), list(centers.shape))
        check(f"seed{seed}_training_assignment_exact", np.array_equal(stored_labels, computed[:17800]))
        check(f"seed{seed}_all_local_assignment_exact", np.array_equal(local.global_state_id.to_numpy(dtype=np.int32), computed))
        check(f"seed{seed}_all_states_nonempty", np.count_nonzero(np.bincount(stored_labels, minlength=20)) == 20)
        support = _support_recompute(shared_rows.iloc[:17800], computed[:17800], weights)
        stored_support = pd.read_csv(path / "training_state_support.tsv", sep="\t")
        check(f"seed{seed}_support_patient_minimum_72", bool((stored_support.required_distinct_patients == 72).all()))
        check(f"seed{seed}_support_flags_recomputed", np.array_equal(support.supported.to_numpy(bool), c.boolean_series(stored_support.supported).to_numpy()))
        supported = support.supported.to_numpy(bool)
        fraction = float(np.mean(supported)); coverage = math.fsum(weights[supported[computed[:17800]]])
        gate = fraction >= .8 and coverage >= .9
        support_flags[seed] = gate
        check(f"seed{seed}_support_fraction_recomputed", abs(fraction - float(summary["support_qualified_state_fraction"])) < 1e-12)
        check(f"seed{seed}_support_area_recomputed", abs(coverage - float(summary["supported_patient_balanced_training_area"])) < 1e-12)
        check(f"seed{seed}_support_gate_recomputed", gate == bool(summary["support_gate_passed"]))
        ref_local = local.loc[local.role.eq("old_reference"), ["patient_id","wsi_id","local_dictionary_version","local_id","global_state_id"]]
        joined = reference.merge(ref_local, on=["patient_id","wsi_id","local_dictionary_version","local_id"], how="left", validate="many_to_one", sort=False)
        check(f"seed{seed}_reference_join_complete", not joined.global_state_id.isna().any())
        reference_assignments[seed] = joined.global_state_id.to_numpy(dtype=np.int32)
        all_labels[seed] = computed

    from sklearn.metrics import adjusted_rand_score
    pair_values = []
    means = {seed: [] for seed in c.SEEDS}
    for left_index, left in enumerate(c.SEEDS):
        for right in c.SEEDS[left_index+1:]:
            value = float(adjusted_rand_score(reference_assignments[left], reference_assignments[right]))
            pair_values.append(value); means[left].append(value); means[right].append(value)
    medoid = min(c.SEEDS, key=lambda seed: (-math.fsum(means[seed])/4.0, seed))
    evaluation = c.load_json(c.RESULT / "evaluation/evaluation_summary.json")
    check("ten_reference_seed_pairs", len(pair_values) == 10)
    check("mean_reference_ARI_recomputed", abs(math.fsum(pair_values)/10 - float(evaluation["A_seed_mean_pairwise_ARI"])) < 1e-12)
    check("minimum_reference_ARI_recomputed", abs(min(pair_values) - float(evaluation["minimum_pairwise_ARI"])) < 1e-12)
    check("actual_medoid_seed_recomputed", medoid == int(evaluation["medoid_seed"]), medoid)
    check("all_five_support_gate_recomputed", all(support_flags.values()) == bool(evaluation["all_five_runs_support_gate"]))
    medoid_support = _support_recompute(shared_rows.iloc[:17800], all_labels[medoid][:17800], weights)
    supported = medoid_support.supported.to_numpy(bool)
    ref_weights = np.zeros(len(reference), dtype=np.float64)
    ref_patients = reference.patient_id.astype(str).to_numpy()
    for patient in reference.patient_id.astype(str).drop_duplicates():
        selected = ref_patients == patient
        areas = reference.loc[selected, "effective_valid_tissue_area_um2"].to_numpy(float)
        ref_weights[selected] = (1/6) * areas / math.fsum(areas)
    c_ref = math.fsum(ref_weights[supported[reference_assignments[medoid]]])
    check("C_ref_recomputed", abs(c_ref - float(evaluation["C_ref"])) < 1e-12, c_ref)
    silhouette = _weighted_silhouette_independent(scores[:17800], all_labels[medoid][:17800], weights)
    check("weighted_silhouette_recomputed", abs(silhouette - float(evaluation["silhouette"])) < 1e-11, silhouette)
    score_pre = .5 * (math.fsum(pair_values)/10) + .3 * (silhouette+1)/2 + .2*c_ref
    check("Score_pre_recomputed", abs(score_pre - float(evaluation["Score_pre"])) < 1e-11, score_pre)
    expected_reasons = []
    if not all(support_flags.values()): expected_reasons.append("not_all_five_runs_pass_support")
    if math.fsum(pair_values)/10 < .8: expected_reasons.append("mean_pairwise_ARI_below_0p8")
    if min(pair_values) < .6: expected_reasons.append("minimum_pairwise_ARI_below_0p6")
    check("eligibility_rules_recomputed", expected_reasons == evaluation["failure_reasons"] and bool(evaluation["eligible_full_development_candidate"]) == (not expected_reasons))

    assignment_manifest = pd.read_csv(c.MANIFEST / "wsi_assignment_manifest.tsv", sep="\t")
    composition = pd.read_csv(c.RESULT / "composition/patient_state_composition.tsv", sep="\t")
    check("all_362_WSI_assignments_listed", len(assignment_manifest) == 362 and int((assignment_manifest.status == "complete_from_existing_cache").sum()) == 362)
    check("all_362_spatial_maps_exist", all((c.ROOT / path).is_file() and (c.ROOT / path).stat().st_size > 0 for path in assignment_manifest.spatial_map_path))
    check("composition_has_20_states_per_WSI", len(composition) == 362*20 and bool((composition.groupby("wsi_id").size() == 20).all()))
    check("composition_area_fractions_sum_one", float((composition.groupby("wsi_id").effective_area_fraction.sum()-1).abs().max()) < 1e-10)
    assignment_rows = 0; assignment_area = 0.0; assignment_failures = []
    local_medoid = pd.read_parquet(c.RESULT / f"fits/seed{medoid:03d}/local_to_global.parquet")
    label_lookup = local_medoid.set_index(["patient_id","wsi_id","local_dictionary_version","local_id"])["global_state_id"]
    source_by_wsi = assets.set_index("wsi_id")
    for item in assignment_manifest.itertuples(index=False):
        output = pd.read_parquet(c.ROOT / item.assignment_path)
        source_row = source_by_wsi.loc[str(item.wsi_id)]
        source = pd.read_parquet(Path(source_row.patch_local_mapping_path), columns=[
            "patient_id","wsi_id","local_dictionary_version","local_id","patch_id","effective_valid_tissue_area_um2"
        ])
        valid = len(output) == len(source) == int(item.valid_patch_rows)
        valid = valid and output.patch_id.astype(str).tolist() == source.patch_id.astype(str).tolist()
        keys = pd.MultiIndex.from_arrays([
            source.patient_id.astype(str), source.wsi_id.astype(str),
            source.local_dictionary_version.astype(str), source.local_id.astype(int),
        ])
        expected = label_lookup.reindex(keys)
        valid = valid and not expected.isna().any() and np.array_equal(
            output.global_state_id.to_numpy(np.int32), expected.to_numpy(np.int32)
        )
        if not valid: assignment_failures.append(str(item.wsi_id))
        assignment_rows += len(output)
        assignment_area += math.fsum(output.effective_valid_tissue_area_um2.to_numpy(float))
    assignment_summary = c.load_json(c.RESULT / "assignments/assignment_summary.json")
    check("all_WSI_patch_assignments_recomputed", not assignment_failures, assignment_failures[:10])
    check("full_patch_denominator_4850284", assignment_rows == 4850284, assignment_rows)
    check("assignment_summary_patch_total", assignment_rows == int(assignment_summary["valid_patch_assignments"]))
    check("assignment_area_total", abs(assignment_area - float(assignment_summary["effective_area_um2"])) <= max(1e-5, assignment_area*1e-12))
    check("browse_index_exists", (c.RESULT / "atlas/index.html").is_file())

    variance_dimensions = pd.read_csv(c.RESULT / "diagnostics/variance_by_dimension.tsv", sep="\t")
    variance_blocks = pd.read_csv(c.RESULT / "diagnostics/variance_by_block.tsv", sep="\t")
    pca_variance = pd.read_csv(c.RESULT / "diagnostics/pca32_variance_decomposition.tsv", sep="\t")
    check("variance_T_equals_B_plus_W_dimensions", float(variance_dimensions.T_minus_B_plus_W.abs().max()) < 1e-9)
    check("variance_T_equals_B_plus_W_blocks", float(variance_blocks.T_minus_B_plus_W.abs().max()) < 1e-8)
    check("variance_T_equals_B_plus_W_PCA", float(pca_variance.T_minus_B_plus_W.abs().max()) < 1e-10)
    check("PCA_mean_std_2Cov_present", all(name in pca_variance for name in ["T_2Cov","B_2Cov","W_2Cov"]))
    learning = pd.read_csv(c.RESULT / "diagnostics/P20_P60_P100_P356_learning_curve.tsv", sep="\t")
    check("learning_curve_exact_P", learning.P.astype(int).tolist() == [20,60,100,356])
    comparison = pd.read_csv(c.RESULT / "diagnostics/P100_vs_P356.tsv", sep="\t")
    check("P100_difference_arithmetic", float((comparison.P356-comparison.P100-comparison.P356_minus_P100).abs().max()) < 1e-12)

    resource_files = sorted(c.LOG.glob("resource_*_attempt*.json"))
    check("resource_records_present", len(resource_files) >= 9, len(resource_files))
    resource_values = [c.load_json(path) for path in resource_files]
    check("resource_monitor_no_errors", all(not value.get("resource",{}).get("monitor_errors") for value in resource_values))
    check("resource_CPU200_no_violations", all(not value.get("resource",{}).get("cpu200_violations") for value in resource_values))
    check("resource_GPU_never_used", all(value.get("gpu_uuid") is None for value in resource_values))
    check("manual_review_not_required", c.load_json(c.RESULT / "run_summary.json").get("manual_review_status") == "not_required_by_user")
    check("formal_selected_G_remains_null", c.load_json(c.RESULT / "run_summary.json").get("formal_selected_G") is None)
    check("downstream_not_authorized", c.load_json(c.RESULT / "run_summary.json").get("analysis_authorized") is False)

    failures = [item for item in checks if not item["passed"]]
    return {
        "schema_version": "contextmotifsurv.v16.V16_2F.independent_verification.1.0.0",
        "run_id": c.RUN_ID, "mode": "independent_product_recompute",
        "status": "passed" if not failures else "failed",
        "check_count": len(checks), "failed_count": len(failures),
        "checks": checks, "failed_checks": failures,
        "independent_recomputed_metrics": {
            "A_seed_mean_pairwise_ARI": math.fsum(pair_values)/10,
            "minimum_pairwise_ARI": min(pair_values), "medoid_seed": medoid,
            "silhouette": silhouette, "C_ref": c_ref, "Score_pre": score_pre,
        },
        "verified_WSI_assignments": len(assignment_manifest),
        "verified_patch_assignments": assignment_rows,
    }


def _support_recompute(frame: pd.DataFrame, labels: np.ndarray, weights: np.ndarray) -> pd.DataFrame:
    patients = frame.patient_id.astype(str).to_numpy()
    unique = frame.patient_id.astype(str).drop_duplicates().tolist()
    output = []
    for state in range(20):
        state_mask = labels == state
        total = math.fsum(weights[state_mask])
        contributions = [math.fsum(weights[state_mask & (patients == patient)]) for patient in unique]
        patient_count = sum(value > 0 for value in contributions)
        maximum = max(contributions) / total if total > 0 else 1.0
        local_count = int(state_mask.sum())
        output.append({
            "global_state_id": state, "distinct_local_clusters": local_count,
            "distinct_patients": patient_count, "required_distinct_patients": 72,
            "max_single_patient_contribution": maximum,
            "supported": local_count >= 10 and patient_count >= 72 and maximum <= .35,
        })
    return pd.DataFrame(output)


def _weighted_silhouette_independent(scores: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> float:
    from scipy.spatial.distance import cdist
    x = np.asarray(scores, dtype=np.float64); y = np.asarray(labels, dtype=np.int32); w = np.asarray(weights, dtype=np.float64)
    state_members = [np.flatnonzero(y == state) for state in range(20)]
    state_weights = np.asarray([math.fsum(w[index]) for index in state_members])
    values = np.zeros(len(x), dtype=np.float64)
    for start in range(0, len(x), 128):
        stop = min(start+128, len(x)); distance = cdist(x[start:stop], x)
        by_state = np.column_stack([
            distance[:, indices] @ w[indices] / state_weights[state]
            for state, indices in enumerate(state_members)
        ])
        for offset, index in enumerate(range(start, stop)):
            own_state = int(y[index]); own_indices = state_members[own_state]
            denominator = state_weights[own_state] - w[index]
            own = float(np.dot(distance[offset, own_indices], w[own_indices]) / denominator) if denominator > 0 else 0.0
            by_state[offset, own_state] = np.inf
            other = float(np.min(by_state[offset]))
            scale = max(own, other)
            values[index] = (other-own)/scale if scale > 0 else 0.0
    return math.fsum(w*values)/math.fsum(w)
