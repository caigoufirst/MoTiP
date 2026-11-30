"""Independent, read-only verification of V16-2D products.

The verifier intentionally does not import :mod:`diagnostics` or reuse its
aggregation functions.
"""

from __future__ import annotations

import itertools
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import adjusted_rand_score

from . import G_VALUES, MEDOID_SEEDS, RUN_ID, SEEDS, UPSTREAM_RUN_ID
from .common import PidResourceMonitor, process_identity, sha256_file, strict_close, write_json_new


class Checks:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, name: str, ok: Any, detail: Any = None) -> None:
        self.rows.append({"check": name, "ok": bool(ok), "detail": detail})

    @property
    def failures(self) -> list[dict[str, Any]]:
        return [row for row in self.rows if not row["ok"]]


def _descriptor_matrix(inputs: pd.DataFrame, assets: pd.DataFrame) -> np.ndarray:
    paths = assets.set_index("wsi_id").descriptor_path.to_dict()
    cache: dict[str, np.ndarray] = {}
    result = []
    for row in inputs.itertuples(index=False):
        wsi = str(row.wsi_id)
        if wsi not in cache:
            cache[wsi] = np.load(paths[wsi], allow_pickle=False)
        result.append(cache[wsi][int(row.local_id)])
    return np.asarray(result, dtype=np.float64)


def _decompose(x: np.ndarray, w: np.ndarray, patients: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.einsum("i,ij->j", w, x, optimize=False)
    total = np.einsum("i,ij,ij->j", w, x - mean, x - mean, optimize=False)
    between = np.zeros(x.shape[1], dtype=np.float64)
    within = np.zeros(x.shape[1], dtype=np.float64)
    for patient in sorted(set(patients)):
        selected = patients == patient
        q = math.fsum(w[selected])
        patient_mean = np.einsum("i,ij->j", w[selected], x[selected], optimize=False) / q
        between += q * (patient_mean - mean) ** 2
        within += np.einsum("i,ij,ij->j", w[selected], x[selected] - patient_mean, x[selected] - patient_mean, optimize=False)
    return total, between, within


def _permutation_signature(labels: np.ndarray, weights: np.ndarray, patients: np.ndarray, G: int) -> list[tuple[int, int, float, float]]:
    rows = []
    for state in range(G):
        selected = labels == state
        total = math.fsum(weights[selected])
        pids = sorted(set(patients[selected]))
        shares = [math.fsum(weights[selected & (patients == patient)]) / total for patient in pids]
        rows.append((int(selected.sum()), len(pids), max(shares), total))
    return sorted(rows)


def _verify_png_pdf(path: Path) -> bool:
    if path.suffix == ".png":
        return path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    if path.suffix == ".pdf":
        return path.read_bytes()[:5] == b"%PDF-"
    return False


def verify(root: Path) -> dict[str, Any]:
    checks = Checks()
    result = root / "results" / RUN_ID
    logs = root / "logs" / RUN_ID
    manifests = root / "manifests" / RUN_ID
    upstream = root / "results" / UPSTREAM_RUN_ID
    upstream_manifests = root / "manifests" / UPSTREAM_RUN_ID
    figures = root / "figures" / RUN_ID

    registration_path = root / "protocol/registrations/v16_2d_diagnostics_v3.yaml"
    registration = yaml.safe_load(registration_path.read_text(encoding="utf-8"))
    checks.add(
        "registration_locked_before_corrected_verification",
        registration.get("status") == "locked_before_any_diagnostic_result"
        and registration.get("status_scope") == "locked_before_any_v3_corrected_independent_verification_result",
    )
    for relative, expected in registration["locked_code_sha256"].items():
        checks.add(f"diagnostic_code_sha:{relative}", sha256_file(root / relative) == expected)
    for relative, expected in registration["locked_manifests_sha256"].items():
        checks.add(f"registered_manifest_sha:{relative}", sha256_file(root / relative) == expected)
    snapshot = pd.read_csv(root / registration["source_bytes"]["manifest"], sep="\t")
    for row in snapshot.itertuples(index=False):
        checks.add(
            f"source_snapshot_bytes:{row.path}",
            sha256_file(root / row.path) == row.source_sha256 == sha256_file(root / row.snapshot_path) == row.snapshot_sha256,
        )

    input_manifest = pd.read_csv(manifests / "input_manifest.tsv", sep="\t")
    input_matches = []
    for row in input_manifest.itertuples(index=False):
        input_matches.append(sha256_file(Path(row.absolute_path)) == row.sha256)
    checks.add("all_preregistered_frozen_input_SHA_unchanged", all(input_matches), {"files": len(input_matches)})

    inputs = pd.read_parquet(upstream / "global/shared/all_local_cluster_inputs.parquet")
    assets = pd.read_parquet(upstream_manifests / "local_asset_manifest.parquet")
    reference = pd.read_csv(upstream_manifests / "fixed_reference_positions.tsv", sep="\t")
    train = inputs.loc[inputs.role.eq("training")].reset_index(drop=True)
    weights = train.fit_weight.to_numpy(dtype=np.float64)
    patient_ids = train.patient_id.astype(str).to_numpy()
    checks.add("local_key_unique_and_role_rows", len(inputs) == inputs.local_key.nunique() == 1300 and len(train) == 1000 and inputs.role.eq("old_reference").sum() == 300)
    checks.add("role_patient_counts", train.patient_id.nunique() == 20 and reference.patient_id.nunique() == 6 and len(assets) == 26)
    checks.add("reference_has_no_fit_weight", inputs.loc[inputs.role.eq("old_reference"), "fit_weight"].eq(0).all())
    for patient in sorted(set(patient_ids)):
        selected = patient_ids == patient
        areas = train.loc[selected, "effective_area_um2"].to_numpy(dtype=float)
        expected = areas / math.fsum(areas) / 20
        checks.add(f"patient_area_weight_denominator:{patient}", strict_close(weights[selected], expected))

    support = pd.read_csv(result / "support_state_detail_all35.tsv", sep="\t")
    support_runs = pd.read_csv(result / "support_failure_summary_all35.tsv", sep="\t")
    combos = pd.read_csv(
        result / "support_failure_combinations_all35.tsv",
        sep="\t",
        keep_default_na=False,
    )
    contributions = pd.read_csv(result / "support_patient_contributions_all35.tsv", sep="\t")
    checks.add("support_all_35_row_counts", len(support_runs) == 35 and len(support) == 1625 and len(combos) == 35 * 8)
    checks.add("support_contribution_complete_patient_cross_product", len(contributions) == 1625 * 20)
    for G, seed in itertools.product(G_VALUES, SEEDS):
        labels = np.load(upstream / f"global/G{G:03d}/seed{seed:03d}/training_labels.int32.npy", allow_pickle=False)
        out = support.loc[support.G.eq(G) & support.seed.eq(seed)].sort_values("global_state_id")
        recomputed = []
        for state in range(G):
            selected = labels == state
            total = math.fsum(weights[selected])
            pids = sorted(set(patient_ids[selected]))
            max_share = max(math.fsum(weights[selected & (patient_ids == patient)]) / total for patient in pids)
            recomputed.append((int(selected.sum()), len(pids), total, max_share, int(selected.sum()) >= 10 and len(pids) >= 4 and max_share <= 0.35))
        expected = np.asarray(recomputed, dtype=object)
        ok = (
            np.array_equal(out.distinct_local_clusters.to_numpy(), expected[:, 0].astype(int))
            and np.array_equal(out.distinct_patients.to_numpy(), expected[:, 1].astype(int))
            and strict_close(out.patient_balanced_training_area_weight, expected[:, 2].astype(float))
            and strict_close(out.max_single_patient_contribution, expected[:, 3].astype(float))
            and np.array_equal(out.supported.to_numpy(dtype=bool), expected[:, 4].astype(bool))
        )
        checks.add(f"support_recomputed:G{G}:seed{seed}", ok)
        combo = combos.loc[combos.G.eq(G) & combos.seed.eq(seed)]
        expected_combinations = {
            "none",
            "local_clusters_lt_10",
            "patients_lt_4",
            "max_patient_contribution_gt_0p35",
            "local_clusters_lt_10|patients_lt_4",
            "local_clusters_lt_10|max_patient_contribution_gt_0p35",
            "patients_lt_4|max_patient_contribution_gt_0p35",
            "local_clusters_lt_10|patients_lt_4|max_patient_contribution_gt_0p35",
        }
        checks.add(
            f"exclusive_support_combinations_sum:G{G}:seed{seed}",
            int(combo.state_count.sum()) == G
            and strict_close(combo.state_fraction.sum(), 1.0)
            and set(combo.failure_combination) == expected_combinations,
        )
        group = contributions.loc[contributions.G.eq(G) & contributions.seed.eq(seed)]
        checks.add(
            f"patient_contribution_denominators:G{G}:seed{seed}",
            group.groupby("global_state_id").within_state_patient_contribution.sum().pipe(lambda values: strict_close(values, np.ones(G))),
        )
        permutation = (G - 1 - labels).astype(np.int32)
        checks.add(
            f"support_label_permutation_invariant:G{G}:seed{seed}",
            all(
                np.allclose(left[:3], right[:3], rtol=1e-12, atol=1e-12) and left[3] == right[3]
                for left, right in zip(
                    _permutation_signature(labels, weights, patient_ids, G),
                    _permutation_signature(permutation, weights, patient_ids, G),
                )
            ),
        )

    descriptors = _descriptor_matrix(inputs, assets)
    training_mask = inputs.role.eq("training").to_numpy()
    raw = descriptors[training_mask]
    mean = np.load(upstream / "global/shared/scaler_mean.float64.npy", allow_pickle=False)
    std = np.load(upstream / "global/shared/scaler_std.float64.npy", allow_pickle=False)
    basis = np.load(upstream / "global/shared/pca_basis_32x3072.float64.npy", allow_pickle=False)
    saved_scores = np.load(upstream / "global/shared/training_scores_1000x32.float64.npy", allow_pickle=False)
    scaled = (raw - mean) / std
    scores = scaled @ basis.T
    checks.add("frozen_PCA32_projection_replayed", strict_close(scores, saved_scores))
    dimension = pd.read_csv(result / "variance_by_dimension.tsv", sep="\t")
    block = pd.read_csv(result / "variance_by_block.tsv", sep="\t")
    pc = pd.read_csv(result / "frozen_pca32_variance.tsv", sep="\t")
    checks.add("reported_dimension_T_equals_B_plus_W", np.allclose(dimension["T"], dimension.B + dimension.W, rtol=1e-12, atol=1e-12))
    checks.add("reported_block_T_equals_B_plus_W", np.allclose(block["T"], block.B + block.W, rtol=1e-12, atol=1e-12))
    checks.add("reported_PC_T_equals_B_plus_W", np.allclose(pc["T"], pc.B + pc.W, rtol=1e-12, atol=1e-12))
    for name, matrix in (("raw_descriptor", raw), ("frozen_scaler_transformed", scaled)):
        total, between, within = _decompose(matrix, weights, patient_ids)
        saved = dimension.loc[dimension.representation.eq(name)].sort_values("global_dimension_index")
        checks.add(f"variance_dimension_recomputed:{name}", strict_close(total, saved["T"].to_numpy()) and strict_close(between, saved.B) and strict_close(within, saved.W))
        for block_name, selection in (("mean", slice(0, 1536)), ("population_std", slice(1536, 3072)), ("all_3072", slice(0, 3072))):
            row = block.loc[block.representation.eq(name) & block.block.eq(block_name)].iloc[0]
            checks.add(
                f"variance_block_sum_before_ratio:{name}:{block_name}",
                strict_close(row["T"], math.fsum(total[selection]))
                and strict_close(row["B"], math.fsum(between[selection]))
                and strict_close(row["W"], math.fsum(within[selection])),
            )
    score_total, score_between, score_within = _decompose(scores, weights, patient_ids)
    checks.add(
        "PCA_between_within_recomputed",
        strict_close(score_total, pc["T"])
        and strict_close(score_between, pc["B"])
        and strict_close(score_within, pc["W"]),
    )
    mean_score = scaled[:, :1536] @ basis[:, :1536].T
    std_score = scaled[:, 1536:] @ basis[:, 1536:].T
    checks.add("projected_score_exact_mean_plus_std_blocks", strict_close(scores, mean_score + std_score))
    for prefix in ("T", "B", "W"):
        lhs = pc[prefix].to_numpy(dtype=float)
        rhs = pc[f"{prefix}_mean_block_score"] + pc[f"{prefix}_std_block_score"] + pc[f"{prefix}_two_covariance_cross_term"]
        checks.add(f"projection_covariance_identity:{prefix}", strict_close(lhs, rhs))

    overall_ari = pd.read_csv(result / "reference_pairwise_ari_recomputed.tsv", sep="\t")
    patient_ari = pd.read_csv(result / "reference_pairwise_ari_by_patient.tsv", sep="\t")
    checks.add("ARI_table_sizes", len(overall_ari) == 70 and len(patient_ari) == 420)
    checks.add("all_ARI_match_original", overall_ari.matches_original_rtol_atol_1e_12.all())
    for G in G_VALUES:
        left_seed, right_seed = SEEDS[0], SEEDS[-1]
        # Reconstruct labels at the 1300-local-row level; ARI invariance is purely label-based.
        left_map = pd.read_parquet(upstream / f"global/G{G:03d}/seed{left_seed:03d}/local_to_global.parquet")
        right_map = pd.read_parquet(upstream / f"global/G{G:03d}/seed{right_seed:03d}/local_to_global.parquet")
        lookup_left = left_map.set_index(["patient_id", "wsi_id", "local_dictionary_version", "local_id"]).global_state_id
        lookup_right = right_map.set_index(["patient_id", "wsi_id", "local_dictionary_version", "local_id"]).global_state_id
        index = pd.MultiIndex.from_frame(reference[["patient_id", "wsi_id", "local_dictionary_version", "local_id"]])
        y_left = lookup_left.reindex(index).to_numpy(dtype=int)
        y_right = lookup_right.reindex(index).to_numpy(dtype=int)
        original_value = adjusted_rand_score(y_left, y_right)
        permuted_left = (y_left + 1) % G
        permuted_right = G - 1 - y_right
        permuted_value = adjusted_rand_score(permuted_left, permuted_right)
        checks.add(f"ARI_label_permutation_invariant:G{G}", strict_close(original_value, permuted_value))
        before = np.sort(np.bincount(y_left * G + y_right, minlength=G * G))
        after = np.sort(np.bincount(permuted_left * G + permuted_right, minlength=G * G))
        checks.add(f"contingency_label_permutation_invariant:G{G}", np.array_equal(before, after))

    contingency_pairs = pd.read_csv(result / "medoid_seed_contingency_pair_summary.tsv", sep="\t")
    contingency_cells = pd.read_csv(result / "medoid_seed_contingency_cells.tsv", sep="\t")
    checks.add("medoid_contingencies_all_28", len(contingency_pairs) == 28)
    for row in contingency_pairs.itertuples(index=False):
        selected = contingency_cells.loc[
            contingency_cells.G.eq(row.G)
            & contingency_cells.medoid_seed.eq(row.medoid_seed)
            & contingency_cells.other_seed.eq(row.other_seed)
        ]
        checks.add(
            f"contingency_coverage:G{row.G}:seed{row.other_seed}",
            int(selected.intersection_positions.sum()) == 52896
            and strict_close(selected.intersection_patient_balanced_reference_weight.sum(), 1.0)
            and row.contingency_coverage_positions == 52896
            and strict_close(row.contingency_coverage_patient_balanced_weight, 1.0),
        )

    source_adjudication = json.loads((root / "provenance" / RUN_ID / "source_history_adjudication.json").read_text(encoding="utf-8"))
    source_corpus_check = json.loads((result / "source_history/source_search_corpus_verification.json").read_text(encoding="utf-8"))
    checks.add("source_history_exact_five_items", len(source_adjudication.get("items", [])) == 5)
    checks.add("source_search_corpus_SHA_verified_before_search", all(item["matched"] for item in source_corpus_check))
    checks.add("source_search_did_not_expand_scope", source_adjudication.get("search_scope_expanded_after_registration") is False)
    for item in source_adjudication.get("items", []):
        recovered = item.get("recovered_path")
        if recovered:
            ok = sha256_file(root / recovered) == item["historical_sha256"]
        else:
            ok = "unrecovered" in item["final_status"] and bool(item.get("evidence_paths"))
        checks.add(f"source_recovery_evidence:{item['registration']}:{item['path']}", ok)
        checks.add(f"historical_SHA_preserved:{item['registration']}:{item['path']}", item.get("historical_sha_overwritten") is False)

    figure_manifest = pd.read_csv(figures / "figure_manifest.tsv", sep="\t")
    checks.add("figure_manifest_expected_count", len(figure_manifest) == 11)
    for row in figure_manifest.itertuples(index=False):
        png = root / row.png
        pdf = root / row.pdf
        data_paths = [result / value for value in str(row.data_tables).split("|")]
        observed_data = "|".join(sha256_file(path) for path in data_paths)
        checks.add(
            f"figure_bytes_and_data_SHA:{row.figure_id}",
            sha256_file(png) == row.png_sha256
            and sha256_file(pdf) == row.pdf_sha256
            and observed_data == row.data_sha256
            and _verify_png_pdf(png)
            and _verify_png_pdf(pdf),
        )

    for name in (
        "V16_2D_DIAGNOSTIC_REPORT.md",
        "V16_2D_SOURCE_HISTORY_REPORT.md",
        "V16_2D_NEXT_REVISION_DRAFT.md",
        "V16_2D_HANDOFF.md",
    ):
        checks.add(f"report_exists_nonempty:{name}", (root / "reports" / name).stat().st_size > 0)
    run_summary = json.loads((result / "run_summary.json").read_text(encoding="utf-8"))
    boundaries = run_summary["scientific_boundaries"]
    forbidden = run_summary["forbidden_operation_counts"]
    checks.add("run_summary_boundaries_preserved", boundaries["selected_G"] is None and boundaries["eligible_G"] == [] and boundaries["selected_candidates"] == [] and boundaries["analysis_authorized"] is False and boundaries["freeze_a_reached"] is False and boundaries["freeze_b_reached"] is False and boundaries["V16_3_authorized"] is False)
    checks.add("forbidden_operation_counts_zero", all(value == 0 for value in forbidden.values()))
    checks.add("no_GPU_resources", all(not json.loads(path.read_text(encoding="utf-8"))["gpu_used"] for path in logs.glob("resource_*.json") if path.name != "resource_independent_verification.json"))
    checks.add("upstream_negative_result_unchanged", json.loads((upstream / "run_summary.json").read_text(encoding="utf-8"))["evaluation"]["eligible_G"] == [])
    return {
        "schema_version": "contextmotifsurv.v16.v16_2d.independent_verification.1.0.0",
        "run_id": RUN_ID,
        "status": "passed" if not checks.failures else "failed",
        "check_count": len(checks.rows),
        "failed_count": len(checks.failures),
        "checks": checks.rows,
    }


def main(root: Path, full_affinity_before_limit: list[int]) -> dict[str, Any]:
    identity = process_identity()
    tokens = [token.decode("utf-8", errors="replace") for token in Path(f"/proc/{os.getpid()}/cmdline").read_bytes().split(b"\0") if token]
    if identity["comm"] != "python" or tokens != ["python"]:
        raise RuntimeError(f"independent verifier raw process identity is not exactly python: {identity}, {tokens}")
    with PidResourceMonitor(period_seconds=0.5) as monitor:
        receipt = verify(root)
    resource = monitor.receipt(full_affinity_before_limit)
    resource.update({"phase": "independent_verification", "process_identity": {**identity, "raw_cmdline_nonempty_tokens": tokens}})
    write_json_new(root / "logs" / RUN_ID / "resource_independent_verification.json", resource)
    receipt["resource"] = {
        "pid": resource["pid"],
        "comm": identity["comm"],
        "raw_cmdline_nonempty_tokens": tokens,
        "affinity": resource["active_affinity"],
        "peak_cpu_percent": resource["peak_cpu_percent"],
        "cpu200_violation_count": resource["cpu200_violation_count"],
        "gpu_used": False,
    }
    if resource["cpu200_violation_count"]:
        receipt["checks"].append({"check": "verification_CPU200", "ok": False, "detail": resource["peak_cpu_percent"]})
        receipt["check_count"] += 1
        receipt["failed_count"] += 1
        receipt["status"] = "failed"
    write_json_new(root / "logs" / RUN_ID / "independent_verification.json", receipt)
    return receipt
