"""Create immutable V16-2D input, definition, search, and source-byte manifests."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shutil
from typing import Any

import pandas as pd

from . import G_VALUES, MEDOID_SEEDS, RUN_ID, SEEDS, UPSTREAM_RUN_ID
from .common import process_identity, sha256_file, write_json_new, write_tsv_new


SESSION_DIRECTORY = Path("/data3/ruiyan/.codex/sessions/2026/09/13")
CURRENT_TASK_SESSION_BASENAME = "rollout-2026-09-13T15-15-18-01a0999e-d4a1-7441-bbc1-2bb877f41d66.jsonl"
SOURCE_SUFFIXES = {".py", ".bak", ".orig", ".tmp", ".patch", ".diff", ".jsonl", ".json", ".log", ".txt", ".yaml", ".yml"}
MAX_SOURCE_CORPUS_FILE_BYTES = 32 * 1024 * 1024


def _add_input(rows: list[dict[str, Any]], root: Path, path: Path, category: str) -> None:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    try:
        relative = resolved.relative_to(root.resolve())
        recorded = str(relative)
    except ValueError:
        recorded = str(resolved)
    rows.append(
        {
            "category": category,
            "path": recorded,
            "absolute_path": str(resolved),
            "size_bytes": resolved.stat().st_size,
            "sha256": sha256_file(resolved),
        }
    )


def _numerical_input_manifest(root: Path) -> pd.DataFrame:
    upstream = root / "results" / UPSTREAM_RUN_ID
    manifest_root = root / "manifests" / UPSTREAM_RUN_ID
    rows: list[dict[str, Any]] = []
    static = [
        (manifest_root / "fixed_20_training_6_reference_wsi.tsv", "role_manifest"),
        (manifest_root / "fixed_reference_positions.tsv", "fixed_reference_positions"),
        (manifest_root / "fixed_spatial_check_wsi.tsv", "fixed_figure_identity_scope"),
        (manifest_root / "local_asset_manifest.parquet", "local_asset_manifest"),
        (upstream / "global/shared/all_local_cluster_inputs.parquet", "shared_local_input_rows"),
        (upstream / "global/shared/scaler_mean.float64.npy", "frozen_scaler"),
        (upstream / "global/shared/scaler_std.float64.npy", "frozen_scaler"),
        (upstream / "global/shared/pca_basis_32x3072.float64.npy", "frozen_PCA32"),
        (upstream / "global/shared/singular_values.float64.npy", "frozen_PCA32"),
        (upstream / "global/shared/training_scores_1000x32.float64.npy", "frozen_PCA32_scores"),
        (upstream / "evaluation/pairwise_reference_ARI.tsv", "original_reference_ARI"),
        (upstream / "evaluation/G_evaluation.tsv", "original_medoid_selection"),
        (upstream / "run_summary.json", "upstream_run_summary"),
        (root / "provenance/controller_review_v16_2_v1/review.json", "controller_review_evidence"),
    ]
    for path, category in static:
        _add_input(rows, root, path, category)
    assets = pd.read_parquet(manifest_root / "local_asset_manifest.parquet")
    for path in assets.descriptor_path:
        _add_input(rows, root, Path(path), "frozen_local_descriptor_3072")
    for G in G_VALUES:
        for seed in SEEDS:
            directory = upstream / f"global/G{G:03d}/seed{seed:03d}"
            for name, category in (
                ("global_centers_PCA32.float64.npy", "frozen_global_model_identity"),
                ("training_labels.int32.npy", "frozen_training_labels"),
                ("local_to_global.parquet", "frozen_all_local_assignment"),
                ("training_state_support.tsv", "upstream_support_table"),
                ("run_summary.json", "upstream_global_run_summary"),
            ):
                _add_input(rows, root, directory / name, category)
    frame = pd.DataFrame(rows).drop_duplicates("absolute_path").sort_values(["category", "path"], kind="stable").reset_index(drop=True)
    return frame


def _eligible_source_file(path: Path) -> bool:
    try:
        stat = path.stat()
    except OSError:
        return False
    return path.is_file() and os.access(path, os.R_OK) and path.suffix.lower() in SOURCE_SUFFIXES and stat.st_size <= MAX_SOURCE_CORPUS_FILE_BYTES


def _source_search_corpus(root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    candidates: dict[str, tuple[str, Path]] = {}

    route_roots = [
        root / "provenance",
        root / "work" / UPSTREAM_RUN_ID,
        root / "logs" / UPSTREAM_RUN_ID,
    ]
    for route_root in route_roots:
        if not route_root.exists():
            continue
        for path in route_root.rglob("*"):
            if RUN_ID in path.parts:
                continue
            if _eligible_source_file(path):
                candidates[str(path.resolve())] = ("route_provenance_work_logs", path.resolve())

    explicit = [
        root / "src/contextmotifsurv_v16/v16_2/pipeline.py",
        root / "scripts/v16_2_run.py",
        root / "scripts/v16_2_verify.py",
        *sorted((root / "protocol/registrations").glob("v16_2_input_acquisition_v*.yaml")),
        *sorted((root / "protocol/registrations").glob("v16_2_encoder_v*.yaml")),
        *sorted((root / "protocol/registrations").glob("v16_2_local_fit_v*.yaml")),
    ]
    for path in explicit:
        if _eligible_source_file(path):
            candidates[str(path.resolve())] = ("registered_source_and_revision_chain", path.resolve())

    temp_pattern = re.compile(r"(?i)(contextmotifsurv|v16_2).*(\.py|\.json|\.txt|\.log|\.bak|\.orig|\.tmp|\.patch|\.diff)$")
    temp_files: list[str] = []
    for path in sorted(Path("/tmp").iterdir()):
        if temp_pattern.fullmatch(path.name) and _eligible_source_file(path) and path.stat().st_uid == os.getuid():
            candidates[str(path.resolve())] = ("owned_top_level_tmp_name_bounded", path.resolve())
            temp_files.append(str(path.resolve()))

    session_files: list[str] = []
    if SESSION_DIRECTORY.is_dir():
        for path in sorted(SESSION_DIRECTORY.glob("rollout-*.jsonl")):
            if path.name >= CURRENT_TASK_SESSION_BASENAME:
                continue
            if _eligible_source_file(path):
                candidates[str(path.resolve())] = ("codex_sessions_same_date_before_V16_2D_dispatch", path.resolve())
                session_files.append(str(path.resolve()))

    rows = []
    for _, (scope, path) in sorted(candidates.items()):
        rows.append(
            {
                "scope": scope,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    frame = pd.DataFrame(rows).sort_values(["scope", "path"], kind="stable").reset_index(drop=True)
    scope = {
        "ordered_search_scopes": [
            "route_provenance_work_logs",
            "registered_source_and_revision_chain",
            "owned_top_level_tmp_name_bounded",
            "codex_sessions_same_date_before_V16_2D_dispatch",
        ],
        "route_roots": [str(path) for path in route_roots],
        "route_suffix_whitelist": sorted(SOURCE_SUFFIXES),
        "maximum_file_size_bytes": MAX_SOURCE_CORPUS_FILE_BYTES,
        "owned_top_level_tmp_files": temp_files,
        "session_directory": str(SESSION_DIRECTORY),
        "session_cutoff_exclusive": CURRENT_TASK_SESSION_BASENAME,
        "session_files": session_files,
        "session_query_terms": [
            UPSTREAM_RUN_ID,
            "src/contextmotifsurv_v16/v16_2/pipeline.py",
            "scripts/v16_2_run.py",
            "scripts/v16_2_verify.py",
            "the five registered historical SHA-256 values",
        ],
        "unrelated_sessions_or_credentials_read": False,
        "recursive_tmp_scan": False,
        "full_home_or_full_disk_scan": False,
        "hash_bruteforce": False,
        "stop_rule": "finish exact frozen corpus once; do not expand without a new trace lead",
        "inaccessible_tmp_directories": "out_of_scope_not_escalated",
    }
    return frame, scope


def _snapshot_sources(root: Path, snapshot_root: Path) -> pd.DataFrame:
    paths = [
        *sorted((root / "src/contextmotifsurv_v16/v16_2d").glob("*.py")),
        *sorted((root / "scripts").glob("v16_2d*.py")),
        *sorted((root / "tests").glob("test_v16_2d*.py")),
    ]
    if not paths:
        raise RuntimeError("no V16-2D source files found to snapshot")
    rows = []
    for source in paths:
        relative = source.relative_to(root)
        destination = snapshot_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        shutil.copyfile(source, destination)
        rows.append(
            {
                "path": str(relative),
                "source_sha256": sha256_file(source),
                "snapshot_path": str(destination.relative_to(root)),
                "snapshot_sha256": sha256_file(destination),
                "size_bytes": source.stat().st_size,
                "byte_identical": sha256_file(source) == sha256_file(destination),
            }
        )
    return pd.DataFrame(rows)


def prepare_registration_assets(root: Path, full_affinity_before_limit: list[int]) -> dict[str, Any]:
    manifest_dir = root / "manifests" / RUN_ID
    provenance_dir = root / "provenance" / RUN_ID
    if manifest_dir.exists() or provenance_dir.exists():
        raise FileExistsError("V16-2D preregistration namespace already exists")
    manifest_dir.mkdir(parents=True)
    provenance_dir.mkdir(parents=True)
    numerical = _numerical_input_manifest(root)
    search_corpus, search_scope = _source_search_corpus(root)
    write_tsv_new(manifest_dir / "input_manifest.tsv", numerical)
    write_tsv_new(manifest_dir / "source_search_corpus.tsv", search_corpus)
    write_json_new(manifest_dir / "source_search_scope.json", search_scope)
    spatial = pd.read_csv(
        root / "manifests" / UPSTREAM_RUN_ID / "fixed_spatial_check_wsi.tsv", sep="\t"
    )
    definition = {
        "schema_version": "contextmotifsurv.v16.v16_2d.diagnostic_definition.1.0.0",
        "run_id": RUN_ID,
        "created_before_diagnostics_at": datetime.now(timezone.utc).isoformat(),
        "frozen_upstream_run_id": UPSTREAM_RUN_ID,
        "G": list(G_VALUES),
        "seeds": list(SEEDS),
        "completed_G_seed_combinations": 35,
        "capacity_only_G": [150, 200],
        "medoid_seeds_from_original_G_evaluation": MEDOID_SEEDS,
        "support": {
            "minimum_distinct_local_clusters": 10,
            "minimum_distinct_patients": 4,
            "maximum_single_patient_contribution": 0.35,
            "minimum_supported_state_fraction": 0.8,
            "minimum_supported_patient_balanced_area": 0.9,
            "failure_combinations": "three booleans summarized both marginally and as mutually exclusive combinations",
            "training_weight": "original fit_weight; each of 20 patients sums to 1/20",
            "reference_weight": "fixed sampled effective area within patient then each of six patients gets 1/6",
        },
        "variance": {
            "training_rows_only": 1000,
            "descriptor_blocks": {"mean": [0, 1536], "population_std": [1536, 3072]},
            "representations": ["raw_descriptor", "frozen_scaler_transformed", "frozen_PCA32"],
            "identity": "T=B+W using original fit_weight and diagnostic patient means",
            "zero_T_ratio": None,
            "block_ratio": "sum block T/B/W before division",
            "projection_split": "z=z_mean+z_std and Var(z)=Var(z_mean)+Var(z_std)+2Cov",
            "new_scaler_PCA_or_cluster_fit": False,
        },
        "seed_diagnostics": {
            "positions": 52896,
            "overall_pairs": 70,
            "per_patient_pairs": 420,
            "medoid_other_seed_contingencies": 28,
            "ARI": "ordinary unweighted on identical fixed physical positions",
            "state_identity": "global model center SHA-256 plus numeric state ID",
            "bare_numeric_state_cross_model_comparison": False,
            "all_patch_pairwise_matrix": False,
        },
        "figures": {
            "patient_contribution_heatmaps": "all seven original medoids; training and old-reference panels",
            "fixed_spatial_identity_scope_for_any_nonpixel_numeric_display": spatial.to_dict(orient="records"),
            "new_H_and_E_pixels": False,
            "pathology_review": False,
        },
        "metadata_whitelist": [
            "nominal_positions",
            "valid_positions",
            "qc_valid_fraction",
            "actual_valid_area_um2",
            "mpp_x",
            "mpp_y",
            "mpp_mean",
        ],
        "source_search_scope_manifest": "manifests/v16_2d_frozen_asset_diagnostics_v1/source_search_scope.json",
        "resources": {
            "CPU_preferred": True,
            "independent_CPU_workers_used": 0,
            "compute_processes": 1,
            "maximum_workers_total": 32,
            "library_threads": 1,
            "affinity_logical_CPUs": 1,
            "per_compute_PID_CPU_percent_limit": 200.0,
            "GPU_required": False,
            "GPU_used": False,
        },
        "forbidden": {
            "new_WSI_pixels": True,
            "new_extraction_training_or_model_fit": True,
            "new_G_or_seed": True,
            "bootstrap_permutation_shift_confirmation": True,
            "cell_motif_OS_stage": True,
            "method_revision_execution": True,
        },
    }
    write_json_new(manifest_dir / "diagnostic_definition.json", definition)
    snapshot = _snapshot_sources(root, provenance_dir / "source_snapshot")
    write_tsv_new(provenance_dir / "source_snapshot_manifest.tsv", snapshot)
    preparation = {
        "schema_version": "contextmotifsurv.v16.v16_2d.preparation.1.0.0",
        "run_id": RUN_ID,
        "status": "prepared_before_any_diagnostic_result",
        "process_identity": process_identity(),
        "full_scheduler_affinity_before_limit": full_affinity_before_limit,
        "numerical_input_files": len(numerical),
        "source_search_corpus_files": len(search_corpus),
        "source_files_snapshotted": len(snapshot),
        "input_manifest_sha256": sha256_file(manifest_dir / "input_manifest.tsv"),
        "source_search_corpus_sha256": sha256_file(manifest_dir / "source_search_corpus.tsv"),
        "source_search_scope_sha256": sha256_file(manifest_dir / "source_search_scope.json"),
        "diagnostic_definition_sha256": sha256_file(manifest_dir / "diagnostic_definition.json"),
        "source_snapshot_manifest_sha256": sha256_file(provenance_dir / "source_snapshot_manifest.tsv"),
    }
    write_json_new(provenance_dir / "preparation_summary.json", preparation)
    return preparation

