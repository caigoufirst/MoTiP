"""Record the fixed K contract before any real component/graph construction."""
from __future__ import annotations

import hashlib
import os
import platform
import shutil
from pathlib import Path

import pandas as pd
import yaml

from . import common as c
from .inputs import build_manifest


def run():
    config = c.ROOT / "configs/stages" / (c.RUN_ID + ".yaml")
    if config.exists():
        if (c.MANIFEST / "tasks_377.tsv").exists():
            return {"registered": True, "existing_registration_reused": True, "run_id": c.RUN_ID}
        raise RuntimeError("registration exists without manifest; retain original and investigate")
    stamp = c.now()
    tasks, sealed = build_manifest()
    c.MANIFEST.mkdir(parents=True, exist_ok=True)
    tasks.to_csv(c.MANIFEST / "tasks_377.tsv", sep="\t", index=False)
    tasks.drop_duplicates("d_id").to_csv(c.MANIFEST / "D_365.tsv", sep="\t", index=False)
    c.write_json(c.MANIFEST / "confirmation_seal.json", sealed)
    conf = {
        "schema_version": "contextmotifsurv.v16.v16_3k.registration.1", "run_id": c.RUN_ID,
        "registered_at_UTC": stamp, "execution_authorized": True,
        "authorization": "User explicitly authorized one complete K real-cache build, verification, atlas and delivery; stop afterward.",
        "source_prompt": "handoff/V16_3K_NEW_WINDOW_PROMPT.md",
        "source_prompt_sha256": hashlib.sha256((c.ROOT / "handoff/V16_3K_NEW_WINDOW_PROMPT.md").read_bytes()).hexdigest(),
        "workflow": ["frozen_patch_S", "true_same_S_four_connected_regions", "complete_local_contact_proximity_graphs", "all_typed_colored_induced_2_3_node_motifs", "loci_real_support_memberships", "future_selected_primary_host_interface"],
        "candidate": {"id": "v16_2i_full_P356_seed011", "representative_seed": 11, "G": 20, "P": 356},
        "scope": {"old_baseline": 356, "old_shift": 9, "G": 12, "arm_configurations": 377,
                  "unique_D": 365, "measured_footprint_configurations": 24, "panel_patients": list(c.PANEL),
                  "offsets_um": [[0, 56], [56, 0], [56, 56]], "G_other_353": "not_measured_not_run",
                  "old_reference_included": False, "confirmation_all_WSI_sealed": True},
        "input_manifest": str(c.MANIFEST / "tasks_377.tsv"),
        "input_binding": "real complete 3C attempt result.shared_segments_dir; G completed assignment/geometry region references; no fixed attempt001 or manifest-output_dir inference",
        "graph_contract_id": "v16_3k_component_resolved_local_multirelation_v1",
        "component": {"pixel_um": .5, "square_area_um2": .25, "connectivity": 4,
                      "patch_pixels": 224, "split_within_patch_D": True, "share_D_across_arms": True,
                      "state_source": "immutable same-arm cached patch assignment", "parent": "same arm existing region",
                      "stable_node_key": "task arm + parent region + lexicographic min absolute (y,x) integer grid",
                      "erosion": False, "fill_holes": False, "small_region_absorption": False, "area_splitting": False},
        "windows": {"side_um": 448, "step_um": 224, "center": "baseline_origin_um+(112,112)+224*(i,j)",
                    "integer_indices": "finite exact intersecting authorized support-bounding-box range",
                    "half_open_area": True, "clip_nodes": "window only references global region identity"},
        "C": "all true positive-length shared boundary strictly inside the window; window-frame segments excluded",
        "P": {"radius_um": 112, "inclusive": True, "radius_integer_pixels": 224,
              "distance": "exact shortest Euclidean distance of closures after positive-area half-open support clipping",
              "pixel_center_distance_forbidden": True, "C_priority_local_only": True,
              "point_touch": "distance zero without positive-length contact remains P",
              "representative_witness": "lexicographic exact endpoint coordinates; tie recorded",
              "bridge_gap_QC_third_region": "attributes; unknown source is NA; no geodesic replacement",
              "window_truncated_witness": "explicitly marked"},
        "enumeration": {"orders": [2, 3], "views": ["contact_only", "proximity_only", "typed_union"],
                        "input": "one fully committed window graph", "induced_within_view": True,
                        "state_prefilter": False, "top_k": None, "state_renaming": False,
                        "triangle_not_three_paths": True, "unknown_relation_is_not_none": True},
        "junction": "extra CCC triangle event: same physical endpoint, exactly three surrounding regions with complete D; event coordinates retained",
        "locus": "same WSI/arm/view/actual region set/view-specific full relation map; observed window grid 4-connected components",
        "footprint": "union over locus witness windows of participating real region D; D gaps never filled",
        "footprint_rest_353": "exact query references; numerical area NA",
        "membership": "retain overlaps across orders, views, triangle/junction; no candidate-wide exclusivity",
        "primary_host": {"selected_primary_context_frozen": False,
                         "default_status": "primary_context_not_frozen", "selection_uses_outcome": False,
                         "frozen_query": "one hit -> actual instance; >1 -> ambiguous; zero -> unassigned"},
        "research": {"context": "local spatial structure plus concrete tissue states", "Q_min": 100,
                     "individual_fraction": .8, "joint_fraction": .7, "fixed_development_denominator": 356,
                     "individual_necessary_n": 285, "joint_necessary_n": 250,
                     "Q_O_F": "not_measured", "E_conditional_population_adopted": False,
                     "distinct_state_old_coexistence_upper_bound": 223, "historical_extra_slide_227_is_new_result": False},
        "repeat": {"baseline_fixed": True, "common_D_and_lost_D_separate": True,
                   "statuses": ["only_same_type", "same_and_other_types", "only_other_types", "neither", "input_unknown", "lost_D"],
                   "instance_correspondence": "physical footprint many-to-many overlap and displacement, never numeric IDs",
                   "scientific_tolerance": None},
        "atlas_selection_before_RGB": {"locus": "per patient x arm x view x order at most one baseline locus: first instance-key SHA256",
                                       "max_loci": 36, "junction": "per patient x arm at most one key-hash-first baseline event", "max_junctions": 6,
                                       "absent_strata": "record absent; no pretty-case substitution", "baseline_RGB_unavailable": "NA; do not read WSI or replace with shift"},
        "pathprism_source": {"title": "Spatial biomarker discovery via interpretable semantic learning in histopathology",
                            "DOI": "10.1016/j.ccell.2026.05.014", "commit": "c1eaa65d193f6b13ddde46aaefb4a71ce45cf5a6",
                            "local_source_audit": "provenance/controller_v163k_dispatch_v1/sources/",
                            "publisher_fulltext_read": False, "author_code_executed": False,
                            "borrowed": "explicit spatial relationships, separate composition/structure descriptions, traceable spatial displays",
                            "new_project_definitions": "true-D four-connected regions, C/P geometries and physical scales, local typed motifs, loci, footprints, unique-host query",
                            "not_transferred": ["erosion", "large-region blocks", "20/30 labelmap units as um", "center-distance edges", "supervised classifier", "GNN", "OS merge"]},
        "resources": {"Python": "3.11.4", "launcher": "stdin; cmdline=[python]; raw comm=python", "library_threads": 1,
                      "CPU_worker_tree_max": 32, "per_PID_CPU_percent_max": 200, "GPU_count": 0,
                      "patch_chunk_size": 64, "affinity_count_per_compute_PID": 1,
                      "wall_hard_cap": None, "RAM_hard_cap": None, "disk_hard_cap": None,
                      "unknown_budget_is_not_a_gate": True, "continuous_actual_resource_sampling": True,
                      "recovery": "same scientific configuration; preserve failures, attempts and cumulative cost"},
        "new_fit_authorized": False, "new_assignment_authorized": False, "new_WSI_header_pixel_authorized": False,
        "UNI_authorized": False, "G_extra353_geometry_authorized": False,
        "confirmation_access_authorized": False, "real_cell_OQF_null_OS_authorized": False,
        "parameter_search_authorized": False, "production_method_adopted": False,
        "v3_formally_adopted": False, "selected_G": None, "V16_4_execution_authorized": False,
        "freeze_A_B": False, "stop_after_one_bounded_delivery": True, "automatic_next_phase": False}
    for path in (config, c.ROOT / "protocol/registrations" / (c.RUN_ID + ".yaml")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(conf, sort_keys=False, allow_unicode=True))
    c.write_json(c.RESULT / "registration_receipt.json", conf)
    c.write_json(c.RESULT / "resource_initial.json", {"UTC": stamp, "python": platform.python_version(),
                 "affinity": sorted(os.sched_getaffinity(0)), "disk_free_bytes": shutil.disk_usage(c.ROOT).free,
                 "actual_monitor": "runtime.execute registration stream", "pre_registration_reading_monitor_gap": True})
    ledger = tasks[["task_id", "arm", "kind", "variant", "patient_id", "wsi_id", "d_id", "execution_order"]].copy()
    ledger["status"] = "registered_not_started"
    ledger["attempts"] = 0
    ledger["Q_O_F"] = "not_measured"
    ledger.to_csv(c.RESULT / "task_ledger.tsv", sep="\t", index=False)
    c.write_json(c.RESULT / "attempts_initial.json", {"UTC": stamp, "attempts": [], "task_count": 377,
                 "scientific_configuration_changes_allowed": False, "recovery_preserves_failures": True})
    contract = c.ROOT / "protocol/V16_3K_MULTIRELATION_TISSUE_GRAPH_CONTRACT.md"
    contract.write_text(f"""# V16-3K fixed execution contract\n\nRegistered UTC: {stamp}.\n\nThe complete normative user contract is [V16-3K prompt](../handoff/V16_3K_NEW_WINDOW_PROMPT.md), hash `{conf['source_prompt_sha256']}`; all definitions and counterexamples remain binding. Machine registration is [the fixed configuration](../configs/stages/{c.RUN_ID}.yaml). This is an authorized one-time real-cache build followed by verification, delivery and stop.\n\nImmutable old seed11 and the existing 12 G inputs produce 377 arm-configurations sharing 365 D acquisitions. Region nodes are exact four-connected 0.5 um D components of one fixed patch state, with same-arm old parent references. Complete 448 um local graphs at 224 um common-grid spacing use genuine positive-length C and inclusive 112 um square-boundary P. Every connected induced 2/3-node graphlet of contact-only, proximity-only and typed-union views is enumerated after complete graph commit. No state list or junction topology is preselected.\n\nLoci aggregate only four-neighbor observations with identical real region sets and view-specific relations. Footprints are real participating D within witness windows; original three-patient 24 configurations are measured, all remaining old configurations remain exactly queryable. Membership preserves overlap; future selected-primary hosts are not frozen. Q/O/F remain not_measured; Q>=100, individual >=285/356 and common >=250/356 are unchanged and cannot be replaced by area/counts.\n\nPathPrism reference boundaries, hash-first atlas sampling before RGB, completeness/unknown handling, same-configuration recovery and resource controls are fixed in the registration. Author code is not run; C/P, typed motifs, footprints and host interfaces are new project definitions. No WSI, UNI, fit, assignment, extra353 G geometry, actual cell/OQF/null/OS or automatic follow-up is authorized. Confirmation six patients and all their WSI remain sealed.\n""")
    return {"registered": True, "run_id": c.RUN_ID, "tasks": len(tasks), "D": int(tasks.d_id.nunique()), "panel": int(tasks.footprint_panel.sum())}
