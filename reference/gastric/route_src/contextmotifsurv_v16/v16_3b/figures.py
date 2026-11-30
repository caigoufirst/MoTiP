"""Export completed scalar plot inputs and invoke an isolated system renderer.

The migrated environment reads delivered TSVs only. Existing system Python
renders JSON arrays without importing pandas or migrated scientific packages.
"""
from __future__ import annotations

import os
import shutil
import subprocess

import pandas as pd

from . import common as c

METRICS = ("interior_fraction", "support_clearance_upper_fraction", "interface_fraction",
           "exclusion_multi_fraction", "exclusion_outer_other_fraction",
           "multi_same_region_pair_fraction", "multi_different_region_pairs_fraction")
SOURCES = ("exterior_connected", "closed_hole", "qualified_patch_background_unresolved",
           "whole_patch_qc_exclusion", "missing_image", "roi_or_canvas_truncation", "source_unresolved")


def generate():
    """Render SVG/PNG from completed summaries; no scientific recomputation."""
    result = c.load_json(c.RESULT / "census_summary.json")
    if result.get("complete_tasks") != 392:
        raise RuntimeError("final descriptive figure requires completed cohort tables")
    training = pd.read_csv(c.RESULT / "training_patient_measurability.tsv", sep="\t", float_precision="round_trip")
    reference = pd.read_csv(c.RESULT / "old_reference_patient_measurability.tsv", sep="\t", float_precision="round_trip")
    if len(training) != 356 or len(reference) != 6 or not training.status.eq("complete").all() or not reference.status.eq("complete").all():
        raise RuntimeError("figure input is not original complete 356 + separate 6 cohort")
    training = training.sort_values("patient_id", kind="stable").reset_index(drop=True)
    panel = pd.read_csv(c.RESULT / "original_panel_distribution_positions.tsv", sep="\t", float_precision="round_trip")
    fixed = panel[(panel.role == "training") & (panel.metric == "interior_fraction")].sort_values("patient_id")
    out = c.RESULT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    attempts = out / "plotting_attempts"
    attempts.mkdir(exist_ok=True)
    if not any(attempts.iterdir()) and (out / "plotting_environment_recovery.json").exists():
        prior = attempts / "attempt001"
        prior.mkdir()
        for name in ("plotting_environment_recovery.json", "plotting_stdout.log", "plotting_stderr.log"):
            if (out / name).exists():
                shutil.copyfile(out / name, prior / name)
    attempt = attempts / f"attempt{len(list(attempts.iterdir())) + 1:03d}"
    attempt.mkdir()
    inputs = {"created_UTC": c.now(), "patient_ids": training.patient_id.tolist(),
              "development_patients": len(training), "old_reference_patients_in_figure": 0,
              "metrics": {name: training[name].tolist() for name in METRICS},
              "source_fractions": {name: (training["source_boundary_near_" + name + "_pixels"] / training.pixel_count).tolist() for name in SOURCES},
              "original_training_panel": fixed[["patient_id", "value"]].to_dict("records"),
              "source_patient_table": str(c.RESULT / "training_patient_measurability.tsv"),
              "source_panel_table": str(c.RESULT / "original_panel_distribution_positions.tsv"),
              "same_completed_scalar_inputs": True}
    input_path = out / "figure_inputs.json"
    c.write_json(input_path, inputs)
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "NUMEXPR_MAX_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_THREAD_LIMIT"):
        env[key] = "1"
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(PATH="/usr/bin:/bin", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               V16_3B_FIGURE_INPUT=str(input_path), MPLCONFIGDIR="/tmp/v16_3b_matplotlib_config")
    script = c.ROOT / "scripts/v16_3b_plot_system.py"
    recovery = {"recorded_UTC": c.now(), "previous_failure": "ModuleNotFoundError: No module named 'matplotlib'",
                "previous_environment": str(c.PYTHON),
                "previous_failure_source": str(c.RESULT / "figure_render_recovery.json"),
                "recovery": "same scalar summaries rendered by existing system /usr/bin/python3.10",
                "frozen_environment_modified": False, "packages_installed": False,
                "scientific_inputs_or_configuration_changed": False,
                "attempt": str(attempt),
                "additional_recovery": "isolated system PATH prevents argv python resolving the migrated prefix; prior missing-numpy child attempt retained",
                "environment_import_probe": {"scope": "one system PATH/version import probe, stdin raw python, affinity31, library env1",
                                             "separate_resource_monitor": False, "peak_CPU_percent": None,
                                             "peak_rss_bytes": None, "scientific_input_reads": 0}}
    c.write_json(out / "plotting_environment_recovery.json", recovery)
    child = subprocess.run(["python"], executable="/usr/bin/python3.10", input=script.read_text(),
                           text=True, cwd=c.ROOT, env=env, capture_output=True, check=False)
    (out / "plotting_stdout.log").write_text(child.stdout)
    (out / "plotting_stderr.log").write_text(child.stderr)
    (attempt / "plotting_stdout.log").write_text(child.stdout)
    (attempt / "plotting_stderr.log").write_text(child.stderr)
    recovery["system_renderer_returncode"] = child.returncode
    c.write_json(attempt / "plotting_environment_recovery.json", recovery)
    if child.returncode:
        recovery.update(system_renderer_returncode=child.returncode, system_renderer_stderr=child.stderr)
        c.write_json(out / "plotting_environment_recovery.json", recovery)
        raise RuntimeError(f"system plotting renderer failed ({child.returncode}): {child.stderr}")
    metadata = c.load_json(out / "figure_metadata.json")
    c.write_json(out / "plotting_environment_recovery.json", recovery)
    metadata["environment_recovery"] = recovery
    metadata["input_export_environment"] = {"python": str(c.PYTHON), "pandas": pd.__version__}
    c.write_json(out / "figure_metadata.json", metadata)
    return metadata
