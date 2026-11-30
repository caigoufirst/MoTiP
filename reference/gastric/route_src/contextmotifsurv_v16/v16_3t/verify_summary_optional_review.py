"""Independent scientific summary audit under optional technical image review."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import stat

import numpy as np
import pandas as pd

from .verification import source_baselines, TOPOS, BR, NS, load, sha, result

OVERFLOW_ROOT = Path('/data/yixuandai/contextmotifsurv_v16_3t_overflow')


def _unaliased_path(path):
    """Reject aliases before reading the independently resolved route."""
    path = Path(path)
    if not path.is_absolute() or '..' in path.parts:
        raise ValueError('storage route path must be absolute and canonical')
    if any(p.is_symlink() for p in (path, *path.parents)) or path.resolve() != path:
        raise ValueError('storage route path must not contain aliases')
    return path


def _storage_record_bytes(path):
    observed = path.lstat()
    if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1:
        raise ValueError('storage record must be an unshared regular file')
    return path.read_bytes()


def independent_storage_paths(ctx, task):
    """Resolve primary control plus one immutable WSI bulk route independently.

    No producer route/context import is used here. Missing routes retain the
    historical primary placement only when no overflow WSI tree exists.
    """
    wsi = task['wsi_id']
    if not isinstance(wsi, str) or not wsi or Path(wsi).name != wsi or wsi in ('.', '..'):
        raise ValueError('invalid WSI storage identity')
    primary, overflow = _unaliased_path(ctx.data_root), _unaliased_path(OVERFLOW_ROOT)
    manifest = _unaliased_path(primary / 'manifests' / NS / 'wsis' / wsi)
    roots = {'primary': primary, 'overflow': overflow}
    directories = {key: (_unaliased_path(root / 'results' / NS / 'wsis' / wsi),
                         _unaliased_path(root / 'scratch' / NS / wsi)) for key, root in roots.items()}
    policy_path = _unaliased_path(primary / 'manifests' / NS / 'storage_policy_v2.json')
    policy_sha = None
    if policy_path.exists():
        payload = _storage_record_bytes(policy_path)
        policy = json.loads(payload)
        if (policy.get('schema') != 'v16_3t_storage_policy.2'
                or policy.get('primary_root') != str(primary)
                or policy.get('overflow_root') != str(overflow)
                or policy.get('primary_bulk_floor_bytes') != 50_000_000_000
                or policy.get('hard_limit_bytes') != 2_000_000_000_000
                or policy.get('control_metadata_may_use_headroom') is not True
                or policy.get('whole_WSI_route') is not True
                or type(policy.get('primary_wsi_admission_margin_bytes')) is not int
                or policy['primary_wsi_admission_margin_bytes'] < 50_000_000_000):
            raise ValueError('storage policy differs from authorized two-root contract')
        policy_sha = hashlib.sha256(payload).hexdigest()
    route_path = _unaliased_path(manifest / 'storage_route.json')
    root_id, route_sha = 'primary', None
    if route_path.exists():
        payload = _storage_record_bytes(route_path)
        route = json.loads(payload)
        root_id = route.get('root_id')
        if (route.get('schema') != 'v16_3t_storage_route.1'
                or route.get('namespace') != NS or route.get('wsi_id') != wsi
                or root_id not in roots or policy_sha is None
                or route.get('policy_sha256') != policy_sha):
            raise ValueError('WSI storage route identity or policy binding differs')
        directory, scratch = directories[root_id]
        if route.get('result_dir') != str(directory) or route.get('scratch_dir') != str(scratch):
            raise ValueError('WSI storage route is not the exact registered result/scratch pair')
        route_sha = hashlib.sha256(payload).hexdigest()
    other = 'overflow' if root_id == 'primary' else 'primary'
    # An overflow admission may leave empty primary directories created by
    # earlier control setup. Files or nonempty directories are still a split.
    if any(path.exists() and (root_id == 'primary' or not path.is_dir()
                              or any(path.iterdir())) for path in directories[other]):
        raise ValueError('unregistered or duplicate WSI assets on the other storage root')
    directory, scratch = directories[root_id]
    return {'result_dir': directory, 'scratch_dir': scratch, 'manifest_dir': manifest,
            'root_id': root_id, 'policy_sha256': policy_sha, 'route_sha256': route_sha}


def independent_current_measurement(completion, checkpoint):
    """Independent eligibility decision; never call the producer's gate."""
    if not completion or completion.get("status") != "complete":
        return False
    if checkpoint.get("status") != "complete":
        return False
    return checkpoint.get("formal_Q") == "measured"


def independent_visual_review(ctx, task):
    """Validate explicit image-view evidence; never infer inspection from hashes.

    This is a separately implemented source reader. It does not call the
    production visual helper or claim a second image inspection.
    """
    wsi = task["wsi_id"]
    storage = independent_storage_paths(ctx, task)
    directory = storage['result_dir']
    path = storage['manifest_dir'] / 'visual_review.json'
    if not path.exists():
        return {"complete": False, "status": "pending_actual_image_review"}
    try:
        assert not path.is_symlink()
        review = load(path)
        assert review["schema"] == "v16_3t_external_actual_image_review.1"
        assert review["namespace"] == NS and review["wsi_id"] == wsi
        assert review["status"] == "complete"
        assert review["technical_visual_review_passed"] is True
        assert review["direct_image_inspection_performed"] is True
        assert review["automatic_programmatic_pass"] is False
        assert review["pathology_semantics_review_performed"] is False
        author = review["author"]
        assert author["kind"] in ("agent", "human")
        assert isinstance(author["identifier"], str) and author["identifier"].strip()
        def check_time(value):
            t = datetime.fromisoformat(value)
            assert t.tzinfo is not None
            assert (t - datetime.now(timezone.utc)).total_seconds() <= 300
        check_time(review["review_UTC"])
        observations = review["observations"]
        assert isinstance(observations, list) and len(observations) > 0
        assert all(isinstance(x, str) and x.strip() for x in observations)
        atlas_path = directory / "atlas/complete.json"
        numeric_path = directory / "verification/delivery_complete.json"
        assert review["atlas_complete"] == {"path": str(atlas_path), "sha256": sha(atlas_path)}
        assert review["independent_numeric_delivery"] == {"path": str(numeric_path), "sha256": sha(numeric_path)}
        atlas, numeric = load(atlas_path), load(numeric_path)
        assert atlas["status"] == "complete" and atlas["namespace"] == NS and atlas["wsi_id"] == wsi
        assert numeric["status"] == "complete" and numeric["passed"] is True and numeric["wsi_id"] == wsi
        assert numeric["atlas_complete_sha256"] == sha(atlas_path)
        images = {name: digest for name,digest in atlas["files"].items() if name.endswith(".png")}
        assert "whole_slide.png" in images and set(images) == {p.name for p in atlas_path.parent.glob("*.png")}
        assert set(review["images"]) == set(images)
        for name,digest in images.items():
            assert Path(name).name == name and not (atlas_path.parent / name).is_symlink()
            assert sha(atlas_path.parent / name) == digest == review["images"][name]["sha256"]
        method = review["review_method"]
        if method in ("agent_direct_view_image", "human_direct_image_inspection"):
            assert author["kind"] == ("agent" if method == "agent_direct_view_image" else "human")
            for item in review["images"].values():
                check_time(item["viewed_UTC"])
                assert isinstance(item["observation"], str) and item["observation"].strip()
        else:
            assert wsi == BR and method == "adopt_recorded_BR_direct_view_image_review"
            old_path = atlas_path.parent / "author_visual_review.json"
            assert review["historical_review"] == {"path": str(old_path), "sha256": sha(old_path)}
            old = load(old_path)
            assert atlas["visual_author_review_sha256"] == atlas["files"][old_path.name] == sha(old_path)
            assert len(images) == 8 and old["images"] == images
            assert old["status"] == "complete" and old["technical_visual_review_passed"] is True
            assert old["pathology_semantics_review_performed"] is False
            assert old["review_method"] == "agent direct view_image inspection of all 8 rendered images"
            assert review["observations"] == old["observations"] and review["review_UTC"] == old["UTC"]
            assert review["images"] == {name: {"sha256": digest} for name,digest in images.items()}
        return {"complete": True, "status": "complete", "receipt_sha256": sha(path),
                "images_reviewed": len(images), "review_method": method, "author": author,
                "image_inspection_not_performed_by_this_summary_verifier": True}
    except FileNotFoundError:
        return {"complete": False, "status": "pending_actual_image_review"}
    except (AssertionError, ValueError, KeyError, TypeError) as error:
        return {"complete": False, "status": "invalid_actual_image_review", "error": repr(error)}


def verify_completion_closure(ctx, task, source, measured, completion):
    """Independent current closure, without trusting existence-only booleans."""
    wsi = task["wsi_id"]
    storage = independent_storage_paths(ctx, task)
    directory, manifest = storage['result_dir'], storage['manifest_dir']
    atlas_path = directory / "atlas/complete.json"
    delivery_path = directory / "verification/delivery_complete.json"
    atlas = load(atlas_path) if atlas_path.exists() else {}
    atlas_complete = atlas.get("status") == "complete"
    assert bool(source.atlas_complete) == atlas_complete
    closure = {"atlas_complete": atlas_complete, "delivery_complete": False,
               "cleanup_complete": False, "bindings": {}}
    if atlas_complete:
        for name, digest in atlas["files"].items():
            assert sha(atlas_path.parent / name) == digest, (wsi, "atlas", name)
        closure["bindings"]["atlas_complete_sha256"] = sha(atlas_path)
    delivery = load(delivery_path) if delivery_path.exists() else {}
    delivered = bool(measured and atlas_complete and delivery.get("passed") is True
        and delivery.get("metadata_sha256") == completion["metadata_sha256"]
        and delivery.get("atlas_complete_sha256") == sha(atlas_path))
    assert bool(source.independent_delivery_complete) == delivered
    if delivered:
        assert delivery["wsi_id"] == wsi
        assert delivery["atlas_selection_sha256"] == sha(directory / "atlas/selection.json")
        closure["bindings"]["delivery_complete_sha256"] = sha(delivery_path)
    closure["delivery_complete"] = delivered
    cleanup_complete = bool(measured and completion.get("reused_BR"))
    if measured and not cleanup_complete:
        receipts = [manifest / (kind + "_cleanup_receipt.json") for kind in ("token", "graph")]
        cleanup_complete = all(p.exists() and load(p).get("status") == "complete" for p in receipts)
        if cleanup_complete:
            assert measured and delivered
            token_path = manifest / "token_cleanup_plan.json"
            graph_path = manifest / "graph_cleanup_plan.json"
            token, graph = load(token_path), load(graph_path)
            completion_sha = sha(directory / "complete.json")
            for kind, plan_path, plan, receipt_path in zip(("token", "graph"),
                    (token_path, graph_path), (token, graph), receipts):
                receipt = load(receipt_path)
                assert receipt["plan_sha256"] == sha(plan_path)
                assert plan["complete_sha256"] == completion_sha
                assert receipt["old_assets_deleted"] is False
                closure["bindings"][kind + "_cleanup_receipt_sha256"] = sha(receipt_path)
            assert token["qualified_digest_sha256"] == sha(directory / "compact/dedup/qualified_token_digests.json")
            assert token["first_tile_replay_sha256"] == sha(directory / "first_tile_replay.json")
            assert graph["triangulation_receipt_sha256"] == sha(directory / "compact/graph/triangulation_complete.json")
            scratch = storage['scratch_dir']
            assert len({r["tile_id"] for r in token["entries"]}) == len(token["entries"])
            for entry in token["entries"]:
                path = Path(entry["path"])
                assert not path.is_symlink() and path.resolve().parent == scratch / "raw_tokens"
                assert path.name == entry["tile_id"] + ".npy" and not path.exists()
                raw_receipt = directory / "compact/raw" / (entry["tile_id"] + ".complete.json")
                assert entry["tile_receipt_sha256"] == sha(raw_receipt)
                registered = load(raw_receipt)
                assert entry["sha256"] == registered["scratch_tokens"]["file_sha256"]
                assert entry["raw_digest"] == registered["raw_token_digest"]["sha256"]
            assert {r["tile_id"] for r in token["entries"]} == set(pd.read_parquet(directory / "compact/raw/tile_index.parquet").tile_id)
            candidate = Path(graph["path"])
            assert not candidate.is_symlink() and candidate.resolve() == scratch / "graph/delaunay_candidates.npy"
            assert not candidate.exists()
            assert load(receipts[0])["logical_bytes_released"] == sum(r["bytes"] for r in token["entries"])
            assert load(receipts[1])["logical_bytes_released"] == graph["bytes"]
    assert bool(source.registered_scratch_cleanup_complete) == cleanup_complete
    closure["cleanup_complete"] = cleanup_complete
    closure["fully_delivered"] = measured and atlas_complete and delivered and cleanup_complete
    return closure


def verify_summary(ctx):
    tasks = source_baselines(ctx.source_root)
    base = ctx.results_dir
    filenames = ("patient_state_topology_Q.parquet", "source_356_status.parquet",
                 "state_Q_ge100_coverage.parquet", "state_pair_joint_Q_ge100_coverage.parquet")
    q, sources, singles, pairs = [pd.read_parquet(base / filename) for filename in filenames]
    assert len(q) == 21360 and len(sources) == 356 and len(singles) == 60 and len(pairs) == 570
    assert not q[["patient_id", "raw_tissue_state", "cell_topology"]].duplicated().any()
    assert sources.wsi_id.is_unique and sources.patient_id.is_unique
    assert set(sources.wsi_id) == set(tasks.wsi_id)
    assert q.O.isna().all() and q.F.isna().all()
    assert sources.Q.isna().all() and sources.O.isna().all() and sources.F.isna().all()
    assert q.O_F_reason.eq("cell_dictionary_not_frozen").all()
    assert q.fixed_patient_denominator.eq(356).all()
    assert singles.fixed_denominator.eq(356).all() and pairs.fixed_denominator.eq(356).all()
    snapshots, completed, state_area_bindings, closures = {}, {}, {}, {}
    known = {topology: {s: {} for s in range(20)} for topology in TOPOS}
    statuses = Counter()
    patch_count_sum = 0
    br_q_equal = False
    for task in tasks.to_dict("records"):
        wsi = task["wsi_id"]
        storage = independent_storage_paths(ctx, task)
        directory = storage['result_dir']
        source = sources[sources.wsi_id.eq(wsi)].iloc[0]
        if 'result_directory' in sources:
            assert source.result_directory == str(directory)
            assert source.scratch_directory == str(storage['scratch_dir'])
        actual = q[q.wsi_id.eq(wsi)]
        assert len(actual) == 60 and actual.patient_id.eq(task["patient_id"]).all()
        assert actual.development_order.eq(task["development_order"]).all()
        assert source.patient_id == task["patient_id"] and source.development_order == task["development_order"]
        assert not bool(source.patient_all_WSIs_processed)
        area_path = Path(task["assignment_dir"]) / "state_areas.tsv"
        area = pd.read_csv(area_path, sep="\t").set_index("state_id")
        assert set(area.index) == set(range(20)) and not area.index.duplicated().any()
        assert int(area.probe_patch_count.sum()) == int(task["n_patches"])
        patch_count_sum += int(area.probe_patch_count.sum())
        state_area_bindings[wsi] = sha(area_path)
        completion_path = directory / "complete.json"
        completion = load(completion_path) if completion_path.exists() else {}
        checkpoint_path = storage['manifest_dir'] / 'checkpoint.json'
        checkpoint = load(checkpoint_path) if checkpoint_path.exists() else {"status": "not_processed"}
        measured = independent_current_measurement(completion, checkpoint)
        assert bool(source.measured_complete) == measured
        source_state = str(source.cell_graph_status)
        assert source_state == ("complete" if measured else checkpoint.get("status", "not_processed"))
        statuses[source_state] += 1
        assert actual.source_status.eq(source_state).all()
        assert actual.Q_measured.eq(measured).all()
        counts = {}
        if measured:
            assert source_state == "complete"
            completion = load(completion_path)
            assert completion["wsi_id"] == wsi and completion["patient_id"] == task["patient_id"]
            assert completion["metadata_sha256"] == sha(directory / "compact/metadata.json")
            if wsi == BR:
                audit = base / "verification" / BR
                assert load(audit / "compact_complete.json")["passed"] is True
                assert completion["independent_verification"]["compact_verification_sha256"] == sha(audit / "compact_complete.json")
                assert completion["independent_verification"]["replay_verification_sha256"] == sha(audit / "replay_evidence.json")
                assert load(audit / "replay_evidence.json")["passed"] is True
            else:
                assert sha(completion["independent_verification_path"]) == completion["independent_verification_sha256"]
                independent = load(completion["independent_verification_path"])
                assert independent["passed"] is True
                assert independent["metadata_sha256"] == completion["metadata_sha256"]
                inventory_path = Path(completion["compact_content_manifest_path"])
                assert inventory_path.resolve() == (directory / "verification/compact_content_manifest.json").resolve()
                assert completion["compact_content_manifest_sha256"] == sha(inventory_path)
                inventory = load(inventory_path)
                assert inventory["schema"] == "v16_3t_completed_compact_content.1"
                assert inventory["wsi_id"] == wsi
                assert inventory["metadata_sha256"] == completion["metadata_sha256"]
                assert inventory["independent_verification_sha256"] == completion["independent_verification_sha256"]
                assert inventory["files"]["metadata.json"]["sha256"] == completion["metadata_sha256"]
                for name, item in inventory["files"].items():
                    relative = Path(name)
                    assert not relative.is_absolute() and ".." not in relative.parts
                    assert isinstance(item["bytes"], int) and item["bytes"] >= 0
                    assert len(item["sha256"]) == 64
                for level in ("state_Q", "patch_Q"):
                    assert completion["Q_files"][level] == sha(directory / "compact/Q" / (level + ".parquet"))
                    assert inventory["files"]["Q/" + level + ".parquet"]["sha256"] == completion["Q_files"][level]
            original_q = pd.read_parquet(directory / "compact/Q/state_Q.parquet")
            assert len(original_q) == 60 and original_q.Q.notna().all()
            assert not original_q[["raw_tissue_state", "cell_topology"]].duplicated().any()
            assert original_q.O.isna().all() and original_q.F.isna().all()
            counts = {(int(r.raw_tissue_state), r.cell_topology): int(r.Q) for r in original_q.itertuples(index=False)}
            assert set(counts) == {(s, t) for s in range(20) for t in TOPOS}
            if wsi == BR:
                historical = pd.read_parquet(ctx.source_root / "results/v16_3s_br_patch_state_baseline_v1/state_Q.parquet")
                expected = {(int(r.raw_tissue_state), r.cell_topology): int(r.Q) for r in historical.itertuples(index=False)}
                assert counts == expected
                br_q_equal = True
            completed[wsi] = dict(completion_sha256=sha(completion_path), state_Q_sha256=sha(directory / "compact/Q/state_Q.parquet"))
        else:
            assert actual.Q.isna().all() and actual.Q_status.eq("not_measured").all()
            assert pd.isna(source.completion_receipt)
        closures[wsi] = verify_completion_closure(ctx, task, source, measured, completion)
        # Independently retain every computational gate. Actual image-view
        # evidence stays truthful but is no longer a completion prerequisite.
        computation_complete = closures[wsi]["fully_delivered"]
        visual = independent_visual_review(ctx, task)
        assert bool(source.computation_delivery_complete) == computation_complete
        assert bool(source.visual_review_complete) == visual["complete"]
        assert source.visual_review_status == visual["status"]
        fully = computation_complete
        assert not bool(source.visual_review_required_for_completion)
        assert bool(source.fully_delivered) == fully
        closures[wsi].update(computation_delivery_complete=computation_complete,
                             visual_review_complete=visual["complete"], visual_review=visual,
                             fully_delivered=fully)
        for row in actual.itertuples(index=False):
            state, topology = int(row.raw_tissue_state), row.cell_topology
            assert state in range(20) and topology in TOPOS and row.display_state == "S" + str(state + 1)
            npatch = int(area.loc[state, "probe_patch_count"])
            present = npatch > 0
            assert row.frozen_patch_count == npatch
            assert row.tissue_presence_status == ("known_present" if present else "known_absent")
            if measured:
                expected = counts[state, topology]
                assert pd.notna(row.Q) and int(row.Q) == expected and expected >= 0
                if not present:
                    assert expected == 0
                expected_status = ("tissue_absent_measured_zero" if not present else
                    "tissue_present_no_topology_opportunity" if expected == 0 else
                    "measured_positive_Q_lt_100" if expected < 100 else "measured_Q_ge_100")
                assert row.Q_status == expected_status
                known[topology][state][wsi] = expected
        snapshots[wsi] = dict(measured=measured, summary_source_status=source_state,
            checkpoint_status=checkpoint.get("status"), checkpoint_formal_Q=checkpoint.get("formal_Q"),
            checkpoint_sha256=sha(checkpoint_path) if checkpoint_path.exists() else None,
            historical_complete_receipt_retained=completion_path.exists(),
            result_directory=str(directory), scratch_directory=str(storage['scratch_dir']),
            storage_root_id=storage['root_id'], storage_policy_sha256=storage['policy_sha256'],
            storage_route_sha256=storage['route_sha256'])
    assert patch_count_sum == 4769793
    assert int(q.Q.notna().sum()) == len(completed) * 60
    assert singles[["raw_tissue_state", "cell_topology"]].drop_duplicates().shape[0] == 60
    for row in singles.itertuples(index=False):
        values = known[row.cell_topology][int(row.raw_tissue_state)]
        assert row.Q_ge_100_patients == sum(v >= 100 for v in values.values())
        assert row.known_measured_patients == len(values)
        assert row.unknown_patients == 356 - len(values)
        assert row.display_state == "S" + str(int(row.raw_tissue_state) + 1)
    assert pairs[["state_a", "state_b", "cell_topology"]].drop_duplicates().shape[0] == 570
    for row in pairs.itertuples(index=False):
        a, b = int(row.state_a), int(row.state_b)
        assert 0 <= a < b < 20
        left, right = known[row.cell_topology][a], known[row.cell_topology][b]
        common = set(left) & set(right)
        assert row.joint_Q_ge_100_patients == sum(left[w] >= 100 and right[w] >= 100 for w in common)
        assert row.unknown_patients == 356 - len(common)
        assert row.display_a == "S" + str(a + 1) and row.display_b == "S" + str(b + 1)
    progress = load(base / "progress_summary.json")
    assert progress["known_Q_rows"] == int(q.Q.notna().sum()) and progress["Q_rows"] == 21360
    assert progress["measured_complete_WSIs"] == len(completed)
    assert progress["source_status_counts"] == dict(statuses)
    assert progress["formal_O"] is None and progress["formal_F"] is None
    assert progress["atlas_complete_WSIs"] == sum(c["atlas_complete"] for c in closures.values())
    assert progress["independent_delivery_complete_WSIs"] == sum(c["delivery_complete"] for c in closures.values())
    fully_delivered = sum(c["fully_delivered"] for c in closures.values())
    visual_count = sum(c["visual_review_complete"] for c in closures.values())
    computation_count = sum(c["computation_delivery_complete"] for c in closures.values())
    assert progress["computation_delivery_complete_WSIs"] == computation_count
    assert progress["visual_review_complete_WSIs"] == visual_count
    assert progress["fully_delivered_WSIs"] == fully_delivered
    assert progress["completion_policy"] == 'v16_3t_optional_technical_visual_review.1'
    assert progress["actual_image_review_required_for_final_completion"] is False
    assert progress["formal_Q_requires_current_complete_measured_checkpoint"] is True
    assert progress["all_complete"] == (fully_delivered == 356)
    report = result(fixed_patients=356, fixed_baseline_WSIs=356, source_G_patches=patch_count_sum,
        Q_rows=21360, known_Q_rows=int(q.Q.notna().sum()), null_Q_rows=int(q.Q.isna().sum()),
        measured_complete_WSIs=len(completed), source_status_counts=dict(statuses),
        individual_coverage_rows=60, pair_coverage_rows=570, all_coverage_denominators=356,
        all_unknown_patient_counts_exact=True, unprocessed_partial_failed_all_formal_Q_null=True,
        tissue_absence_separate_from_present_zero=True, O_F_all_null=True,
        BR_state_Q_all_values_equal_old_S=br_q_equal,
        summary_input_sha256={filename: sha(base / filename) for filename in filenames},
        progress_summary_sha256=sha(base / "progress_summary.json"),
        completed_input_bindings=completed, source_state_area_sha256=state_area_bindings,
        source_status_is_summary_snapshot=True, fully_delivered_WSIs=fully_delivered,
        formal_Q_requires_current_complete_measured_checkpoint=True,
        current_checkpoint_measurement_bindings=snapshots,
        computation_delivery_complete_WSIs=computation_count, visual_review_complete_WSIs=visual_count,
        completion_policy='v16_3t_optional_technical_visual_review.1',
        final_completion_requires_356_actual_image_reviews=False,
        final_completion_requires_356_verified_atlas_delivery_and_registered_cleanup=True,
        independent_completion_closures=closures)
    encoded = json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False).encode() + b"\n"
    with ctx.budget.artifact(base / "summary_verification.json", len(encoded) + 65536) as stream:
        stream.write(encoded)
    return report
