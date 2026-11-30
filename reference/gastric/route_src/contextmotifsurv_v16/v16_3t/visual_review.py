"""Explicit image-view attestations outside immutable scientific WSI results.

Numeric verification and file hashes cannot establish that somebody looked at
an image. Only a caller who actually viewed every listed PNG may publish an
explicit author attestation. This module never renders, views or scores images.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import time

from .budget import NS, now
from .replay import BR, file_hash
from .setup import json_artifact

SCHEMA = "v16_3t_external_actual_image_review.1"
DIRECT_METHODS = {"agent_direct_view_image", "human_direct_image_inspection"}


def _read_bound(path):
    payload = Path(path).read_bytes()
    return json.loads(payload), {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest()}


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(label + " must be explicit nonempty text")
    return value


def _time(value):
    try:
        observed = datetime.fromisoformat(value)
        if observed.tzinfo is None or (observed - datetime.now(timezone.utc)).total_seconds() > 300:
            raise ValueError
    except (TypeError, ValueError) as error:
        raise ValueError("view timestamp must be an explicit aware past UTC timestamp") from error
    return value


def atlas_images(ctx):
    """List the exact completed PNGs to view; returned data does not grant a pass."""
    atlas = ctx.result_dir / "atlas"
    complete, atlas_binding = _read_bound(atlas / "complete.json")
    delivery, delivery_binding = _read_bound(ctx.result_dir / "verification/delivery_complete.json")
    if (complete.get("status") != "complete" or complete.get("wsi_id") != ctx.wsi_id
            or complete.get("namespace") != NS or delivery.get("status") != "complete"
            or delivery.get("passed") is not True or delivery.get("wsi_id") != ctx.wsi_id
            or delivery.get("atlas_complete_sha256") != atlas_binding["sha256"]):
        raise ValueError("actual image review requires completed independently checked atlas")
    expected = {name: digest for name, digest in complete["files"].items() if name.endswith(".png")}
    if (not expected or "whole_slide.png" not in expected
            or any(Path(name).name != name for name in expected)
            or set(expected) != {path.name for path in atlas.glob("*.png")}):
        raise ValueError("atlas PNG files differ from its complete manifest")
    images = {}
    for name, digest in sorted(expected.items()):
        path = atlas / name
        if path.is_symlink() or file_hash(path) != digest:
            raise ValueError("atlas PNG changed before actual image review: " + name)
        images[name] = {"path": str(path), "sha256": digest, "size_bytes": path.stat().st_size}
    return {"wsi_id": ctx.wsi_id, "images": images,
            "atlas_complete": atlas_binding, "independent_numeric_delivery": delivery_binding,
            "actual_image_review_performed_by_this_listing": False}


def _check_record(record, evidence):
    if (record.get("schema") != SCHEMA or record.get("namespace") != NS
            or record.get("wsi_id") != evidence["wsi_id"]
            or record.get("status") != "complete" or record.get("technical_visual_review_passed") is not True
            or record.get("direct_image_inspection_performed") is not True
            or record.get("pathology_semantics_review_performed") is not False
            or record.get("automatic_programmatic_pass") is not False
            or record.get("atlas_complete") != evidence["atlas_complete"]
            or record.get("independent_numeric_delivery") != evidence["independent_numeric_delivery"]):
        raise ValueError("actual visual review not complete or its scientific bindings changed")
    author = record.get("author", {})
    if author.get("kind") not in {"agent", "human"}:
        raise ValueError("actual visual review requires a named agent or human author")
    _text(author.get("identifier"), "review author")
    _time(record.get("review_UTC"))
    observations = record.get("observations")
    if not isinstance(observations, list) or not observations:
        raise ValueError("actual visual review needs explicit observations")
    for observation in observations:
        _text(observation, "review observation")
    reviewed = record.get("images", {})
    if set(reviewed) != set(evidence["images"]):
        raise ValueError("actual visual review must cover every true PNG, including overview")
    method = record.get("review_method")
    if method in DIRECT_METHODS:
        expected_kind = "agent" if method == "agent_direct_view_image" else "human"
        if author["kind"] != expected_kind:
            raise ValueError("author kind and image-view method differ")
        for name, item in reviewed.items():
            if item.get("sha256") != evidence["images"][name]["sha256"]:
                raise ValueError("reviewed image digest differs: " + name)
            _time(item.get("viewed_UTC"))
            _text(item.get("observation"), "per-image observation for " + name)
    elif method == "adopt_recorded_BR_direct_view_image_review":
        _check_old_br(record, evidence)
    else:
        raise ValueError("only direct actual image inspection can pass this gate")


def _check_old_br(record, evidence):
    if evidence["wsi_id"] != BR:
        raise ValueError("historical review adoption is allowed only for the known BR receipt")
    source = record.get("historical_review", {})
    expected_path = Path(evidence["atlas_complete"]["path"]).parent / "author_visual_review.json"
    if source.get("path") != str(expected_path):
        raise ValueError("historical BR review path differs")
    old, source_binding = _read_bound(expected_path)
    atlas, _ = _read_bound(evidence["atlas_complete"]["path"])
    if (source_binding != source or atlas.get("visual_author_review_sha256") != source["sha256"]
            or atlas["files"].get("author_visual_review.json") != source["sha256"]
            or old.get("status") != "complete" or old.get("technical_visual_review_passed") is not True
            or old.get("pathology_semantics_review_performed") is not False
            or old.get("review_method") != "agent direct view_image inspection of all 8 rendered images"
            or len(evidence["images"]) != 8
            or old.get("images") != {name: v["sha256"] for name, v in evidence["images"].items()}
            or record.get("observations") != old.get("observations")
            or record.get("review_UTC") != old.get("UTC")
            or record.get("images") != {name: {"sha256": digest} for name, digest in old["images"].items()}):
        raise ValueError("known actual BR review, original images or observations changed")


def require_visual_review(ctx):
    """Read-only gate. Missing or invalid review raises; it never creates one."""
    path = ctx.manifest_dir / "visual_review.json"
    if path.is_symlink():
        raise ValueError("visual review receipt must be a regular external manifest file")
    record, receipt = _read_bound(path)
    evidence = atlas_images(ctx)
    _check_record(record, evidence)
    return {"passed": True, "wsi_id": ctx.wsi_id, "images_reviewed": len(record["images"]),
            "review_method": record["review_method"], "author": record["author"],
            "receipt": receipt, "pathology_semantics_review_performed": False}


def visual_review_status(ctx):
    """Progress status only: pending/invalid reviews never stop tile production."""
    try:
        return {"status": "complete", **require_visual_review(ctx)}
    except FileNotFoundError:
        return {"status": "pending_actual_image_review", "passed": False, "wsi_id": ctx.wsi_id}
    except (ValueError, KeyError, TypeError) as error:
        return {"status": "invalid_actual_image_review", "passed": False, "wsi_id": ctx.wsi_id,
                "reason": str(error)}


def _publish(ctx, record, evidence):
    _check_record(record, evidence)
    path = ctx.manifest_dir / "visual_review.json"
    if path.exists():
        current, _ = _read_bound(path)
        if current != record:
            raise ValueError("visual review receipt exists; do not overwrite historical author evidence")
        return require_visual_review(ctx)
    json_artifact(ctx, path, record)
    return require_visual_review(ctx)


def record_visual_review(ctx, *, author, reviewed_images, observations, review_method,
                         direct_image_inspection_performed, technical_visual_review_passed,
                         review_UTC, tool_evidence=None):
    """Record explicit actual views; never call from an automatic atlas loop.

    Each reviewed_images[name] must contain the SHA actually viewed, an aware
    viewed_UTC and a per-image observation written by the reviewer. Passing true
    here is an author attestation, not a programmatic inference from hashes.
    """
    if review_method not in DIRECT_METHODS or direct_image_inspection_performed is not True:
        raise ValueError("author must explicitly attest direct inspection of every image")
    evidence = atlas_images(ctx)
    record = {"schema": SCHEMA, "namespace": NS, "wsi_id": ctx.wsi_id, "UTC": now(),
              "review_UTC": review_UTC, "status": "complete" if technical_visual_review_passed else "failed",
              "author": author, "review_method": review_method, "images": reviewed_images,
              "observations": observations, "tool_evidence": tool_evidence,
              "direct_image_inspection_performed": True,
              "technical_visual_review_passed": technical_visual_review_passed,
              "pathology_semantics_review_performed": False, "automatic_programmatic_pass": False,
              "atlas_complete": evidence["atlas_complete"],
              "independent_numeric_delivery": evidence["independent_numeric_delivery"]}
    if technical_visual_review_passed is not True:
        failure = ctx.manifest_dir / "visual_review_attempts" / ("failed_" + str(time.time_ns()) + ".json")
        json_artifact(ctx, failure, record)
        return {"passed": False, "status": "failed_actual_image_review", "receipt": str(failure)}
    return _publish(ctx, record, evidence)


def adopt_existing_br_review(ctx):
    """Bind the already performed eight-image BR inspection, without re-view claims."""
    if ctx.wsi_id != BR:
        raise ValueError("only the known already-viewed BR atlas has a historical adoption path")
    evidence = atlas_images(ctx)
    old, source = _read_bound(ctx.result_dir / "atlas/author_visual_review.json")
    record = {"schema": SCHEMA, "namespace": NS, "wsi_id": BR, "UTC": now(),
              "review_UTC": old["UTC"], "status": "complete",
              "author": {"kind": "agent", "identifier": "original recorded BR atlas image-review agent",
                         "identity_limit": "original receipt records agent method without canonical agent name"},
              "review_method": "adopt_recorded_BR_direct_view_image_review",
              "historical_review": source, "images": {name: {"sha256": digest} for name, digest in old["images"].items()},
              "observations": old["observations"], "direct_image_inspection_performed": True,
              "technical_visual_review_passed": True, "pathology_semantics_review_performed": False,
              "automatic_programmatic_pass": False, "new_image_inspection_claimed": False,
              "atlas_complete": evidence["atlas_complete"],
              "independent_numeric_delivery": evidence["independent_numeric_delivery"]}
    existing = ctx.manifest_dir / "visual_review.json"
    if existing.exists():
        return require_visual_review(ctx)
    return _publish(ctx, record, evidence)
