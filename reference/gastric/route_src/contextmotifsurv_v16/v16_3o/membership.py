"""Explicit frozen selection and exact host status contract; no cell colors."""
from pathlib import Path
import json

STEP_PX = 448
WINDOW_PX = 896
NAMESPACE = "v16_3o_fixed_baseline_motif_catalogue_v1"
SELECTION_SCHEMA = "v16_3o_explicit_frozen_host_selection_v1"


def selection_manifest(selection_id, *, locus_keys=(), type_keys=(), rules=(), wsi_id=None):
    return {"schema": SELECTION_SCHEMA, "selection_id": str(selection_id), "frozen": True,
            "catalogue_namespace": NAMESPACE, "wsi_id": wsi_id,
            "locus_keys": list(locus_keys), "type_keys": list(type_keys), "rules": list(rules),
            "formal_primary_adoption": False}


def read_selection(value):
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    if not isinstance(value, dict) or value.get("schema") != SELECTION_SCHEMA:
        raise ValueError("an explicit versioned frozen selection manifest is required")
    if value.get("frozen") is not True or not value.get("selection_id"):
        raise ValueError("selection must explicitly be frozen and identified")
    if value.get("catalogue_namespace") != NAMESPACE:
        raise ValueError("selection catalogue version mismatch")
    if any(k not in value for k in ("locus_keys", "type_keys", "rules")):
        raise ValueError("selection sets must be explicit, including empty sets")
    for rule in value["rules"]:
        if rule.get("view") not in ("contact_only", "proximity_only", "typed_union") or rule.get("node_count") not in (2, 3):
            raise ValueError("invalid frozen diagnostic rule")
    return value


def selected_memberships(members, manifest):
    keys, types = set(manifest["locus_keys"]), set(manifest["type_keys"])
    groups = {(r["view"], r["node_count"]) for r in manifest["rules"]}
    return [m for m in members if m["locus_key"] in keys or m["type_key"] in types
            or (m["view"], m["node_count"]) in groups]


class MembershipQuery:
    def query_selected_primary_host(self, x_um, y_um, frozen_selection_manifest=None):
        queried = self.query_memberships(x_um, y_um)
        support_status = queried["status"]
        base = {"host": None, "memberships": [], "support_status": support_status,
                "parent_id": queried.get("region_id"), "catalogue_namespace": NAMESPACE}
        # Invalid support and incomplete source take precedence over selection.
        if support_status in ("invalid_support", "input_unknown"):
            return dict(base, status=support_status, reason=queried.get("reason", support_status))
        manifest = read_selection(frozen_selection_manifest)
        if manifest is None:
            return dict(base, status="primary_context_not_frozen")
        wsi = getattr(self.support, "task", {}).get("wsi_id")
        if manifest.get("wsi_id") is not None and manifest["wsi_id"] != wsi:
            raise ValueError("selection WSI does not match query")
        chosen = selected_memberships(queried["memberships"], manifest)
        base.update(selection_id=manifest["selection_id"], memberships=chosen)
        if not chosen:
            return dict(base, status="unassigned")
        if len(chosen) > 1:
            return dict(base, status="ambiguous")
        host = dict(chosen[0], catalogue_namespace=NAMESPACE, wsi_id=wsi,
                    owner_version="actual_parent_set_view_relation_anchor_locus_v1")
        return dict(base, status="assigned", host=host)
