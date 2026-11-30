"""Bounded reconciliation of the five registered early-source SHA differences."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Any

import pandas as pd

from .common import sha256_file, write_json_new, write_tsv_new


SOURCE_ITEMS: tuple[dict[str, str], ...] = (
    {
        "registration": "v16_2_input_acquisition_v2",
        "path": "src/contextmotifsurv_v16/v16_2/pipeline.py",
        "historical_sha256": "95e025af31577452c7369c38a4d173489c6b7eaa222ede23f194971ea5c8e42a",
        "current_sha256": "38bd1ba6b5b693bcee59a245caf7d3da22d2204e3bdda4255f809572b5b13c05",
    },
    {
        "registration": "v16_2_input_acquisition_v2",
        "path": "scripts/v16_2_run.py",
        "historical_sha256": "d6d2f6b940d5a3f0402cf0e312559bb3034819e268d7ab0d6b2bfdbb3622ee99",
        "current_sha256": "57a717e55a50f3c796546541472ee0e9b42e5ad9bab7b5d5353c2c035179d1bc",
    },
    {
        "registration": "v16_2_input_acquisition_v2",
        "path": "scripts/v16_2_verify.py",
        "historical_sha256": "e07b6104fceebef52185b6f945f6e9330fffced5e175b9a96b881c63ea3e3662",
        "current_sha256": "0c9ddf535f79637ec2ad8487b0f974aa7e99a43d8ca59c7140faad38f875524a",
    },
    {
        "registration": "v16_2_encoder_v3",
        "path": "scripts/v16_2_run.py",
        "historical_sha256": "1bce39f7a72900cba78572b97558de0cf9a53f6696d5ed9eb9efab0c9cf47109",
        "current_sha256": "57a717e55a50f3c796546541472ee0e9b42e5ad9bab7b5d5353c2c035179d1bc",
    },
    {
        "registration": "v16_2_encoder_v3",
        "path": "scripts/v16_2_verify.py",
        "historical_sha256": "9c67136fe67240f0a28dbf5c92a178725fb45c22ffd112e8e566b6b3b15db28e",
        "current_sha256": "0c9ddf535f79637ec2ad8487b0f974aa7e99a43d8ca59c7140faad38f875524a",
    },
)


def _event_type(raw_line: bytes) -> str:
    try:
        value = json.loads(raw_line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return "non_json_text"
    if not isinstance(value, dict):
        return "json_non_object"
    payload = value.get("payload")
    if isinstance(payload, dict):
        return str(payload.get("type", value.get("type", "json_object")))
    return str(value.get("type", "json_object"))


def reconcile_source_history(
    *, root: Path, search_corpus_path: Path, result_dir: Path, provenance_dir: Path
) -> dict[str, Any]:
    """Search only the preregistered corpus; never expand the filesystem scope."""
    corpus = pd.read_csv(search_corpus_path, sep="\t")
    required = {"scope", "path", "sha256", "size_bytes"}
    if not required.issubset(corpus.columns):
        raise RuntimeError(f"invalid source search corpus columns: {list(corpus.columns)}")
    corpus_checks: list[dict[str, Any]] = []
    for row in corpus.itertuples(index=False):
        path = Path(row.path)
        current = sha256_file(path)
        corpus_checks.append(
            {
                "scope": row.scope,
                "path": str(path),
                "registered_sha256": row.sha256,
                "observed_sha256": current,
                "matched": current == row.sha256,
                "size_bytes": path.stat().st_size,
            }
        )
    if not all(item["matched"] for item in corpus_checks):
        raise RuntimeError("source-history corpus changed after preregistration")

    exact_rows: list[dict[str, Any]] = []
    for item in SOURCE_ITEMS:
        matched = corpus.loc[corpus.sha256.eq(item["historical_sha256"])]
        for row in matched.itertuples(index=False):
            exact_rows.append(
                {
                    "registration": item["registration"],
                    "target_path": item["path"],
                    "historical_sha256": item["historical_sha256"],
                    "matched_path": row.path,
                    "matched_scope": row.scope,
                }
            )

    target_terms = sorted(
        {
            "v16_2_global_tissue_development_v1",
            *(item["historical_sha256"] for item in SOURCE_ITEMS),
            *(item["path"] for item in SOURCE_ITEMS),
        }
    )
    hit_rows: list[dict[str, Any]] = []
    searchable_suffixes = {".jsonl", ".json", ".log", ".txt", ".diff", ".patch", ".py", ".yaml", ".yml"}
    for row in corpus.itertuples(index=False):
        path = Path(row.path)
        if path.suffix.lower() not in searchable_suffixes or path.stat().st_size > 32 * 1024 * 1024:
            continue
        try:
            with path.open("rb") as stream:
                for line_number, raw in enumerate(stream, start=1):
                    matches = [term for term in target_terms if term.encode("utf-8") in raw]
                    if not matches:
                        continue
                    target_path_matches = sorted(
                        item["path"] for item in SOURCE_ITEMS if item["path"].encode("utf-8") in raw
                    )
                    hash_matches = sorted(
                        item["historical_sha256"]
                        for item in SOURCE_ITEMS
                        if item["historical_sha256"].encode("ascii") in raw
                    )
                    hit_rows.append(
                        {
                            "scope": row.scope,
                            "source_path": str(path),
                            "line_number": line_number,
                            "event_type": _event_type(raw),
                            "target_path_matches": "|".join(dict.fromkeys(target_path_matches)),
                            "historical_hash_matches": "|".join(dict.fromkeys(hash_matches)),
                            "run_id_present": "v16_2_global_tissue_development_v1" in matches,
                            "line_size_bytes": len(raw),
                        }
                    )
        except (OSError, UnicodeError) as error:
            hit_rows.append(
                {
                    "scope": row.scope,
                    "source_path": str(path),
                    "line_number": -1,
                    "event_type": "read_error",
                    "target_path_matches": "",
                    "historical_hash_matches": "",
                    "run_id_present": False,
                    "line_size_bytes": 0,
                    "error": f"{type(error).__name__}: {error}",
                }
            )

    exact_frame = pd.DataFrame(
        exact_rows,
        columns=["registration", "target_path", "historical_sha256", "matched_path", "matched_scope"],
    )
    hit_frame = pd.DataFrame(
        hit_rows,
        columns=[
            "scope",
            "source_path",
            "line_number",
            "event_type",
            "target_path_matches",
            "historical_hash_matches",
            "run_id_present",
            "line_size_bytes",
            "error",
        ],
    )
    write_tsv_new(result_dir / "source_exact_byte_matches.tsv", exact_frame)
    write_tsv_new(result_dir / "source_session_and_log_hit_index.tsv", hit_frame)
    write_json_new(result_dir / "source_search_corpus_verification.json", corpus_checks)

    recovered_dir = provenance_dir / "recovered_exact_bytes"
    recovered_manifest: list[dict[str, Any]] = []
    for index, row in enumerate(exact_rows):
        source = Path(row["matched_path"])
        destination = recovered_dir / f"item{index + 1:02d}_{row['historical_sha256']}_{Path(row['target_path']).name}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        shutil.copyfile(source, destination)
        recovered_manifest.append(
            {
                **row,
                "recovered_copy": str(destination.relative_to(root)),
                "recovered_copy_sha256": sha256_file(destination),
            }
        )
    write_json_new(provenance_dir / "recovered_exact_bytes_manifest.json", recovered_manifest)

    outcomes: list[dict[str, Any]] = []
    for item in SOURCE_ITEMS:
        matching = [row for row in recovered_manifest if row["historical_sha256"] == item["historical_sha256"]]
        related_hits = hit_frame.loc[
            hit_frame.target_path_matches.fillna("").str.contains(item["path"], regex=False)
            | hit_frame.historical_hash_matches.fillna("").str.contains(item["historical_sha256"], regex=False)
        ]
        if matching:
            status = "exact_historical_bytes_located_and_sha_matched"
            evidence = matching[0]["recovered_copy"]
        elif len(related_hits):
            status = "trace_mentions_located_full_historical_bytes_not_yet_reconstructed"
            evidence = "results source_session_and_log_hit_index.tsv"
        else:
            status = "historical_bytes_not_located_in_registered_search_scope"
            evidence = "no exact byte match or targeted trace hit"
        outcomes.append(
            {
                **item,
                "current_observed_sha256": sha256_file(root / item["path"]),
                "status": status,
                "exact_match_count": len(matching),
                "targeted_trace_hit_count": int(len(related_hits)),
                "evidence": evidence,
                "historical_sha_overwritten": False,
            }
        )
    write_tsv_new(result_dir / "source_history_outcomes_initial.tsv", pd.DataFrame(outcomes))
    summary = {
        "items": len(SOURCE_ITEMS),
        "exact_historical_byte_matches": sum(bool(item["exact_match_count"]) for item in outcomes),
        "items_with_targeted_trace_hits": sum(bool(item["targeted_trace_hit_count"]) for item in outcomes),
        "corpus_files": len(corpus),
        "corpus_scopes": corpus.groupby("scope").size().astype(int).to_dict(),
        "targeted_hit_rows": len(hit_frame),
        "search_scope_expanded_after_registration": False,
        "hash_bruteforce_used": False,
        "unrelated_session_content_extracted": False,
        "outcomes": outcomes,
    }
    write_json_new(result_dir / "source_history_initial_summary.json", summary)
    return summary

