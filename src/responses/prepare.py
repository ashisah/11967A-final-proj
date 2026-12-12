"""Materialize only frozen train/validation messages as grounded response pairs."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from datetime import datetime, timezone

from ..common import ROOT, config as source_config, digest, normalized, sha256, write_csv, write_json, write_jsonl
from ..data_access import load_split
from .data import read_config
from .grounding import INTENT_GROUP, REFERENCE_VERSION, author_reference, simulate_context


def join_selected_source_rows(rows, path):
    """Stream the CSV; return source responses for requested development IDs only."""
    wanted = {eid for row in rows for eid in row["source_example_ids"]}
    selected = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for index, raw in enumerate(csv.DictReader(handle), 1):
            eid = f"bitext-{index:05d}"
            if eid in wanted:
                selected[eid] = dict(raw, source_row=index)
    if set(selected) != wanted:
        raise ValueError("Some requested development source IDs are absent from the pinned CSV")
    for row in rows:
        raw = selected[row["example_id"]]
        if raw["source_row"] != row["source_row"] or raw["instruction"] != row["instruction"] or raw["intent"] != row["label"]:
            raise ValueError(f"Canonical source mismatch: {row['example_id']}")
        for eid in row["source_example_ids"]:
            if selected[eid]["intent"] != row["label"] or normalized(selected[eid]["instruction"]) != normalized(row["instruction"]):
                raise ValueError(f"Exact-copy lineage mismatch: {eid}")
    return selected


def reference_quality_errors(text, context):
    """Limited independent proxies; human assessment is reported separately."""
    errors = []
    if not text.strip():
        errors.append("empty_reference")
    if re.search(r"\bI(?:'ve| have)?\s+(?:just\s+)?(?:cancelled|canceled|refunded|transferred|submitted|issued|processed)\b", text, re.I):
        errors.append("unsupported_first_person_completed_action")
    if "{{" in text or "}}" in text:
        errors.append("unresolved_output_placeholder")
    known_dates = {context["snapshot_as_of"][:10]}
    for obj in [context.get("order"), context.get("refund")]:
        if obj:
            known_dates.update(v for k, v in obj.items() if v and (k.endswith("_at") or k.endswith("_date")))
    if set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)) - known_dates:
        errors.append("unsupported_iso_date")
    known_ids = set(context["placeholder_bindings"].values())
    if context["order"]:
        known_ids.add(context["order"]["order_id"])
    if set(re.findall(r"\bHL-\d+\b", text)) - known_ids:
        errors.append("unsupported_order_id")
    return errors


def prepare_record(row, split, raw, cfg, policy):
    context = simulate_context(row["instruction"], row["group_id"], split, cfg, policy)
    variant = int(digest(row["example_id"] + ":reference")[:8], 16) % 3
    response, workflow = author_reference(row["label"], context, policy, variant)
    errors = reference_quality_errors(response, context)
    if errors:
        raise ValueError(f"Reference failed independent checks: {row['example_id']}: {errors}")
    variants = {digest(raw[eid]["response"]) for eid in row["source_example_ids"]}
    source_response = raw[row["example_id"]]["response"]
    quality = []
    if len(variants) > 1:
        quality.append("source_exact_copies_have_different_responses")
    if not source_response.strip():
        quality.append("source_response_empty")
    return {
        "example_id": row["example_id"], "group_id": row["group_id"], "split": split,
        "instruction": row["instruction"], "gold_intent": row["label"], "gold_specialist": INTENT_GROUP[row["label"]],
        "reference_response": response, "source_response": source_response,
        "source_example_ids": row["source_example_ids"], "reference_source_id": row["example_id"],
        "source_response_variant_count": len(variants), "flags": row["flags"], "flag_codes": row["flag_codes"],
        "allowed_context": context, "response_quality_flags": quality,
        "response_dataset_version": cfg["dataset_version"], "policy_version": policy["policy_id"],
        "reference_provenance": {"method": "deterministic_human_readable_templates", "version": REFERENCE_VERSION, "variant": variant, "independent_heuristic_checks_passed": True, "human_review": "pending"},
        "scenario_provenance": {"seed": cfg["seed"], "context_assignment_uses_gold_intent": False, "seed_key": "split + duplicate_group_id"},
        "expected_workflow": workflow,
        "expected_facts": {"order_status": context["order"]["status"] if context["order"] else None, "refund_status": context["refund"]["status"] if context["refund"] else None},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/responses/data.v1.json")
    args = parser.parse_args()
    cfg = read_config(args.config)
    if cfg["development_splits"] != ["train", "validation"]:
        raise ValueError("Only train/validation response materialization is implemented before final lock")
    source = source_config()
    csv_path = ROOT / "data/raw" / source["filename"]
    if sha256(csv_path) != source["sha256"]:
        raise ValueError("Raw CSV checksum mismatch")
    policy_path, contract_path = ROOT / cfg["policy_file"], ROOT / cfg["contract_file"]
    policy = json.loads(policy_path.read_text())
    frozen = json.loads((ROOT / "data/splits/manifest.json").read_text())
    for name, key in [("configs/data.json", "config_sha256"), ("configs/intents.json", "taxonomy_sha256")]:
        if sha256(ROOT / name) != frozen[key]:
            raise ValueError(f"Frozen source configuration changed: {name}")
    splits = {name: load_split(name) for name in cfg["development_splits"]}
    if {r["group_id"] for r in splits["train"]} & {r["group_id"] for r in splits["validation"]}:
        raise ValueError("Training/validation duplicate groups overlap")
    joined = join_selected_source_rows([r for rows in splits.values() for r in rows], csv_path)
    base = ROOT / cfg["output_dir"]
    result = {name: [prepare_record(row, name, joined, cfg, policy) for row in rows] for name, rows in splits.items()}
    review = []
    stats = {}
    for name, rows in result.items():
        write_jsonl(base / f"{name}.jsonl", rows, frozen=True)
        stats[name] = {"examples": len(rows), "intent_counts": dict(sorted(Counter(r["gold_intent"] for r in rows).items())),
                       "specialist_counts": dict(sorted(Counter(r["gold_specialist"] for r in rows).items())),
                       "workflow_counts": dict(sorted(Counter(r["expected_workflow"] for r in rows).items())),
                       "order_states": dict(sorted(Counter(r["expected_facts"]["order_status"] or "unavailable" for r in rows).items())),
                       "response_quality_flags": dict(sorted(Counter(f for r in rows for f in r["response_quality_flags"]).items()))}
        for label in sorted(INTENT_GROUP):
            candidates = [r for r in rows if r["gold_intent"] == label]
            ordered = sorted(candidates, key=lambda r: digest(f"{cfg['seed']}:{r['example_id']}:review"))
            review.extend(ordered[:cfg["review_examples_per_intent"]])
    write_jsonl(base / "review_samples.jsonl", review, frozen=True)
    write_json(base / "audit.json", {"statistics": stats, "test_materialized": False, "reference_human_review": "pending", "source_response_is_primary_target": False,
                                   "limitations": ["Synthetic policy, states, and template-authored targets.", "Heuristics are limited proxies; they are not human ratings.", "A single-policy benchmark cannot establish real customer or cross-company generalization."]}, frozen=True)
    input_paths = [csv_path, policy_path, contract_path, ROOT / args.config, ROOT / "data/splits/manifest.json", ROOT / "src/responses/grounding.py", ROOT / "src/responses/prepare.py"]
    # Later token/training audits are not source-dataset outputs.
    outputs = [base / name for name in ["audit.json", "review_samples.jsonl", "train.jsonl", "validation.jsonl"]]
    manifest = {"version": cfg["dataset_version"], "classification_manifest_sha256": sha256(ROOT / "data/splits/manifest.json"),
                "policy_id": policy["policy_id"], "reference_version": REFERENCE_VERSION, "seed": cfg["seed"],
                "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in input_paths},
                "outputs_sha256": {p.name: sha256(p) for p in outputs}, "counts": {name: len(rows) for name, rows in result.items()},
                "test_materialized": False, "target_authoring": "deterministic audited rule templates; human spot review pending"}
    write_json(base / "manifest.json", manifest, frozen=True)
    summary_rows = [{"intent": label, **{name: stats[name]["intent_counts"][label] for name in result}} for label in sorted(INTENT_GROUP)]
    write_csv(ROOT / "reports/audit/response_counts.csv", summary_rows, ["intent", "train", "validation"])
    print(json.dumps({"output": str(base), "counts": manifest["counts"], "training_specialists": stats["train"]["specialist_counts"], "human_review": "pending", "test_materialized": False}, indent=2))


if __name__ == "__main__":
    main()
