"""Audit all raw labels and select reproducible pre-split review examples."""
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone

from .common import FLAG_NAMES, ROOT, config, digest, intents, normalized, raw_rows, record_run, write_csv, write_json, write_jsonl

EXCLUSION_REASONS = {
    "check_cancellation_fee": "Cancellation pricing, outside the 12-intent routing scope.",
    "contact_customer_service": "General support contact, distinct from explicit human-agent routing.",
    "set_up_shipping_address": "Initial address setup, distinct from modifying an existing address.",
    "review": "Product/service reviews, distinct from complaint handling.",
    "newsletter_subscription": "Newsletter subscription, outside fulfillment routing scope.",
}


def main():
    started = datetime.now(timezone.utc)
    rows, cfg, taxonomy = raw_rows(), config(), intents()
    grouped, text_groups = defaultdict(list), defaultdict(list)
    for row in rows:
        grouped[row["intent"]].append(row)
        if normalized(row["instruction"]):
            text_groups[normalized(row["instruction"])].append(row)
    if set(taxonomy) - set(grouped):
        raise ValueError(f"Configured labels absent from source: {set(taxonomy) - set(grouped)}")
    audit, mapping, samples = [], [], []
    for label, examples in sorted(grouped.items()):
        counts = Counter(normalized(r["instruction"]) for r in examples if normalized(r["instruction"]))
        flags = Counter(c for r in examples for c in set(r["flags"]) if not c.isspace())
        audit.append({
            "intent": label, "count": len(examples), "category_count": len({r["category"] for r in examples}),
            "missing_instruction_count": sum(not normalized(r["instruction"]) for r in examples),
            "duplicate_count": sum(n - 1 for n in counts.values()),
            "cross_label_exact_rows": sum(len({x["intent"] for x in text_groups[normalized(r["instruction"])]}) > 1 for r in examples if normalized(r["instruction"])),
            "flag_distribution": json.dumps(dict(sorted(flags.items())), sort_keys=True),
        })
        included = label in taxonomy
        mapping.append({"dataset_label": label, "project_label": label if included else "", "include": included,
                        "reason": "Exact source label retained; operational definition in configs/intents.json." if included else EXCLUSION_REASONS.get(label, "Account, invoice, or payment workflow outside fulfillment routing scope.")})
        if included:
            ordered = sorted(examples, key=lambda r: digest(f"{cfg['seed']}:{r['example_id']}"))
            samples.extend({k: r[k] for k in ["example_id", "instruction", "intent", "category", "flags"]} for r in ordered[:cfg["review_examples_per_intent"]])
    summary = {
        "rows": len(rows), "intents": len(grouped), "categories": dict(sorted(Counter(r["category"] for r in rows).items())),
        "missing_fields": {field: sum(not r[field].strip() for r in rows) for field in ["instruction", "intent", "category", "flags", "response"]},
        "normalized_exact_duplicate_rows": sum(len(v) - 1 for v in text_groups.values()),
        "cross_label_exact_groups": sum(len({r["intent"] for r in v}) > 1 for v in text_groups.values()),
        "flag_counts": dict(sorted(Counter(c for r in rows for c in set(r["flags"]) if not c.isspace()).items())),
        "unknown_flag_codes": sorted({c for r in rows for c in r["flags"] if not c.isspace()} - set(FLAG_NAMES)),
        "flag_code_definitions": FLAG_NAMES, "selected_raw_rows": sum(r["intent"] in taxonomy for r in rows),
        "reviewed_sample_count": len(samples),
        "review_policy": "Review samples and their entire duplicate components must go to training or quarantine, never validation or test.",
        "duplicate_count_definition": "Extra rows beyond first normalized instruction within each intent.",
    }
    base = ROOT / "reports/audit"
    paths = [base / p for p in ["intent_audit.csv", "intent_mapping.csv", "raw_summary.json", "review_samples.jsonl"]]
    write_csv(paths[0], audit, list(audit[0]))
    write_csv(paths[1], mapping, list(mapping[0]))
    write_json(paths[2], summary)
    write_jsonl(paths[3], samples, frozen=True)
    record_run("inspect", started, paths)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
