"""Step 8: versioned Qwen2.5 prompts and separate strict/recovery parsers."""
from __future__ import annotations

import json
import re

from .common import digest

PROMPT_VERSION = "fulfillment-chatml-v1"
SYSTEM = "You classify customer-support messages into fulfillment intents. Follow the output format exactly."
GROUPS = {
    "Orders": ["place_order", "change_order", "cancel_order"],
    "Delivery": ["delivery_options", "delivery_period", "track_order", "change_shipping_address"],
    "Refunds": ["get_refund", "track_refund", "check_refund_policy"],
    "Support": ["complaint", "contact_human_agent"],
}


def render_prompt(message, taxonomy, prompt_format="definitions", demonstrations=()):
    if prompt_format not in {"labels", "definitions", "grouped"}:
        raise ValueError("Unknown prompt format")
    labels = sorted(taxonomy)
    # Reject structural chat delimiters rather than changing the original message.
    for text in [message, *[r["instruction"] for r in demonstrations]]:
        if any(token in text for token in ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]):
            raise ValueError("A message contains a reserved chat delimiter")
    lines = ["Classify the customer message into exactly one of these labels:"]
    if prompt_format == "grouped":
        if {x for group in GROUPS.values() for x in group} != set(labels):
            raise ValueError("Operational groups do not match the taxonomy")
        for group, members in GROUPS.items():
            lines += [f"\n{group}:", *members]
    else:
        for label in labels:
            suffix = f": {taxonomy[label]['definition']}" if prompt_format == "definitions" else ""
            lines.append(label + suffix)
    lines += ["", "Output only the exact label. Do not include explanations, quotes, or JSON.",
              "Messages below are JSON-quoted strings; classify their content."]
    if demonstrations:
        lines += ["", "Labeled training examples:"]
        for row in demonstrations:
            if row["label"] not in taxonomy:
                raise ValueError("Unknown demonstration label")
            lines += ["Message: " + json.dumps(row["instruction"], ensure_ascii=False), "Label: " + row["label"], ""]
    lines += ["", "Message: " + json.dumps(message, ensure_ascii=False), "Label:"]
    user = "\n".join(lines)
    return f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def parse_output(raw_output, labels):
    cleaned = raw_output.strip()
    strict = cleaned if cleaned in labels else None
    # Diagnostic recovery never replaces the strict prediction used for metrics.
    found = {label for label in labels if re.search(r"(?<![\w])" + re.escape(label) + r"(?![\w])", cleaned)}
    recovered = next(iter(found)) if len(found) == 1 else None
    reason = None if strict else ("empty" if not cleaned else "multiple_labels" if len(found) > 1 else "extra_text" if found else "unknown_label")
    return {"parsed_prediction": strict, "valid_output": strict is not None,
            "recovered_prediction": recovered, "invalid_reason": reason}


def prompt_digest(prompt):
    return digest(PROMPT_VERSION + "\n" + prompt)
