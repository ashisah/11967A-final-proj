"""Group exact/lexical near duplicates across ALL source intents before filtering."""
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .common import ROOT, config, digest, intents, normalized, raw_rows, read_jsonl, record_run, write_csv, write_json, write_jsonl


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, value):
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left, right):
        left, right = self.find(left), self.find(right)
        self.parent[max(left, right)] = min(left, right)


def near_edges(texts, threshold, batch_size=128, progress=False, tfidf=None):
    """Exhaustive sparse cosine search; no approximate index or dense NxN matrix."""
    if len(texts) < 2:
        return
    options = dict(tfidf or {"analyzer": "char_wb", "ngram_range": [3, 5], "lowercase": False, "norm": "l2", "dtype": "float64"})
    options["ngram_range"] = tuple(options["ngram_range"])
    options["dtype"] = np.dtype(options["dtype"]).type
    matrix = TfidfVectorizer(**options).fit_transform(texts)
    transpose = matrix.T.tocsc()
    for start in range(0, len(texts), batch_size):
        scores = (matrix[start:start + batch_size] @ transpose).tocoo()
        keep = (scores.data >= threshold) & (scores.col > scores.row + start)
        for left, right, score in zip(scores.row[keep] + start, scores.col[keep], scores.data[keep]):
            yield int(left), int(right), float(min(1.0, score))
        if progress and (start // batch_size) % 25 == 0:
            print(f"Compared {min(start + batch_size, len(texts))}/{len(texts)} unique instructions", flush=True)


def build_groups(rows, threshold, batch_size=128, progress=False, tfidf=None):
    buckets = defaultdict(list)
    invalid = []
    for row in rows:
        if not all(row[field].strip() for field in ["instruction", "intent", "category"]):
            invalid.append(row)
        else:
            buckets[normalized(row["instruction"])].append(row)
    texts = sorted(buckets)
    uf = UnionFind(len(texts))
    edges = []
    for left, right, score in near_edges(texts, threshold, batch_size, progress, tfidf):
        uf.union(left, right)
        a, b = buckets[texts[left]][0], buckets[texts[right]][0]
        edges.append({"left_id": a["example_id"], "right_id": b["example_id"],
                      "left_intent": a["intent"], "right_intent": b["intent"], "similarity": round(score, 12)})
    components = defaultdict(list)
    for i, text in enumerate(texts):
        components[uf.find(i)].extend(buckets[text])
    groups = []
    for component in components.values():
        component.sort(key=lambda r: r["source_row"])
        group_id = "group-" + digest("|".join(sorted(r["example_id"] for r in component)))[:20]
        groups.append((group_id, component))
    return sorted(groups), edges, invalid


def prepare(rows, taxonomy, review_ids, threshold, batch_size=128, progress=False, *, graph=None):
    groups, edges, invalid = graph if graph is not None else build_groups(rows, threshold, batch_size, progress)
    kept, quarantined, membership = [], [], []
    exact_removed = 0
    conflicting_groups = 0
    for group_id, members in groups:
        conflict = len({r["intent"] for r in members}) > 1
        conflicting_groups += conflict
        canonical = {}
        for row in members:
            status = "quarantine_label_conflict" if conflict else ("eligible" if row["intent"] in taxonomy else "excluded_intent")
            membership.append({"example_id": row["example_id"], "group_id": group_id, "intent": row["intent"], "status": status})
            if conflict:
                quarantined.append(dict(row, group_id=group_id, reason="Connected exact/near-duplicate component has conflicting source labels; no automatic relabeling."))
            elif row["intent"] in taxonomy:
                canonical.setdefault(normalized(row["instruction"]), []).append(row)
        for text, sources in canonical.items():
            first = sources[0]
            exact_removed += len(sources) - 1
            kept.append({
                "example_id": first["example_id"], "source_row": first["source_row"],
                "instruction": first["instruction"], "label": first["intent"],
                "category": first["category"], "flags": first["flags"],
                "flag_codes": sorted({c for c in first["flags"] if not c.isspace()}),
                "source_flag_variants": sorted({r["flags"] for r in sources}),
                "source_example_ids": [r["example_id"] for r in sources],
                "normalized_sha256": digest(text), "group_id": group_id,
                "reviewed_group": any(r["example_id"] in review_ids for r in members),
            })
    summary = {
        "raw_rows": len(rows), "selected_raw_rows": sum(r["intent"] in taxonomy for r in rows),
        "invalid_rows": len(invalid), "near_duplicate_edges_all_intents": len(edges),
        "cross_intent_near_edges": sum(e["left_intent"] != e["right_intent"] for e in edges),
        "conflicting_components_all_intents": conflicting_groups,
        "quarantined_rows_all_intents": len(quarantined),
        "quarantined_rows_selected_intents": sum(r["intent"] in taxonomy for r in quarantined),
        "selected_exact_duplicate_rows_removed": exact_removed,
        "retained_rows": len(kept), "retained_counts": dict(sorted(Counter(r["label"] for r in kept).items())),
        "retained_groups": len({r["group_id"] for r in kept}),
        "largest_retained_group": max(Counter(r["group_id"] for r in kept).values(), default=0),
        "threshold": threshold,
        "method": "Lowercase/whitespace exact collapse; char_wb 3–5 gram TF-IDF cosine >= threshold; transitive connected components across all 27 intents. Keep near variants together, remove only exact duplicates. Quarantine entire conflicting components.",
    }
    return sorted(kept, key=lambda r: r["example_id"]), edges, quarantined, membership, invalid, summary


def main():
    started = datetime.now(timezone.utc)
    cfg, taxonomy, rows = config(), intents(), raw_rows()
    # This fixed, pre-split edge sample supports a manual threshold sanity check.
    groups, edges, invalid = build_groups(rows, cfg["near_duplicate_threshold"], cfg["similarity_batch_size"], True, cfg["tfidf"])
    selected_edges = [e for e in edges if e["left_intent"] == e["right_intent"] and e["left_intent"] in taxonomy]
    selected_edges = sorted(selected_edges, key=lambda e: digest(f"{cfg['seed']}:{e['left_id']}:{e['right_id']}"))[:25]
    by_id = {r["example_id"]: r for r in rows}
    near_review = [dict(e, left_instruction=by_id[e["left_id"]]["instruction"], right_instruction=by_id[e["right_id"]]["instruction"]) for e in selected_edges]
    review_ids = {r["example_id"] for r in read_jsonl(ROOT / "reports/audit/review_samples.jsonl")}
    review_ids.update(e[k] for e in selected_edges for k in ["left_id", "right_id"])
    # Reuse the graph rather than perform the expensive similarity search twice.
    kept, _, quarantined, membership, _, summary = prepare(
        rows, taxonomy, review_ids, cfg["near_duplicate_threshold"], graph=(groups, edges, invalid))
    outputs = [ROOT / p for p in ["data/processed/examples.jsonl", "reports/audit/near_duplicate_pairs.csv", "reports/audit/conflicts.jsonl", "reports/audit/duplicate_membership.csv", "reports/audit/invalid_rows.jsonl", "reports/audit/preprocessing_summary.json", "reports/audit/near_review_samples.jsonl"]]
    write_jsonl(outputs[0], kept, frozen=True)
    write_csv(outputs[1], edges, ["left_id", "right_id", "left_intent", "right_intent", "similarity"])
    write_jsonl(outputs[2], quarantined)
    write_csv(outputs[3], membership, ["example_id", "group_id", "intent", "status"])
    write_jsonl(outputs[4], invalid)
    write_json(outputs[5], summary)
    write_jsonl(outputs[6], near_review, frozen=True)
    record_run("preprocess", started, outputs)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
