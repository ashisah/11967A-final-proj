"""Validate lineage, group isolation and frozen hashes without loading test text."""
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone

from .common import ROOT, config, intents, normalized, raw_rows, read_jsonl, record_run, sha256, write_json
from .split_data import assign_groups


def verify():
    cfg = config()
    manifest = json.loads((ROOT / "data/splits/manifest.json").read_text())
    ids = json.loads((ROOT / "data/splits/split_ids.json").read_text())
    rows = read_jsonl(ROOT / "data/processed/examples.jsonl")
    by_id = {r["example_id"]: r for r in rows}
    assert len(by_id) == len(rows), "Duplicate canonical IDs"
    assert manifest["processed_sha256"] == sha256(ROOT / "data/processed/examples.jsonl")
    assert manifest["config_sha256"] == sha256(ROOT / "configs/data.json")
    assert manifest["taxonomy_sha256"] == sha256(ROOT / "configs/intents.json")
    assert manifest["split_ids_sha256"] == sha256(ROOT / "data/splits/split_ids.json")
    assert set().union(*(set(v) for v in ids.values())) == set(by_id)
    assert sum(map(len, ids.values())) == len(rows), "Overlapping split IDs"
    expected = assign_groups(rows, cfg["split_ratios"], cfg["seed"], cfg["max_class_fraction_deviation"])
    group_splits, normalized_splits = defaultdict(set), defaultdict(set)
    counts = {}
    id_split = {eid: name for name, examples in ids.items() for eid in examples}
    for name, examples in ids.items():
        path = ROOT / manifest["files"][name]["path"]
        assert sha256(path) == manifest["files"][name]["sha256"], f"{name} checksum changed"
        assert len(examples) == manifest["files"][name]["rows"]
        counts[name] = Counter(by_id[eid]["label"] for eid in examples)
        assert set(counts[name]) == set(intents()), f"Missing class in {name}"
        for eid in examples:
            row = by_id[eid]
            assert expected[eid] == name, "Nondeterministic allocation"
            group_splits[row["group_id"]].add(name)
            normalized_splits[normalized(row["instruction"])].add(name)
            assert not row["reviewed_group"] or name == "train", "Review sample reached holdout"
        if name != "test":
            assert read_jsonl(path) == [by_id[eid] for eid in examples]
    assert all(len(v) == 1 for v in group_splits.values()), "Near duplicate group crosses splits"
    assert all(len(v) == 1 for v in normalized_splits.values()), "Exact duplicate crosses splits"
    with (ROOT / "reports/audit/duplicate_membership.csv").open() as handle:
        membership = {r["example_id"]: r for r in csv.DictReader(handle)}
    # Check every recorded edge, including those incident to removed exact copies.
    with (ROOT / "reports/audit/near_duplicate_pairs.csv").open() as handle:
        edge_count = 0
        for edge in csv.DictReader(handle):
            left, right = membership[edge["left_id"]], membership[edge["right_id"]]
            assert left["group_id"] == right["group_id"]
            edge_count += 1
    raw = {r["example_id"]: r for r in raw_rows()}
    source_coverage = set()
    for row in rows:
        assert row["instruction"] == raw[row["example_id"]]["instruction"], "Original text changed"
        assert row["label"] == raw[row["example_id"]]["intent"]
        for eid in row["source_example_ids"]:
            assert eid not in source_coverage
            source_coverage.add(eid)
            assert normalized(raw[eid]["instruction"]) == normalized(row["instruction"])
            assert membership[eid]["status"] == "eligible"
    assert source_coverage == {eid for eid, r in membership.items() if r["status"] == "eligible"}
    review_ids = {r["example_id"] for r in read_jsonl(ROOT / "reports/audit/review_samples.jsonl")}
    for edge in read_jsonl(ROOT / "reports/audit/near_review_samples.jsonl"):
        review_ids.update([edge["left_id"], edge["right_id"]])
    group_split = {gid: next(iter(values)) for gid, values in group_splits.items()}
    for eid in review_ids:
        item = membership[eid]
        assert item["status"].startswith("quarantine") or group_split[item["group_id"]] == "train"
    return {
        "passed": True, "retained_rows": len(rows), "groups": len(group_splits),
        "checked_near_duplicate_edges": edge_count, "reviewed_source_ids": len(review_ids),
        "split_counts": {name: dict(sorted(c.items())) for name, c in counts.items()},
        "checks": ["source checksums and original text", "all 12 classes in each split", "complete disjoint split IDs", "deterministic seed-42 allocation", "no exact/near-duplicate component across splits", "every saved similarity edge linked", "reviewed examples and variants in train or quarantine", "frozen split hashes"],
        "heldout_file_parsed": False,
        "verification_scope": "Structural checks on the pre-split corpus and IDs; heldout file only checksummed. No model or prompt selection.",
    }


def main():
    started = datetime.now(timezone.utc)
    report = verify()
    path = ROOT / "reports/audit/verification.json"
    write_json(path, report)
    record_run("verify", started, [path])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
