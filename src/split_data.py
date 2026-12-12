"""Fixed-seed class-stratified group allocation; reviewed groups stay in train."""
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone

from .common import ROOT, config, digest, read_jsonl, record_run, sha256, write_csv, write_json, write_jsonl

SPLIT_PATHS = {
    "train": "data/splits/train/examples.jsonl",
    "validation": "data/splits/validation/examples.jsonl",
    "test": "data/heldout_test/examples.jsonl",
}


def assign_groups(rows, ratios, seed, tolerance=0.02):
    if set(ratios) != {"train", "validation", "test"} or abs(sum(ratios.values()) - 1) > 1e-9 or min(ratios.values()) <= 0:
        raise ValueError("Need positive train/validation/test ratios summing to 1")
    by_class = defaultdict(lambda: defaultdict(list))
    group_labels = defaultdict(set)
    for row in rows:
        by_class[row["label"]][row["group_id"]].append(row)
        group_labels[row["group_id"]].add(row["label"])
    if any(len(labels) != 1 for labels in group_labels.values()):
        raise ValueError("Conflicting labels must be quarantined before splitting")
    assignments = {}
    for label, groups in sorted(by_class.items()):
        total = sum(map(len, groups.values()))
        targets = {name: ratio * total for name, ratio in ratios.items()}
        counts = Counter({name: 0 for name in ratios})
        reviewed = {gid for gid, group in groups.items() if any(r["reviewed_group"] for r in group)}
        for gid in sorted(reviewed):
            assignments[gid] = "train"
            counts["train"] += len(groups[gid])
        remaining = sorted(set(groups) - reviewed, key=lambda gid: (-len(groups[gid]), digest(f"{seed}:{gid}")))
        for gid in remaining:
            size = len(groups[gid])
            # Increment in weighted squared count error, preserving class proportions.
            name = min(ratios, key=lambda n: (
                ((counts[n] + size - targets[n]) ** 2 - (counts[n] - targets[n]) ** 2) / targets[n],
                digest(f"{seed}:{gid}:{n}")))
            assignments[gid] = name
            counts[name] += size
        for name, ratio in ratios.items():
            if counts[name] == 0 or abs(counts[name] / total - ratio) > tolerance:
                raise ValueError(f"Cannot stratify {label}: {dict(counts)}, total={total}; group/review constraints exceed tolerance={tolerance}")
    return {r["example_id"]: assignments[r["group_id"]] for r in rows}


def main():
    started = datetime.now(timezone.utc)
    cfg = config()
    rows = read_jsonl(ROOT / "data/processed/examples.jsonl")
    assignment = assign_groups(rows, cfg["split_ratios"], cfg["seed"], cfg["max_class_fraction_deviation"])
    counts = {name: Counter() for name in SPLIT_PATHS}
    files = {}
    outputs = []
    for name, relative in SPLIT_PATHS.items():
        selected = sorted((r for r in rows if assignment[r["example_id"]] == name), key=lambda r: r["example_id"])
        path = ROOT / relative
        write_jsonl(path, selected, frozen=True)
        outputs.append(path)
        counts[name].update(r["label"] for r in selected)
        files[name] = {"path": relative, "rows": len(selected), "groups": len({r["group_id"] for r in selected}), "sha256": sha256(path)}
    id_path = ROOT / "data/splits/split_ids.json"
    write_json(id_path, {name: sorted(eid for eid, assigned in assignment.items() if assigned == name) for name in SPLIT_PATHS}, frozen=True)
    outputs.append(id_path)
    manifest = {
        "seed": cfg["seed"], "requested_ratios": cfg["split_ratios"], "files": files,
        "processed_sha256": sha256(ROOT / "data/processed/examples.jsonl"),
        "config_sha256": sha256(ROOT / "configs/data.json"),
        "taxonomy_sha256": sha256(ROOT / "configs/intents.json"),
        "split_ids_sha256": sha256(id_path),
        "method": "Deterministic largest-group-first allocation within each class minimizing weighted squared count error. Review groups forced to training. No group may cross a split.",
        "test_policy": "Pre-split corpus used for structural checks only. Development loader rejects test; verification hashes but does not parse the held-out test file.",
    }
    lock_path = ROOT / "data/splits/manifest.json"
    write_json(lock_path, manifest, frozen=True)
    outputs.append(lock_path)
    table = []
    for label in sorted(counts["train"]):
        record = {"intent": label, **{name: counts[name][label] for name in SPLIT_PATHS}}
        record["total"] = sum(record[name] for name in SPLIT_PATHS)
        record["reviewed_training_rows"] = sum(r["label"] == label and r["reviewed_group"] for r in rows)
        table.append(record)
    report = ROOT / "reports/audit/split_counts.csv"
    write_csv(report, table, list(table[0]))
    outputs.append(report)
    record_run("split", started, outputs)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
