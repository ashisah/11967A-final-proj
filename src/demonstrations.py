"""Step 10: balanced demonstrations; fit retrieval exclusively on training."""
from __future__ import annotations

import random

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def balanced_subset(rows, labels, per_class, seed):
    if per_class is None:
        return sorted(rows, key=lambda r: r["example_id"])
    if not isinstance(per_class, int) or isinstance(per_class, bool) or per_class < 1:
        raise ValueError("per_class must be a positive integer or null")
    rng = random.Random(seed)
    selected = []
    for label in labels:
        candidates = sorted([r for r in rows if r["label"] == label], key=lambda r: r["example_id"])
        if len(candidates) < per_class:
            raise ValueError(f"Not enough examples for {label}")
        selected.extend(rng.sample(candidates, per_class))
    return sorted(selected, key=lambda r: r["example_id"])


class DemonstrationSelector:
    def __init__(self, train, labels, method, seed):
        if method not in {"balanced_random", "balanced_similarity"}:
            raise ValueError("Unknown demonstration selection method")
        self.train = sorted(train, key=lambda r: r["example_id"])
        self.labels, self.method, self.seed = list(labels), method, seed
        self.indices = {label: [i for i, r in enumerate(self.train) if r["label"] == label] for label in labels}
        self.vectorizer = None
        self.matrix = None
        if method == "balanced_similarity":
            self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), dtype=np.float32)
            self.matrix = self.vectorizer.fit_transform([r["instruction"] for r in self.train])

    def select(self, message, shots_per_class):
        if shots_per_class == 0:
            return []
        if not isinstance(shots_per_class, int) or shots_per_class < 0:
            raise ValueError("shots_per_class must be a nonnegative integer")
        scores = None
        if self.matrix is not None:
            scores = (self.vectorizer.transform([message]) @ self.matrix.T).toarray()[0]
        rng = random.Random(self.seed)
        selected = {}
        for label in self.labels:
            indices = list(self.indices[label])
            if scores is None:
                rng.shuffle(indices)
            else:
                indices.sort(key=lambda i: (-float(scores[i]), self.train[i]["example_id"]))
            chosen, groups = [], set()
            for i in indices:
                row = self.train[i]
                if row["group_id"] not in groups:
                    chosen.append(row)
                    groups.add(row["group_id"])
                if len(chosen) == shots_per_class:
                    break
            if len(chosen) != shots_per_class:
                raise ValueError(f"Not enough distinct training groups for {label}")
            selected[label] = chosen
        # Interleave classes; preserve this exact order in every prediction artifact.
        return [selected[label][shot] for shot in range(shots_per_class) for label in self.labels]
