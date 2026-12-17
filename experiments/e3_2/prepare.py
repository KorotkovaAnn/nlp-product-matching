"""Freeze the grouped cross-validation split and train-only BGE logits for E3.2."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from experiments import paths as layout
from experiments.e0 import run as e0
from experiments.e0.gold import digest
from experiments.e2 import run as e2
from experiments.e3_1 import run as base
from experiments.e6 import mine

HERE = layout.results("e3_2") / "prepared"
TABLE = HERE / "train_inputs.csv"
MANIFEST = HERE / "manifest.json"
FOLDS = 5


def groups(rows):
    """Unite both endpoints of each pair and all pairs sharing a train card or family."""
    parent = list(range(len(rows)))
    first = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        for side in "ab":
            card = {v: row.get(f"{k}_{side}", "") for k, v in mine.COLUMNS.items()}
            keys = [("id", card["row_id"]), ("input", e2.card(row, side)), *mine.keys(card)]
            for key in keys:
                if key[1]:
                    parent[root(i)] = root(first.setdefault(key, i))
    return np.array([root(i) for i in range(len(rows))])


def validate(rows, ids, folds):
    if not np.array_equal(groups(rows), ids) or set(folds) != set(range(1, FOLDS + 1)):
        raise ValueError("Invalid group assignments")
    for k in range(1, FOLDS + 1):
        fit = [row for row, f in zip(rows, folds, strict=True) if f != k]
        held = [row for row, f in zip(rows, folds, strict=True) if f == k]
        if (set(ids[folds == k]) & set(ids[folds != k])
                or e0.documents(fit).keys() & e0.documents(held).keys()
                or any({r["label"] for r in part} != set(e0.LABELS) for part in (fit, held))):
            raise ValueError(f"Overlap or missing class in fold {k}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=base.e3.DEFAULT_MODEL)
    args = parser.parse_args()
    train, _, hashes = e2.load_splits()
    config = base.configuration(args, hashes)
    if config != base.read(layout.latest("e3_1") / "metrics.json")["config"]:
        raise ValueError("E3.1 inputs or runtime differ")
    ids = groups(train)
    labels = np.array([row["label"] for row in train])
    folds = np.zeros(len(train), dtype=int)
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=e2.SEED)
    for k, (_, held) in enumerate(cv.split(train, labels, groups=ids), 1):
        folds[held] = k
        print(f"Fold {k}: {len(held)}", Counter(labels[held].tolist()), flush=True)
    validate(train, ids, folds)
    args.device, args.batch_size = config["bge"]["device"], config["bge"]["batch_size"]
    logits, timing = base.training_logits(args, train)
    HERE.mkdir(parents=True, exist_ok=True)
    with TABLE.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["pair_id", "group", "fold", "bge_logit"])
        for row, group, fold, logit in zip(train, ids, folds, logits, strict=True):
            writer.writerow([row["pair_id"], group, fold, float(logit)])
    manifest = {
        "inputs": hashes, "e31_config": config, "seed": e2.SEED, "groups": len(set(ids)),
        "folds": FOLDS, "table_sha256": digest(TABLE), "timing": timing,
        "mine_sha256": digest(Path(mine.__file__)), "prepare_sha256": digest(Path(__file__)),
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Групп: {len(set(ids))}. Пары: {TABLE}")


if __name__ == "__main__":
    main()
