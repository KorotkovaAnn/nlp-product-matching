"""Evaluate the saved E0 configuration with python -m experiments.e0.gold."""

import hashlib
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from experiments import paths
from . import run as e0


GOLD = e0.DATA / ("gold_pairs.csv" if paths.PUBLIC else "gold_pairs_350_review.xlsx")
BASELINE = e0.RESULTS / "metrics.json"
OUTPUT = e0.RESULTS / "gold"
LABELS_RU = {"Дубль": e0.D, "Не дубль": e0.N, "Недостаточно данных": e0.REVIEW}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_gold():
    if paths.PUBLIC:
        rows = e0.load(GOLD)
        if len(rows) != 350 or len(e0.documents(rows)) != 700:
            raise ValueError("Expected 350 gold pairs with 700 distinct card IDs")
        return rows
    book = load_workbook(GOLD, read_only=True, data_only=True)
    try:
        cards = {}
        for line in book["Карточки"].iter_rows(min_row=6, values_only=True):
            pair_id, side, row_id, _, name, _, article, unit = line[1:9]
            key = (pair_id, side)
            if key in cards:
                raise ValueError(f"Repeated card: {key}")
            cards[key] = {"row_id": str(row_id), "name": name or "",
                          "article": str(article or ""), "unit": unit or ""}

        pairs = []
        seen = set()
        for line in book["Пары"].iter_rows(min_row=6, values_only=True):
            pair_id = line[1]
            if not pair_id or pair_id in seen or line[4] not in LABELS_RU:
                raise ValueError(f"Invalid pair or expert label: {pair_id}")
            seen.add(pair_id)
            pair = {"pair_id": pair_id, "label": LABELS_RU[line[4]]}
            for side, letter, expected in zip("ab", "АБ", line[8:10]):
                card = cards[pair_id, letter]
                if card["row_id"] != str(expected):
                    raise ValueError(f"Card ID mismatch: {pair_id} {letter}")
                pair.update({f"{key}_{side}": value for key, value in card.items()})
            pairs.append(pair)
        if len(pairs) != 350 or len(cards) != 2 * len(pairs):
            raise ValueError("Expected 350 expert pairs and 700 cards")
        return pairs
    finally:
        book.close()


def main():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    if digest(Path(e0.__file__)) != baseline["code_sha256"]:
        raise ValueError("E0 code differs from the saved validation run")
    gold = read_gold()
    gold_ids = set(e0.documents(gold))
    splits = {}
    for split in ("train", "validation"):
        path = e0.DATA / f"{split}_pairs.csv"
        if digest(path) != baseline["input_sha256"][split]:
            raise ValueError(f"Changed split: {split}")
        splits[split] = e0.documents(e0.load(path))
        if gold_ids.intersection(splits[split]):
            raise ValueError(f"Gold shares card IDs with {split}")

    vectorizer = e0.TfidfVectorizer(analyzer="char_wb", ngram_range=e0.NGRAM_RANGE, norm="l2")
    vectorizer.fit(list(splits["train"].values()))
    scores, rules = e0.features(gold, vectorizer)
    truth = np.array([pair["label"] for pair in gold])
    predictions = {}
    results = {
        "labels_in_matrix_order": e0.LABELS,
        "gold_sha256": digest(GOLD),
        "baseline_sha256": digest(BASELINE),
        "code_sha256": baseline["code_sha256"],
        "input_sha256": baseline["input_sha256"],
        "variants": {},
    }
    for variant, config in baseline["variants"].items():
        values = scores[variant.removesuffix("_rules")]
        decisions = rules if variant.endswith("_rules") else [(None, "")] * len(gold)
        low, high = config["low"], config["high"]
        predictions[variant] = e0.predict(values, decisions, low, high)
        report = e0.metrics(truth, predictions[variant], values, decisions)
        results["variants"][variant] = {"low": low, "high": high, "gold": report}
        print(f"{variant:14} Macro F1 {report['macro avg']['f1-score']:.2%} "
              f"Precision D {report[e0.D]['precision']:.2%} Recall D {report[e0.D]['recall']:.2%}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    # The frozen validation exporter writes to its module-level results directory.
    previous = e0.RESULTS
    try:
        e0.RESULTS = OUTPUT
        e0.export(gold, scores, rules, predictions)
    finally:
        e0.RESULTS = previous
    (OUTPUT / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
