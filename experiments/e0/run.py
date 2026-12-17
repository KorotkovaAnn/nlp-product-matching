"""Run from the project root with python -m experiments.e0.run."""

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "labels"
RESULTS = HERE / "results"
LABELS = ["not_duplicate", "needs_review", "duplicate"]
N, REVIEW, D = LABELS
NGRAM_RANGE = (3, 5)
NUMBER = re.compile(r"\d+(?:\.\d+)?")
INSTANCE = re.compile(
    r"\b(?:с\s*/\s*н|s\s*/\s*n|серийный номер|заводской номер|инв\.?\s*no)"
    r"\s*(?:no|:)?\s*(?=[\w-]*\d)[\w-]+|\(\s*[а-яa-z]{0,3}0\d{4,}\s*\)$",
    re.IGNORECASE,
)
STATE = re.compile(r"\bб\s*/\s*у\b|\b\d+\s*мес(?:яц\w*)?\b")
COLOR = re.compile(
    r"\b(?:черн|бел|красн|зелен|желт|син|сер|голуб|оранжев|коричнев|бордов)"
    r"(?:ый|ий|ая|яя|ое|ее|ые|ие)\b"
)


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))
    if not rows or len({row["pair_id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: empty dataset or repeated pair_id")
    if any(row["label"] not in LABELS for row in rows):
        raise ValueError(f"{path}: unknown class")
    return rows


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    text = re.sub(r"(?<=\d)\s*[хx×*]\s*(?=\d)", "х", text)
    return " ".join(text.split()).strip(" .")


def tokens(name):
    # Keep numerical values and their order. Separate units from adjacent digits.
    return " ".join(re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+|[+%/]", name))


def decide_rule(row, a, b):
    for field in ("unit", "article"):
        left, right = (normalize(row[f"{field}_{side}"]) for side in "ab")
        if left and right and left != right:
            return N, field
    if not a or not b:
        return REVIEW, "missing_name"
    if STATE.findall(a) != STATE.findall(b):
        return N, "condition_or_term"
    if INSTANCE.findall(a) != INSTANCE.findall(b):
        base_a, base_b = (tokens(INSTANCE.sub("", name)) for name in (a, b))
        if base_a == base_b and base_a:
            return REVIEW, "instance_number"
    if NUMBER.findall(a) != NUMBER.findall(b):
        return N, "numeric_difference"
    for pattern, reason in ((COLOR, "color"), (r"\b(?:лев|прав)(?:ый|ая|ое|ые)\b", "side")):
        x, y = (set(re.findall(pattern, name)) for name in (a, b))
        if x and y and x.isdisjoint(y):
            return N, reason
    return None, "similarity"


def documents(rows):
    return {
        row[f"row_id_{side}"]: tokens(normalize(row[f"name_{side}"]))
        for row in rows for side in "ab"
    }


def features(rows, vectorizer):
    pairs = [(normalize(row["name_a"]), normalize(row["name_b"])) for row in rows]
    texts = [(tokens(a), tokens(b)) for a, b in pairs]
    left = vectorizer.transform([a for a, _ in texts])
    right = vectorizer.transform([b for _, b in texts])
    cosine = np.asarray(left.multiply(right).sum(axis=1)).ravel().clip(0, 1)
    fuzzy = np.array([max(fuzz.ratio(a, b), fuzz.token_sort_ratio(a, b)) / 100
                      if a and b else 0.0 for a, b in texts])
    rules = [decide_rule(row, a, b) for row, (a, b) in zip(rows, pairs)]
    return {"tfidf": cosine, "rapidfuzz": fuzzy, "mean": (cosine + fuzzy) / 2}, rules


def predict(scores, rules, low, high):
    return [
        fixed or (D if score >= high else N if score < low else REVIEW)
        for score, (fixed, _) in zip(scores, rules)
    ]


def tune(scores, rules, truth):
    """Search train only. Equal cutoffs disable the ambiguous similarity band."""
    # Grid rows are cutoff pairs, columns are examples. Class order is N, REVIEW, D.
    low, high = np.triu_indices(101)
    lower = low[:, None] / 100
    upper = high[:, None] / 100
    guesses = (scores >= lower).astype(np.int8) + (scores >= upper)
    for column, (fixed, _) in enumerate(rules):
        if fixed:
            guesses[:, column] = LABELS.index(fixed)
    f1 = np.zeros(len(low))
    for index, label in enumerate(LABELS):
        predicted = guesses == index
        actual = truth == label
        hits = predicted[:, actual].sum(axis=1)
        f1 += 2 * hits / np.maximum(1, predicted.sum(axis=1) + actual.sum())
    # Among ties prefer the higher duplicate threshold and a narrower review band.
    best = np.lexsort((low, high, f1))[-1]
    return float(low[best] / 100), float(high[best] / 100)


def metrics(truth, predicted, scores, rules):
    report = classification_report(truth, predicted, labels=LABELS, output_dict=True,
                                   zero_division=0)
    report["confusion_matrix"] = confusion_matrix(truth, predicted, labels=LABELS).tolist()
    report["predicted_counts"] = dict(Counter(predicted))
    # Rank only pairs with a binary reference. Rule vetoes cannot recommend a duplicate.
    known = truth != REVIEW
    ranking = np.array([score if fixed is None else 0.0
                        for score, (fixed, _) in zip(scores, rules)])
    report["duplicate_average_precision_known"] = float(
        average_precision_score(truth[known] == D, ranking[known])
    )
    return report


def export(rows, scores, rules, predictions):
    records = []
    for i, row in enumerate(rows):
        records.append({
            "pair_id": row["pair_id"], "actual": row["label"],
            "predicted": predictions["mean_rules"][i], "rule": rules[i][1],
            **{key: row[key] for key in ("name_a", "name_b", "unit_a", "unit_b",
                                          "article_a", "article_b")},
            **{key: round(float(values[i]), 8) for key, values in scores.items()},
            **{f"pred_{key}": values[i] for key, values in predictions.items()
               if key != "mean_rules"},
        })
    errors = [record for record in records if record["actual"] != record["predicted"]]
    for name, items in (("predictions", records), ("errors", errors)):
        with (RESULTS / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys(), delimiter=";")
            writer.writeheader()
            writer.writerows(items)
    print(f"Ошибок E0: {len(errors)} из {len(rows)}")


def main():
    paths = {split: DATA / f"{split}_pairs.csv" for split in ("train", "validation")}
    train, validation = (load(path) for path in paths.values())
    corpus = documents(train)
    if corpus.keys() & documents(validation).keys():
        raise ValueError("Train and validation share row IDs")

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=NGRAM_RANGE, norm="l2")
    vectorizer.fit(list(corpus.values()))
    train_scores, train_rules = features(train, vectorizer)
    val_scores, val_rules = features(validation, vectorizer)
    train_y = np.array([row["label"] for row in train])
    val_y = np.array([row["label"] for row in validation])
    results = {
        "labels_in_matrix_order": LABELS,
        "input_sha256": {s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in paths.items()},
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tfidf": {"analyzer": "char_wb", "ngram_range": NGRAM_RANGE, "train_items": len(corpus)},
        "selection": "maximum train macro F1, thresholds 0.00 to 1.00 by 0.01",
        "variants": {},
    }
    predictions = {}
    print(f"Train: {len(train)}, validation: {len(validation)}")
    print("Метод          Пороги       Macro F1  Precision D  Recall D")
    for variant in ("tfidf", "rapidfuzz", "mean", "mean_rules"):
        key = variant.removesuffix("_rules")
        use_rules = variant.endswith("_rules")
        tr = train_rules if use_rules else [(None, "")] * len(train)
        va = val_rules if use_rules else [(None, "")] * len(validation)
        low, high = tune(train_scores[key], tr, train_y)
        predictions[variant] = predict(val_scores[key], va, low, high)
        report = metrics(val_y, predictions[variant], val_scores[key], va)
        fitted = predict(train_scores[key], tr, low, high)
        results["variants"][variant] = {
            "low": low, "high": high,
            "train": metrics(train_y, fitted, train_scores[key], tr),
            "validation": report,
        }
        print(f"{variant:14} {low:.2f}–{high:.2f}   {report['macro avg']['f1-score']:8.2%}"
              f"  {report[D]['precision']:11.2%}  {report[D]['recall']:8.2%}")
    RESULTS.mkdir(exist_ok=True)
    export(validation, val_scores, val_rules, predictions)
    (RESULTS / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False)
                                          + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
