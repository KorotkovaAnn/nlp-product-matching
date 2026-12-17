"""Fit E1 on train, evaluate on validation. Use --gold to score the saved model."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import catboost
import numpy as np
from catboost import CatBoostClassifier, Pool

from experiments import paths as layout
from experiments.e0 import run as e0
from experiments.e0.gold import GOLD, digest, read_gold


RESULTS = layout.results("e1")
MODEL = RESULTS / "catboost.cbm"
PARAMETERS = {
    "loss_function": "MultiClass",
    "iterations": 250,
    "learning_rate": 0.05,
    "depth": 4,
    "random_seed": 42,
    "thread_count": 1,
    "allow_writing_files": False,
    "verbose": False,
}
RULES = ("unit", "article", "missing_name", "condition_or_term", "instance_number",
         "numeric_difference", "color", "side", "similarity")
FEATURE_NAMES = ["tfidf", "rapidfuzz", "mean"] + [f"rule_{name}" for name in RULES]


def build_pool(rows, vectorizer, *, training=False):
    # Only the E0 similarities and the triggered rule are features. No E0 verdict.
    scores, rules = e0.features(rows, vectorizer)
    reasons = np.array([reason for _, reason in rules])
    if not set(reasons).issubset(RULES):
        raise ValueError("Unknown E0 rule")
    columns = [scores["tfidf"], scores["rapidfuzz"], scores["mean"]]
    columns.extend(reasons == key for key in RULES)
    labels = [row["label"] for row in rows] if training else None
    pool = Pool(np.column_stack(columns), label=labels, feature_names=FEATURE_NAMES)
    return pool, scores, reasons


def score(model, pool, rows):
    probabilities = model.predict_proba(pool)
    order = [list(model.classes_).index(label) for label in e0.LABELS]
    probabilities = probabilities[:, order]
    predicted = np.array(e0.LABELS)[probabilities.argmax(axis=1)].tolist()
    truth = np.array([row["label"] for row in rows])
    # Use the learned duplicate probability for ranking. E1 has no rule vetoes.
    report = e0.metrics(truth, predicted, probabilities[:, e0.LABELS.index(e0.D)],
                        [(None, "")] * len(rows))
    return report, predicted, probabilities


def compare(split, rows, scores, reasons, predicted, probabilities):
    baseline_dir = e0.RESULTS if split == "validation" else e0.RESULTS / "gold"
    with (baseline_dir / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        baseline = {row["pair_id"]: row for row in csv.DictReader(stream, delimiter=";")}
    if set(baseline) != {row["pair_id"] for row in rows}:
        raise ValueError("E0 and E1 must use identical pairs")

    records = []
    for i, row in enumerate(rows):
        old = baseline[row["pair_id"]]
        if old["actual"] != row["label"] or old["rule"] != reasons[i]:
            raise ValueError(f"Different label or rule for {row['pair_id']}")
        if any(round(float(values[i]), 8) != float(old[key]) for key, values in scores.items()):
            raise ValueError(f"Different similarity scores for {row['pair_id']}")
        before = old["predicted"] == row["label"]
        after = predicted[i] == row["label"]
        if before == after:
            change = "both_correct" if after else "both_wrong"
        else:
            change = "fixed" if after else "new_error"
        records.append({
            "pair_id": row["pair_id"], "actual": row["label"], "predicted": predicted[i],
            "e0_predicted": old["predicted"], "comparison": change,
            **{f"p_{label}": round(float(p), 8)
               for label, p in zip(e0.LABELS, probabilities[i])},
            **{key: old[key] for key in ("rule", "tfidf", "rapidfuzz", "mean")},
            **{key: row[key] for key in ("name_a", "name_b", "unit_a", "unit_b",
                                          "article_a", "article_b")},
        })
    return records


def main(gold=False):
    split = "gold" if gold else "validation"
    output = RESULTS / "gold" if gold else RESULTS
    baseline = json.loads((e0.RESULTS / "metrics.json").read_text(encoding="utf-8"))
    inputs = {s: e0.DATA / f"{s}_pairs.csv" for s in ("train", "validation")}
    hashes = {s: digest(path) for s, path in inputs.items()}
    if hashes != baseline["input_sha256"] or digest(Path(e0.__file__)) != baseline["code_sha256"]:
        raise ValueError("E0 code or datasets differ from the original experiment")

    train = e0.load(inputs["train"])
    validation = e0.load(inputs["validation"])
    corpus = e0.documents(train)
    validation_ids = set(e0.documents(validation))
    if corpus.keys() & validation_ids:
        raise ValueError("Train and validation overlap")
    vectorizer = e0.TfidfVectorizer(analyzer="char_wb", ngram_range=e0.NGRAM_RANGE, norm="l2")
    vectorizer.fit(list(corpus.values()))
    metadata = {
        "input_sha256": hashes, "e0_code_sha256": baseline["code_sha256"],
        "code_sha256": digest(Path(__file__)), "catboost_version": catboost.__version__,
        "parameters": PARAMETERS, "features": FEATURE_NAMES, "labels_in_matrix_order": e0.LABELS,
        "decision": "argmax", "tfidf": baseline["tfidf"],
    }

    if gold:
        saved = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
        if saved["model_sha256"] != digest(MODEL) or saved["config"] != metadata:
            raise ValueError("Model or configuration changed since validation")
        model = CatBoostClassifier()
        model.load_model(str(MODEL))
        reference = json.loads((e0.RESULTS / "gold/metrics.json").read_text(encoding="utf-8"))
        if reference["gold_sha256"] != digest(GOLD):
            raise ValueError("The gold file differs from E0")
        rows = read_gold()
        if (corpus.keys() | validation_ids) & e0.documents(rows).keys():
            raise ValueError("Gold overlaps train or validation")
        results = {"gold_sha256": digest(GOLD)}
    else:
        rows = validation
        training_pool, _, _ = build_pool(train, vectorizer, training=True)
        model = CatBoostClassifier(**PARAMETERS)
        model.fit(training_pool)
        results = {"train": score(model, training_pool, train)[0]}

    pool, scores, reasons = build_pool(rows, vectorizer)
    report, predicted, probabilities = score(model, pool, rows)
    records = compare(split, rows, scores, reasons, predicted, probabilities)
    errors = [row for row in records if row["actual"] != row["predicted"]]
    changes = Counter(row["comparison"] for row in records)
    output.mkdir(parents=True, exist_ok=True)
    if not gold:
        model.save_model(str(MODEL))
    results.update({"config": metadata, "model_sha256": digest(MODEL), split: report,
                    "comparison_to_e0": dict(changes)})
    for name, items in (("predictions", records), ("errors", errors)):
        with (output / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys(), delimiter=";")
            writer.writeheader()
            writer.writerows(items)
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"E1 {split}: {len(rows) - len(errors)}/{len(rows)}, "
          f"Macro F1 {report['macro avg']['f1-score']:.2%}")
    for label in e0.LABELS:
        values = report[label]
        print(f"{label:16} P {values['precision']:.2%}  R {values['recall']:.2%}  "
              f"F1 {values['f1-score']:.2%}")
    print(f"Исправлено ошибок E0: {changes['fixed']}, новых ошибок: {changes['new_error']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", action="store_true", help="Evaluate the saved E1 model on gold")
    main(parser.parse_args().gold)
