"""E3.1: CatBoost with and without a single frozen BGE relevance score."""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import catboost
import numpy as np
from catboost import CatBoostClassifier, Pool
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from experiments.e0 import run as e0
from experiments.e0.gold import GOLD, digest, read_gold
from experiments.e1 import run as e1
from experiments.e2 import run as e2
from experiments.e3 import run as e3
from experiments.e5 import features, run as e5

HERE = Path(__file__).resolve().parent
BGE_RUN = e3.HERE / "results/20261217-114042-199071"
E5_RUN = e5.RESULTS / "20261217-105956-504345"
NAMES = ["tfidf", "rapidfuzz", *features.FEATURE_NAMES, "bge_logit"]
VARIANTS = {"without_bge": len(NAMES) - 1, "with_bge": len(NAMES)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def configuration(args, inputs):
    bge = read(BGE_RUN / "metrics.json")["config"]
    cb = read(e1.RESULTS / "metrics.json")["config"]
    if (bge["files"] != e3.model_files(args.model) or inputs != bge["input_sha256"]
            or bge["code_sha256"] != digest(Path(e3.__file__))
            or bge["e2_sha256"] != digest(Path(e2.__file__))
            or cb["parameters"] != e1.PARAMETERS or cb["input_sha256"] != inputs
            or cb["code_sha256"] != digest(Path(e1.__file__))
            or e5.code_hashes() != read(E5_RUN / "metrics.json")["code_sha256"]):
        raise ValueError("E1, E3 or E5 reference inputs, models or code have changed")
    return {"code_sha256": digest(Path(__file__)), "bge": bge, "e5_code": e5.code_hashes(),
            "e1_code": cb["code_sha256"], "catboost": catboost.__version__,
            "parameters": e1.PARAMETERS, "features": NAMES, "decision": "argmax",
            "variants": VARIANTS, "tfidf": cb["tfidf"], "labels_in_matrix_order": e0.LABELS}


def matrix(rows, vectorizer, logits):
    # Ignore all rule outputs, including the rule ID and the mean of both similarities.
    scores, _ = e0.features(rows, vectorizer)
    comparisons = [features.compare(row)[0] for row in rows]
    x = np.column_stack((scores["tfidf"], scores["rapidfuzz"], comparisons, logits))
    if x.shape != (len(rows), len(NAMES)) or not np.isfinite(x).all():
        raise ValueError("Invalid feature matrix")
    return x


def cached_logits(folder, rows):
    # Join frozen E3 scores by ID; never use E3 decisions or labels as model inputs.
    with (folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream, delimiter=";"))
    cached = {r["pair_id"]: r for r in records}
    if len(records) != len(rows) or cached.keys() != {r["pair_id"] for r in rows}:
        raise ValueError("Different E3 pairs")
    for row in rows:
        ref = cached[row["pair_id"]]
        if any(ref[k] != row[k] for k in ("name_a", "name_b", "unit_a", "unit_b",
                                           "article_a", "article_b")):
            raise ValueError(f"Different E3 input for {row['pair_id']}")
    return np.array([float(cached[row["pair_id"]]["bge_logit"]) for row in rows])


def training_logits(args, rows):
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True, output_loading_info=True)
    if any(info.values()) or model.config.num_labels != 1:
        raise ValueError(f"Incomplete BGE weights: {info}")
    return e3.score(rows, tokenizer, model.to(args.device).eval(), args)


def fit(run, rows, x):
    result = {}
    for name, width in VARIANTS.items():
        pool = Pool(x[:, :width], label=[r["label"] for r in rows], feature_names=NAMES[:width])
        model = CatBoostClassifier(**e1.PARAMETERS)
        start = time.monotonic()
        model.fit(pool)
        seconds = time.monotonic() - start
        path = run / f"{name}.cbm"
        model.save_model(str(path))
        result[name] = {"model_sha256": digest(path), "seconds": seconds,
                        "train": e1.score(model, pool, rows)[0],
                        "importance": dict(zip(NAMES[:width], model.feature_importances_.tolist()))}
    return result


def evaluate(run, split, rows, vectorizer, config, models):
    output = run if split == "validation" else run / "gold"
    source = BGE_RUN if split == "validation" else BGE_RUN / "gold"
    if read(source / "metrics.json")["config"] != config["bge"]:
        raise ValueError("E3 configuration mismatch")
    logits = cached_logits(source, rows)
    x = matrix(rows, vectorizer, logits)
    results = {"experiment": "E3.1", "config": config, "models": models,
               "bge_predictions_sha256": digest(source / "predictions.csv")}
    if split == "gold":
        results["gold_sha256"] = digest(GOLD)
    records = [{"pair_id": r["pair_id"], "actual": r["label"], "bge_logit": float(logit),
                **{k: r[k] for k in ("name_a", "name_b", "unit_a", "unit_b", "article_a", "article_b")}}
               for r, logit in zip(rows, logits, strict=True)]
    for name, width in VARIANTS.items():
        path = run / f"{name}.cbm"
        if digest(path) != models[name]["model_sha256"]:
            raise ValueError(f"Unexpected checkpoint: {path}")
        model = CatBoostClassifier().load_model(str(path))
        pool = Pool(x[:, :width], feature_names=NAMES[:width])
        report, predictions, probabilities = e1.score(model, pool, rows)
        results[split if name == "with_bge" else name] = report
        prefix = "" if name == "with_bge" else "control_"
        for item, label, probs in zip(records, predictions, probabilities, strict=True):
            item[prefix + "predicted"] = label
            item.update({prefix + "p_" + key: float(p) for key, p in zip(e0.LABELS, probs)})
        print(f"{split} {name} | Macro F1 {report['macro avg']['f1-score']:.2%} | "
              f"F1 дублей {report[e0.D]['f1-score']:.2%} | {report['confusion_matrix']}")
    results["comparison_to_control"] = {
        "fixed": [r["pair_id"] for r in records if r["actual"] == r["predicted"] != r["control_predicted"]],
        "new_errors": [r["pair_id"] for r in records if r["actual"] == r["control_predicted"] != r["predicted"]],
    }
    if split == "gold":
        output.mkdir()
    errors = [r for r in records if r["actual"] != r["predicted"]]
    for filename, items in (("predictions", records), ("errors", errors)):
        with (output / f"{filename}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys(), delimiter=";")
            writer.writeheader()
            writer.writerows(items)
    (output / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2,
                                                   allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=e3.DEFAULT_MODEL)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--with-gold", action="store_true")
    modes.add_argument("--gold", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    train, validation, inputs = e2.load_splits()
    config = configuration(args, inputs)
    args.device, args.batch_size = config["bge"]["device"], config["bge"]["batch_size"]
    vectorizer = e0.TfidfVectorizer(analyzer="char_wb", ngram_range=e0.NGRAM_RANGE, norm="l2")
    vectorizer.fit(list(e0.documents(train).values()))
    run = args.gold or HERE / "results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(f"E3.1 | train {len(train)}, validation {len(validation)} | {run}", flush=True)
    if not args.gold:
        logits, timing = training_logits(args, train)
        run.mkdir(parents=True)
        models = fit(run, train, matrix(train, vectorizer, logits))
        models["with_bge"]["train_bge"] = timing
        evaluate(run, "validation", validation, vectorizer, config, models)
    if args.with_gold or args.gold:
        saved = read(run / "metrics.json")
        if saved["config"] != config or digest(GOLD) != read(BGE_RUN / "gold/metrics.json")["gold_sha256"]:
            raise ValueError("Validation setup or gold workbook changed")
        rows = read_gold()
        if e0.documents(rows).keys() & e0.documents(train + validation).keys():
            raise ValueError("Gold shares card IDs with train or validation")
        evaluate(run, "gold", rows, vectorizer, config, saved["models"])


if __name__ == "__main__":
    main()
