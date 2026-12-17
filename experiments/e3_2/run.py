"""E3.2: stack grouped out-of-fold ruBERT probabilities on the 63 E3.1 features."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import catboost
import numpy as np
import torch
import transformers
from catboost import CatBoostClassifier, Pool

from experiments import paths as layout
from experiments.e0 import run as e0
from experiments.e0.gold import GOLD, digest, read_gold
from experiments.e1 import run as e1
from experiments.e2 import run as e2
from experiments.e3_1 import run as base
from experiments.e3_2 import oof, prepare

RESULTS = layout.results("e3_2")
NAMES = base.NAMES + [f"rubert_{label}" for label in e2.LABELS]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=";"))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def inputs():
    train, val, hashes = e2.load_splits()
    ref = base.read(layout.latest("e2") / "metrics.json")
    manifest = base.read(prepare.MANIFEST)
    cfg = manifest["e31_config"]
    if (hashes != manifest["inputs"] or hashes != ref["input_sha256"]
            or digest(prepare.TABLE) != manifest["table_sha256"]
            or digest(Path(prepare.__file__)) != manifest["prepare_sha256"]
            or digest(Path(prepare.mine.__file__)) != manifest["mine_sha256"]
            or cfg != base.read(layout.latest("e3_1") / "metrics.json")["config"]
            or cfg["code_sha256"] != digest(Path(base.__file__))
            or cfg["e5_code"] != base.e5.code_hashes()
            or cfg["e1_code"] != digest(Path(e1.__file__))
            or cfg["parameters"] != e1.PARAMETERS or cfg["features"] != base.NAMES
            or cfg["catboost"] != catboost.__version__
            or ref["code_sha256"] != digest(Path(e2.__file__))
            or ref["labels_in_matrix_order"] != e2.LABELS):
        raise ValueError("Frozen E2, E3.1 or fold inputs have changed")
    table = read_csv(prepare.TABLE)
    if [r["pair_id"] for r in table] != [r["pair_id"] for r in train]:
        raise ValueError("Train order changed")
    folds = np.array([int(r["fold"]) for r in table])
    prepare.validate(train, np.array([int(r["group"]) for r in table]), folds)
    vectorizer = e0.TfidfVectorizer(analyzer="char_wb", ngram_range=e0.NGRAM_RANGE, norm="l2")
    vectorizer.fit(list(e0.documents(train).values()))
    x = base.matrix(train, vectorizer, np.array([float(r["bge_logit"]) for r in table]))
    return train, val, ref, folds, vectorizer, x


def reference(rows, folder):
    records = read_csv(folder / "predictions.csv")
    data = {x["pair_id"]: x for x in records}
    if len(records) != len(rows) or data.keys() != {r["pair_id"] for r in rows}:
        raise ValueError(f"Different reference pairs in {folder}")
    ordered = [data[r["pair_id"]] for r in rows]
    for r, old in zip(rows, ordered, strict=True):
        if old["actual"] != r["label"] or any(
                old[k] != r[k] for k in ("name_a", "name_b", "unit_a", "unit_b",
                                          "article_a", "article_b")):
            raise ValueError(f"Reference differs for {r['pair_id']}")
    return ordered


def changes(rows, predicted, old):
    fixed, new = [], []
    for row, label, previous in zip(rows, predicted, old, strict=True):
        before = previous["predicted"] == row["label"]
        if before != (label == row["label"]):
            (new if before else fixed).append(row["pair_id"])
    return {"fixed": fixed, "new_errors": new}


def evaluate(run, split, rows, vectorizer, meta):
    sub = "gold" if split == "gold" else ""
    e2_dir, e31_dir = layout.latest("e2") / sub, layout.latest("e3_1") / sub
    src = base.read(e31_dir / "metrics.json")
    if (base.read(e2_dir / "metrics.json")["model_sha256"] != meta["config"]["e2_model"]
            or src["bge_predictions_sha256"] != digest(layout.latest("e3") / sub / "predictions.csv")):
        raise ValueError("Unexpected cached evaluation scores")
    previous = reference(rows, e31_dir)
    bert = reference(rows, e2_dir)
    probs = np.array([[float(r[f"p_{label}"]) for label in e2.LABELS] for r in bert])
    oof.check_probs(probs, len(rows))
    x = base.matrix(rows, vectorizer, base.cached_logits(layout.latest("e3") / sub, rows))
    pool = Pool(np.column_stack((x, probs)), feature_names=NAMES)
    if digest(run / "stack.cbm") != meta["model_sha256"]:
        raise ValueError("Stack checkpoint changed")
    model = CatBoostClassifier().load_model(str(run / "stack.cbm"))
    report, labels, pred = e1.score(model, pool, rows)
    comparison = changes(rows, labels, previous)
    baseline = src[split]["macro avg"]["f1-score"]
    macro = report["macro avg"]["f1-score"]
    print(f"{split} | Macro F1 {macro:.2%} | к E3.1 {100*(macro-baseline):+.2f} п.п.")
    for key in e2.LABELS:
        v = report[key]
        print(f"{key:16} P {v['precision']:.2%}  R {v['recall']:.2%}  F1 {v['f1-score']:.2%}")
    print(f"Исправлено ошибок E3.1: {len(comparison['fixed'])}, новых: {len(comparison['new_errors'])}")
    e2.save_results(run / sub, rows, pred, {
        **meta, split: report, "comparison_to_e31": comparison,
        "comparison_to_e2": changes(rows, labels, bert),
        "e2_predictions_sha256": digest(e2_dir / "predictions.csv"),
        "e31_predictions_sha256": digest(e31_dir / "predictions.csv"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--resume", type=Path, help="Reuse completed fold predictions")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--gold", type=Path, metavar="RUN_DIR")
    modes.add_argument("--with-gold", action="store_true")
    args = parser.parse_args()
    if args.resume and args.gold:
        parser.error("--resume and --gold are mutually exclusive")
    if not args.gold:
        if args.device == "mps" and not torch.backends.mps.is_available():
            parser.error("MPS недоступен этому процессу. Запустите из терминала macOS.")
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable")
    train, val, ref, folds, vectorizer, x = inputs()
    run = args.gold or args.resume or RESULTS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    config = {"manifest": digest(prepare.MANIFEST), "code": digest(Path(__file__)),
              "oof_code": digest(Path(oof.__file__)), "e2_model": ref["model_sha256"],
              "e2_run": layout.latest("e2").name, "e31_run": layout.latest("e3_1").name,
              "e2_reference": digest(layout.latest("e2") / "metrics.json"), "features": NAMES,
              "parameters": e1.PARAMETERS, "labels_in_matrix_order": e2.LABELS,
              "folds": prepare.FOLDS, "epochs": ref["best_epoch"], "schedule_epochs": ref["epochs"],
              "seed": ref["seed"], "torch": torch.__version__, "transformers": transformers.__version__}
    if not args.gold:
        spec = {**config, "device": args.device}
        if args.resume:
            if base.read(run / "config.json") != spec or (run / "metrics.json").exists():
                raise ValueError("Incompatible or completed run. Use --gold for a fitted model.")
        else:
            run.mkdir(parents=True)
            save(run / "config.json", spec)
        print(f"E3.2 | {args.device} | {run}", flush=True)
        probs, history = oof.collect(run, train, folds, ref, args.device)
        pool = Pool(np.column_stack((x, probs)), label=[r["label"] for r in train],
                    feature_names=NAMES)
        model = CatBoostClassifier(**e1.PARAMETERS)
        model.fit(pool)
        model.save_model(str(run / "stack.cbm"))
        evaluate(run, "validation", val, vectorizer, {
            "experiment": "E3.2", "config": config, "device": args.device,
            "model_sha256": digest(run / "stack.cbm"), "history": history,
            "importance": dict(zip(NAMES, model.feature_importances_.tolist(), strict=True)),
        })
    if args.with_gold or args.gold:
        saved = base.read(run / "metrics.json")
        if (saved["config"] != config or any(digest(GOLD) != base.read(path / "gold/metrics.json")["gold_sha256"]
                                             for path in (layout.latest("e2"), layout.latest("e3_1")))):
            raise ValueError("Validation configuration or gold file changed")
        rows = read_gold()
        if e0.documents(rows).keys() & e0.documents(train + val).keys():
            raise ValueError("Gold overlaps train or validation")
        evaluate(run, "gold", rows, vectorizer, {
            "experiment": "E3.2", "config": config, "model_sha256": saved["model_sha256"],
            "gold_sha256": digest(GOLD),
        })


if __name__ == "__main__":
    main()
