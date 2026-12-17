"""E7: train the E5 model on the E6 split plus synthetic positives."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch
from transformers import BertTokenizerFast, set_seed

from experiments.e0 import run as e0
from experiments.e0.gold import GOLD, digest, read_gold
from experiments.e2 import run as e2
from experiments.e4 import run as e4
from experiments.e5 import run as e5
from experiments.e6 import run as e6
from experiments.e7 import augment

RESULTS = Path(__file__).resolve().parent / "results"
BASELINE = e6.RESULTS / "20261217-111201-416383"


def load_splits():
    train, validation, hashes = e6.load_splits()
    baseline = json.loads((BASELINE / "metrics.json").read_text(encoding="utf-8"))
    info = json.loads(augment.MANIFEST.read_text(encoding="utf-8"))
    if (hashes != baseline["input_sha256"] or hashes != info["inputs"]
            or baseline["e6_sha256"] != digest(Path(e6.__file__))
            or baseline["code_sha256"] != e5.code_hashes()
            or info["generator_sha256"] != digest(Path(augment.__file__))
            or info["extra_sha256"] != digest(augment.EXTRA)):
        raise ValueError("E6 baseline, augmentation code or data changed")
    extra = e0.load(augment.EXTRA)
    augment.validate(extra, train, validation)
    train.extend(extra)
    hashes.update(synthetic_positives=info["extra_sha256"], augmentation=digest(augment.MANIFEST))
    print(f"E7 | добавлено дублей: {len(extra)} | train: {dict(Counter(r['label'] for r in train))}")
    return train, validation, hashes


def fit(args, train, validation, hashes):
    # Keep E6's initialization, optimizer, scheduler and checkpoint selection intact.
    previous = e6.RESULTS
    try:
        e6.RESULTS = RESULTS
        run = e6.fit(args, train, validation, hashes)
    finally:
        e6.RESULTS = previous
    path = run / "metrics.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved.update(experiment="E7", e7_sha256=digest(Path(__file__)),
                 augmentation=json.loads(augment.MANIFEST.read_text(encoding="utf-8")))
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return run


def compare_to_e6(rows, probabilities):
    with (BASELINE / "gold/predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        before = {item["pair_id"]: item for item in csv.DictReader(stream, delimiter=";")}
    if set(before) != {row["pair_id"] for row in rows}:
        raise ValueError("E6 and E7 gold pairs differ")
    fixed, new_errors = [], []
    for row, scores in zip(rows, probabilities, strict=True):
        pair_id, label = row["pair_id"], row["label"]
        if before[pair_id]["actual"] != label:
            raise ValueError(f"Gold label differs for {pair_id}")
        old_correct = before[pair_id]["predicted"] == label
        new_correct = e2.LABELS[int(scores.argmax())] == label
        if old_correct != new_correct:
            (new_errors if old_correct else fixed).append(pair_id)
    return {"fixed": fixed, "new_errors": new_errors}


def score_gold(run, device, batch_size, train, validation, hashes):
    saved = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    path = run / "model"
    if (saved.get("experiment") != "E7" or saved["input_sha256"] != hashes
            or saved["code_sha256"] != e5.code_hashes()
            or saved["e6_sha256"] != digest(Path(e6.__file__))
            or saved["e7_sha256"] != digest(Path(__file__))
            or saved["model_sha256"] != digest(path / "model.safetensors")):
        raise ValueError("E7 inputs, code or checkpoint differ from the validation run")
    baseline = json.loads((BASELINE / "gold/metrics.json").read_text(encoding="utf-8"))
    if (digest(GOLD) != baseline["gold_sha256"]
            or baseline["model_sha256"] != json.loads((BASELINE / "metrics.json").read_text())["model_sha256"]):
        raise ValueError("E6 gold evaluation does not match the baseline")
    rows = read_gold()
    if e0.documents(rows).keys() & e0.documents(train + validation).keys():
        raise ValueError("Gold shares card IDs with train or validation")
    tokenizer = BertTokenizerFast.from_pretrained(path, local_files_only=True, fix_mistral_regex=False)
    model = e5.FusionModel.from_pretrained(path, local_files_only=True,
                                          attn_implementation="eager").to(device)
    if (model.config.id2label != dict(enumerate(e2.LABELS))
            or model.config.comparison_features != e5.features.FEATURE_NAMES):
        raise ValueError("Unexpected checkpoint class or feature order")
    loader, details = e5.make_loader(rows, tokenizer, batch_size)
    report, probabilities = e2.evaluate(model, loader, rows, device)
    changes = compare_to_e6(rows, probabilities)
    delta = report["macro avg"]["f1-score"] - baseline["gold"]["macro avg"]["f1-score"]
    print(f"Gold Macro F1: {report['macro avg']['f1-score']:.2%}, к E6: {100 * delta:+.2f} п.п.")
    for key in e2.LABELS:
        metrics = report[key]
        print(f"{key:16} P {metrics['precision']:.2%}  R {metrics['recall']:.2%}  "
              f"F1 {metrics['f1-score']:.2%}")
    print(f"Исправлено ошибок E6: {len(changes['fixed'])}, новых: {len(changes['new_errors'])}")
    e2.save_results(run / "gold", rows, probabilities, {
        "gold": report, "gold_sha256": baseline["gold_sha256"], "comparison_to_e6": changes,
        "comparison_to_e5": e6.compare_to_e5(rows, probabilities), "baseline_e6": BASELINE.name,
        "model_sha256": saved["model_sha256"], "labels_in_matrix_order": e2.LABELS,
        "best_epoch": saved["best_epoch"],
    })
    e4.save_attributes(run / "gold", details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--gold", type=Path, metavar="RUN_DIR", help="Evaluate a saved E7 run")
    modes.add_argument("--with-gold", action="store_true", help="Evaluate after checkpoint selection")
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        parser.error("Batch size and epochs must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS недоступен этому процессу. Проверьте запуск из терминала macOS.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    set_seed(e2.SEED)
    print(f"E7 | {e2.MODEL_ID} | устройство: {args.device} | batch: {args.batch_size}")
    splits = load_splits()
    run = args.gold or fit(args, *splits)
    if args.gold or args.with_gold:
        score_gold(run, args.device, args.batch_size, *splits)
    else:
        print(f'Gold: .venv/bin/python -m experiments.e7.run --device {args.device} --gold "{run}"')


if __name__ == "__main__":
    main()
