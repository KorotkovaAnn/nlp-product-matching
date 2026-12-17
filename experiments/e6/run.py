"""Train the E5 architecture from ruBERT with a fixed set of mined negatives."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch
from transformers import BertTokenizerFast, set_seed

from experiments import paths as layout
from experiments.e0 import run as e0
from experiments.e0.gold import GOLD, digest, read_gold
from experiments.e2 import run as e2
from experiments.e4 import run as e4
from experiments.e5 import run as e5
from experiments.e6 import mine


RESULTS = layout.results("e6")


def mining_info():
    if layout.PUBLIC:
        layout.check_public_inputs()
        # The published negatives were mined once with the original E5.
        # The new E5 run is only a comparison baseline.
        return {"source": "public", "selected": 52, "extra_sha256": digest(mine.EXTRA)}
    return json.loads(mine.MANIFEST.read_text(encoding="utf-8"))


def load_splits():
    train, validation, hashes = e2.load_splits()
    info = mining_info()
    if not layout.PUBLIC and (hashes != info["splits"] or digest(GOLD) != info["gold_sha256"]
            or digest(mine.EXTRA) != info["extra_sha256"]
            or digest(mine.CATALOG) != info["catalog_sha256"]
            or digest(Path(mine.__file__)) != info["mining_code_sha256"]):
        raise ValueError("Mining inputs changed. Check the E6 manifest before training.")
    extra = e0.load(mine.EXTRA)
    if len(extra) != info["selected"] or any(
        row["label"] != e0.N or (not layout.PUBLIC and row["e5_prediction"] != e0.D) for row in extra
    ):
        raise ValueError("Expected only E5 false positives with negative silver labels")
    extra_ids = set(e0.documents(extra))
    reserved = set(e0.documents(train + validation)) | mine.gold_ids()
    if len(extra_ids) != 2 * len(extra) or extra_ids & reserved:
        raise ValueError("Repeated or reserved card IDs in E6")
    # Strip mining scores and diagnostic fields before constructing training examples.
    fields = tuple(train[0])
    train.extend({key: row[key] for key in fields} for row in extra)
    hashes["hard_negatives"] = info["extra_sha256"]
    hashes["mining_manifest"] = digest(mine.MANIFEST)
    print(f"Добавлено пар: {len(extra)}. Классы train: {dict(Counter(r['label'] for r in train))}")
    return train, validation, hashes


def fit(args, train, validation, hashes):
    # Reuse the frozen E5 trainer, including initialization, optimizer and model selection.
    previous = e5.RESULTS
    try:
        e5.RESULTS = RESULTS
        run = e5.fit(args, train, validation, hashes)
    finally:
        e5.RESULTS = previous
    path = run / "metrics.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved.update(experiment="E6", architecture="E5", e6_sha256=digest(Path(__file__)),
                 train_counts=dict(Counter(row["label"] for row in train)),
                 mining=mining_info())
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return run


def compare_to_e5(rows, probabilities):
    folder = layout.latest("e5") / "gold"
    with (folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        baseline = {item["pair_id"]: item for item in csv.DictReader(stream, delimiter=";")}
    if set(baseline) != {row["pair_id"] for row in rows}:
        raise ValueError("E5 and E6 evaluation pairs differ")
    fixed, new_errors = [], []
    for row, scores in zip(rows, probabilities, strict=True):
        pair_id = row["pair_id"]
        before = baseline[pair_id]
        if before["actual"] != row["label"]:
            raise ValueError(f"Reference label changed for {pair_id}")
        old_correct = before["predicted"] == row["label"]
        new_correct = e2.LABELS[int(scores.argmax())] == row["label"]
        if old_correct != new_correct:
            (new_errors if old_correct else fixed).append(pair_id)
    return {"fixed": fixed, "new_errors": new_errors}


def score_gold(run, device, batch_size, train, validation, hashes):
    saved = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    path = run / "model"
    if (saved.get("experiment") != "E6" or saved["input_sha256"] != hashes
            or saved["code_sha256"] != e5.code_hashes() or saved["e6_sha256"] != digest(Path(__file__))
            or saved["model_sha256"] != digest(path / "model.safetensors")):
        raise ValueError("E6 code, inputs or checkpoint differ from the validation run")
    baseline = json.loads((layout.latest("e5") / "gold/metrics.json").read_text(encoding="utf-8"))
    if (digest(GOLD) != baseline["gold_sha256"] or
            (not layout.PUBLIC and baseline["model_sha256"] != saved["mining"]["e5_model_sha256"])):
        raise ValueError("Gold or E5 checkpoint differs from the original experiment")
    rows = read_gold()
    if e0.documents(rows).keys() & e0.documents(train + validation).keys():
        raise ValueError("Gold shares card IDs with train or validation")
    tokenizer = BertTokenizerFast.from_pretrained(path, local_files_only=True,
                                                 fix_mistral_regex=False)
    model = e5.FusionModel.from_pretrained(path, local_files_only=True,
                                           attn_implementation="eager").to(device)
    if (model.config.id2label != dict(enumerate(e2.LABELS))
            or model.config.comparison_features != e5.features.FEATURE_NAMES):
        raise ValueError("Unexpected checkpoint class or feature order")
    loader, details = e5.make_loader(rows, tokenizer, batch_size)
    report, probabilities = e2.evaluate(model, loader, rows, device)
    changes = compare_to_e5(rows, probabilities)
    delta = report["macro avg"]["f1-score"] - baseline["gold"]["macro avg"]["f1-score"]
    print(f"Gold Macro F1: {report['macro avg']['f1-score']:.2%}, к E5: {100 * delta:+.2f} п.п.")
    for key in e2.LABELS:
        values = report[key]
        print(f"{key:16} P {values['precision']:.2%}  R {values['recall']:.2%}  "
              f"F1 {values['f1-score']:.2%}")
    print(f"Исправлено ошибок E5: {len(changes['fixed'])}, новых: {len(changes['new_errors'])}")
    e2.save_results(run / "gold", rows, probabilities, {
        "gold": report, "gold_sha256": baseline["gold_sha256"], "comparison_to_e5": changes,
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
    modes.add_argument("--gold", type=Path, metavar="RUN_DIR", help="Evaluate a saved E6 run")
    modes.add_argument("--with-gold", action="store_true", help="Evaluate after checkpoint selection")
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        parser.error("Batch size and epochs must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS недоступен этому процессу. Проверьте запуск из терминала macOS.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    set_seed(e2.SEED)
    print(f"E6 | {e2.MODEL_ID} | устройство: {args.device} | batch: {args.batch_size}", flush=True)
    splits = load_splits()
    run = args.gold or fit(args, *splits)
    if args.gold or args.with_gold:
        score_gold(run, args.device, args.batch_size, *splits)
    else:
        print(f'Gold: .venv/bin/python -m experiments.e6.run --device {args.device} --gold "{run}"')


if __name__ == "__main__":
    main()
