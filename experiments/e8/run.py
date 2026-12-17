"""E8: adapt ruBERT with MLM, then train and evaluate the unchanged E7 classifier."""

import argparse
import csv
import gc
import json
from datetime import datetime
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import BertTokenizerFast, set_seed

from experiments import paths as layout
from experiments.e0 import run as e0
from experiments.e0.gold import GOLD, digest, read_gold
from experiments.e2 import run as e2
from experiments.e4 import run as e4
from experiments.e5 import run as e5
from experiments.e7 import run as e7
from experiments.e8 import corpus, mlm

EXPERIMENT = "E8-public" if layout.PUBLIC else "E8"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_splits():
    train, validation, hashes = e7.load_splits()
    baseline = read(layout.latest("e7") / "metrics.json")
    if (hashes != baseline["input_sha256"] or baseline["e7_sha256"] != digest(Path(e7.__file__))
            or baseline["code_sha256"] != e5.code_hashes()
            or read(corpus.MANIFEST)["code_sha256"] != digest(Path(corpus.__file__))):
        raise ValueError("E7 inputs, preprocessing or E8 corpus code changed")
    hashes["corpus"] = digest(corpus.MANIFEST)
    return train, validation, hashes


def transfer(model, encoder):
    weights = load_file(str(encoder / "model.safetensors"))
    key = "embeddings.word_embeddings.weight"
    initial = model.bert.embeddings.word_embeddings.weight.detach()
    if len(initial) != len(weights[key]) + 2:
        raise ValueError("Expected the original vocabulary plus [COL] and [VAL]")
    # Keep E7's freshly initialized pair-format tokens and classification head.
    weights[key] = torch.cat((weights[key], initial[-2:]))
    model.bert.load_state_dict(weights, strict=True)


def fit(args, encoder, train, validation, hashes):
    meta = read(encoder / "mlm.json")
    if (meta["inputs"] != hashes or meta["corpus"] != read(corpus.MANIFEST)
            or meta["mlm_sha256"] != digest(Path(mlm.__file__))
            or meta["encoder_sha256"] != digest(encoder / "model.safetensors")):
        raise ValueError("Incompatible MLM checkpoint")
    initialize, previous = e5.initialize, e7.RESULTS

    def adapted():
        tokenizer, model = initialize()
        transfer(model, encoder)
        return tokenizer, model

    # Reset all RNGs after MLM to match the E7 initialization and data order.
    set_seed(e2.SEED)
    try:
        e5.initialize = adapted
        e7.RESULTS = layout.results("e8")
        run = e7.fit(args, train, validation, hashes)
    finally:
        e5.initialize, e7.RESULTS = initialize, previous
    path = run / "metrics.json"
    saved = read(path)
    saved.update(experiment=EXPERIMENT, e8_sha256=digest(Path(__file__)), mlm=meta,
                 encoder_dir=str(encoder.resolve()), baseline_e7=layout.latest("e7").name)
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return run


def compare_to_e7(rows, probabilities):
    with (layout.latest("e7") / "gold/predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        before = {item["pair_id"]: item for item in csv.DictReader(stream, delimiter=";")}
    if set(before) != {row["pair_id"] for row in rows}:
        raise ValueError("E7 and E8 gold pairs differ")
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
    saved = read(run / "metrics.json")
    path = run / "model"
    if (saved.get("experiment") != EXPERIMENT or saved["input_sha256"] != hashes
            or saved["code_sha256"] != e5.code_hashes()
            or saved["e8_sha256"] != digest(Path(__file__))
            or saved["mlm"]["mlm_sha256"] != digest(Path(mlm.__file__))
            or saved["model_sha256"] != digest(path / "model.safetensors")):
        raise ValueError("E8 inputs, code or checkpoint differ from the validation run")
    baseline = read(layout.latest("e7") / "gold/metrics.json")
    if (digest(GOLD) != baseline["gold_sha256"]
            or baseline["model_sha256"] != read(layout.latest("e7") / "metrics.json")["model_sha256"]):
        raise ValueError("E7 gold evaluation differs from the baseline")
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
    changes = compare_to_e7(rows, probabilities)
    delta = report["macro avg"]["f1-score"] - baseline["gold"]["macro avg"]["f1-score"]
    print(f"Gold Macro F1: {report['macro avg']['f1-score']:.2%}, к E7: {100 * delta:+.2f} п.п.")
    for key in e2.LABELS:
        metrics = report[key]
        print(f"{key:16} P {metrics['precision']:.2%}  R {metrics['recall']:.2%}  "
              f"F1 {metrics['f1-score']:.2%}")
    print(f"Исправлено ошибок E7: {len(changes['fixed'])}, новых: {len(changes['new_errors'])}")
    e2.save_results(run / "gold", rows, probabilities, {
        "experiment": EXPERIMENT, "gold": report, "gold_sha256": baseline["gold_sha256"], "comparison_to_e7": changes,
        "baseline_e7": layout.latest("e7").name, "model_sha256": saved["model_sha256"],
        "labels_in_matrix_order": e2.LABELS, "best_epoch": saved["best_epoch"],
    })
    e4.save_attributes(run / "gold", details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--mlm-batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5, help="Classifier epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Classifier batch size")
    parser.add_argument("--encoder", type=Path, help="Reuse a completed E8 MLM directory")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--gold", type=Path, metavar="RUN_DIR", help="Evaluate a saved E8 run")
    modes.add_argument("--with-gold", action="store_true", help="Evaluate after checkpoint selection")
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.mlm_batch_size) < 1:
        parser.error("Batch sizes and epochs must be positive")
    if args.encoder and args.gold:
        parser.error("--gold loads a complete classifier and takes no --encoder")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS недоступен этому процессу. Проверьте запуск из терминала macOS.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    print(f"{EXPERIMENT} | {e2.MODEL_ID} | устройство: {args.device}", flush=True)
    splits = load_splits()
    run = args.gold
    if run is None:
        encoder = args.encoder
        if encoder is None:
            encoder = layout.results("e8") / "encoders" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            mlm.train(args, encoder, *splits)
            gc.collect()
            if args.device == "mps":
                torch.mps.empty_cache()
        print("Обучение классификатора E8", flush=True)
        run = fit(args, encoder, *splits)
    if args.gold or args.with_gold:
        score_gold(run, args.device, args.batch_size, *splits)
    else:
        print(f'Gold: .venv/bin/python -m experiments.e8.run --device {args.device} --gold "{run}"')


if __name__ == "__main__":
    main()
