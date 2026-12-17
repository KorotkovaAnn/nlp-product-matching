"""E4: the E2 cross-encoder with per-card technical attributes appended as text."""

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import torch
import transformers
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    BertForSequenceClassification,
    BertTokenizerFast,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
    set_seed,
)

from experiments import paths as layout
from experiments.e0 import run as e0
from experiments.e0.gold import GOLD, digest, read_gold
from experiments.e2 import run as e2
from experiments.e4 import attributes


RESULTS = layout.results("e4")


def code_hashes():
    return {name: digest(Path(path)) for name, path in (
        ("e4", __file__), ("attributes", attributes.__file__), ("e2", e2.__file__),
        ("e0", e0.__file__),
    )}


def serialize(row, side, fields):
    base = e2.card(row, side)
    extra = "".join(f" [COL] {key} [VAL] {' , '.join(values)}"
                    for key, values in fields.items())
    return base + extra


def make_loader(rows, tokenizer, batch_size, *, training=False):
    details = []
    pairs = []
    for row in rows:
        fields = {s: attributes.extract_attributes(row[f"name_{s}"]) for s in "ab"}
        details.append({"pair_id": row["pair_id"], **fields})
        pairs.append(sorted(serialize(row, s, fields[s]) for s in "ab"))
    left, right = zip(*pairs)
    encoded = tokenizer(list(left), list(right), padding=False, truncation=False)
    lengths = [len(ids) for ids in encoded["input_ids"]]
    truncated = sum(length > e2.MAX_LENGTH for length in lengths)
    if truncated:
        encoded = tokenizer(list(left), list(right), padding=False, truncation="longest_first",
                            max_length=e2.MAX_LENGTH)
    items = []
    for i, row in enumerate(rows):
        item = {key: values[i] for key, values in encoded.items()}
        if training:
            item["labels"] = e2.LABELS.index(row["label"])
        items.append(item)
    loader = DataLoader(items, batch_size=batch_size, shuffle=training,
                        collate_fn=DataCollatorWithPadding(tokenizer), num_workers=0)
    stats = {"pairs": len(rows), "max_tokens": max(lengths), "truncated": truncated,
             "pairs_with_attributes": sum(bool(d["a"] or d["b"]) for d in details)}
    return loader, details, stats


def save_attributes(folder, details):
    with (folder / "attributes.jsonl").open("w", encoding="utf-8") as stream:
        for item in details:
            print(json.dumps(item, ensure_ascii=False), file=stream)


def fit(args, train, validation, hashes):
    tokenizer, model = e2.initialize()
    model.to(args.device)
    train_loader, _, train_stats = make_loader(train, tokenizer, args.batch_size, training=True)
    val_loader, val_fields, val_stats = make_loader(validation, tokenizer, args.batch_size)
    output = RESULTS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    print(f"Train: {train_stats}\nValidation: {val_stats}\nКаталог: {output}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=e2.LEARNING_RATE, weight_decay=0.01,
                                  foreach=False)
    steps = args.epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, round(0.1 * steps), steps)
    best_f1 = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        total_loss = 0.0
        progress = tqdm(train_loader, desc=f"Эпоха {epoch}/{args.epochs}", unit="batch")
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch.to(args.device)).loss
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
            optimizer.step()
            scheduler.step()
            total_loss += value * len(batch["labels"])
            progress.set_postfix(loss=f"{value:.4f}")
        report, probabilities = e2.evaluate(model, val_loader, validation, args.device)
        macro = report["macro avg"]["f1-score"]
        history.append({"epoch": epoch, "train_loss": total_loss / len(train),
                        "validation_macro_f1": macro, "seconds": time.monotonic() - start})
        print(f"Эпоха {epoch}: loss {total_loss / len(train):.4f}, validation Macro F1 {macro:.2%}, "
              f"Precision дублей {report[e0.D]['precision']:.2%}, "
              f"Recall дублей {report[e0.D]['recall']:.2%}", flush=True)
        if macro > best_f1:
            best_f1 = macro
            best_epoch = epoch
            best_report = report
            best_probabilities = probabilities
            model.save_pretrained(output / "model", safe_serialization=True)
            tokenizer.save_pretrained(output / "model")
            print(f"Сохранена лучшая модель, эпоха {epoch}", flush=True)

    metadata = {
        "experiment": "E4", "backbone": e2.MODEL_ID, "revision": e2.REVISION,
        "device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
        "labels_in_matrix_order": e2.LABELS, "seed": e2.SEED, "learning_rate": e2.LEARNING_RATE,
        "batch_size": args.batch_size, "max_length": e2.MAX_LENGTH, "epochs": args.epochs,
        "input_sha256": hashes, "code_sha256": code_hashes(),
        "model_sha256": digest(output / "model/model.safetensors"),
        "inputs": {"train": train_stats, "validation": val_stats},
        "history": history, "best_epoch": best_epoch, "validation": best_report,
    }
    save_attributes(output, val_fields)
    e2.save_results(output, validation, best_probabilities, metadata)
    print(f"Лучшая эпоха: {best_epoch}, validation Macro F1: {best_f1:.2%}")
    return output


def score_gold(run, device, batch_size, train, validation, hashes):
    saved = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    path = run / "model"
    if (saved.get("experiment") != "E4" or saved["input_sha256"] != hashes
            or saved["code_sha256"] != code_hashes()
            or saved["model_sha256"] != digest(path / "model.safetensors")):
        raise ValueError("E4 code, inputs or checkpoint differ from the validation run")
    baseline = json.loads((e0.RESULTS / "gold/metrics.json").read_text(encoding="utf-8"))
    if digest(GOLD) != baseline["gold_sha256"]:
        raise ValueError("Gold differs from the E0 test")
    rows = read_gold()
    if e0.documents(rows).keys() & e0.documents(train + validation).keys():
        raise ValueError("Gold shares card IDs with train or validation")
    tokenizer = BertTokenizerFast.from_pretrained(path, local_files_only=True,
                                                 fix_mistral_regex=False)
    model = BertForSequenceClassification.from_pretrained(
        path, local_files_only=True, attn_implementation="eager"
    ).to(device)
    if model.config.id2label != dict(enumerate(e2.LABELS)):
        raise ValueError("Unexpected checkpoint class order")
    loader, fields, stats = make_loader(rows, tokenizer, batch_size)
    report, probabilities = e2.evaluate(model, loader, rows, device)
    print(f"Gold Macro F1: {report['macro avg']['f1-score']:.2%}")
    for key in e2.LABELS:
        values = report[key]
        print(f"{key:16} P {values['precision']:.2%}  R {values['recall']:.2%}  "
              f"F1 {values['f1-score']:.2%}")
    e2.save_results(run / "gold", rows, probabilities, {
        "gold": report, "gold_sha256": baseline["gold_sha256"], "inputs": stats,
        "model_sha256": saved["model_sha256"], "labels_in_matrix_order": e2.LABELS,
        "best_epoch": saved["best_epoch"],
    })
    save_attributes(run / "gold", fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--gold", type=Path, metavar="RUN_DIR", help="Evaluate a saved E4 run")
    modes.add_argument("--with-gold", action="store_true", help="Evaluate after checkpoint selection")
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        parser.error("Batch size and epochs must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS недоступен этому процессу. Проверьте запуск из терминала macOS.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    set_seed(e2.SEED)
    print(f"E4 | {e2.MODEL_ID} | устройство: {args.device} | batch: {args.batch_size}", flush=True)
    splits = e2.load_splits()
    run = args.gold or fit(args, *splits)
    if args.gold or args.with_gold:
        score_gold(run, args.device, args.batch_size, *splits)
    else:
        print(f'Gold: .venv/bin/python -m experiments.e4.run --device {args.device} --gold "{run}"')


if __name__ == "__main__":
    main()
