"""Fine-tune a three-class ruBERT cross-encoder or evaluate a saved run on gold."""

import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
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


MODEL_ID = "DeepPavlov/rubert-base-cased"
REVISION = "4036cab694767a299f2b9e6492909664d9414229"
RESULTS = layout.results("e2")
LABELS = e0.LABELS
MAX_LENGTH = 256
LEARNING_RATE = 2e-5
SEED = 42


def load_splits():
    baseline = json.loads((e0.RESULTS / "metrics.json").read_text(encoding="utf-8"))
    paths = {s: e0.DATA / f"{s}_pairs.csv" for s in ("train", "validation")}
    hashes = {s: digest(path) for s, path in paths.items()}
    if hashes != baseline["input_sha256"] or digest(Path(e0.__file__)) != baseline["code_sha256"]:
        raise ValueError("Inputs or E0 preprocessing differ from the baseline")
    train = e0.load(paths["train"])
    validation = e0.load(paths["validation"])
    if e0.documents(train).keys() & e0.documents(validation).keys():
        raise ValueError("Train and validation share row IDs")
    return train, validation, hashes


def card(row, side):
    name = e0.tokens(e0.normalize(row[f"name_{side}"]))
    article = e0.normalize(row[f"article_{side}"])
    unit = e0.normalize(row[f"unit_{side}"])
    return (f"[COL] название [VAL] {name} [COL] артикул [VAL] {article} "
            f"[COL] единица [VAL] {unit}")


def make_loader(rows, tokenizer, batch_size, *, training=False):
    # A canonical order makes inference invariant to swapping the two cards.
    pairs = [sorted((card(row, "a"), card(row, "b"))) for row in rows]
    left, right = zip(*pairs)
    encoded = tokenizer(list(left), list(right), truncation="longest_first",
                        max_length=MAX_LENGTH, padding=False)
    items = []
    for i, row in enumerate(rows):
        item = {key: values[i] for key, values in encoded.items()}
        if training:
            item["labels"] = LABELS.index(row["label"])
        items.append(item)
    return DataLoader(items, batch_size=batch_size, shuffle=training,
                      collate_fn=DataCollatorWithPadding(tokenizer), num_workers=0)


def initialize():
    source = {"revision": REVISION, "local_files_only": True}
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_ID, **source)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[COL]", "[VAL]"]})
    model = BertForSequenceClassification.from_pretrained(
        MODEL_ID, **source, use_safetensors=False, weights_only=True,
        attn_implementation="eager", num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={name: i for i, name in enumerate(LABELS)},
    )
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    return tokenizer, model


@torch.inference_mode()
def evaluate(model, loader, rows, device):
    model.eval()
    batches = []
    for batch in loader:
        logits = model(**batch.to(device)).logits
        batches.append(logits.float().softmax(dim=-1).cpu())
    probabilities = torch.cat(batches).numpy()
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("Non-finite model probabilities")
    truth = np.array([row["label"] for row in rows])
    predicted = np.array(LABELS)[probabilities.argmax(axis=1)].tolist()
    report = e0.metrics(truth, predicted, probabilities[:, LABELS.index(e0.D)],
                        [(None, "")] * len(rows))
    return report, probabilities


def save_results(output, rows, probabilities, metadata):
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for row, scores in zip(rows, probabilities, strict=True):
        records.append({
            "pair_id": row["pair_id"], "actual": row["label"],
            "predicted": LABELS[int(scores.argmax())],
            **{f"p_{key}": round(float(value), 8) for key, value in zip(LABELS, scores)},
            **{key: row[key] for key in ("name_a", "name_b", "unit_a", "unit_b",
                                         "article_a", "article_b")},
        })
    errors = [r for r in records if r["predicted"] != r["actual"]]
    for name, entries in (("predictions", records), ("errors", errors)):
        with (output / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys(), delimiter=";")
            writer.writeheader()
            writer.writerows(entries)
    (output / "metrics.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Ошибок: {len(errors)} из {len(rows)}. Результаты: {output}", flush=True)


def train_model(args, train, validation, hashes):
    tokenizer, model = initialize()
    model.to(args.device)
    train_loader = make_loader(train, tokenizer, args.batch_size, training=True)
    val_loader = make_loader(validation, tokenizer, args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01,
                                  foreach=False)
    steps = args.epochs * len(train_loader)
    schedule = get_linear_schedule_with_warmup(optimizer, round(0.1 * steps), steps)
    output = RESULTS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    print(f"Train: {len(train)}, validation: {len(validation)}. Каталог: {output}", flush=True)
    history = []
    best_f1 = -1.0
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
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
            schedule.step()
            total_loss += value * len(batch["labels"])
            progress.set_postfix(loss=f"{value:.4f}")
        report, probabilities = evaluate(model, val_loader, validation, args.device)
        macro = report["macro avg"]["f1-score"]
        history.append({"epoch": epoch, "train_loss": total_loss / len(train),
                        "validation_macro_f1": macro, "seconds": time.monotonic() - started})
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
        "backbone": MODEL_ID, "revision": REVISION, "device": args.device,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "labels_in_matrix_order": LABELS, "seed": SEED, "learning_rate": LEARNING_RATE,
        "batch_size": args.batch_size, "max_length": MAX_LENGTH, "epochs": args.epochs,
        "input_sha256": hashes, "code_sha256": digest(Path(__file__)),
        "model_sha256": digest(output / "model/model.safetensors"),
        "history": history, "best_epoch": best_epoch, "validation": best_report,
    }
    save_results(output, validation, best_probabilities, metadata)
    print(f"Лучшая эпоха: {best_epoch}, validation Macro F1: {best_f1:.2%}")
    return output


def score_gold(args, train, validation, hashes):
    run = args.gold
    saved = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    path = run / "model"
    if (hashes != saved["input_sha256"] or saved["code_sha256"] != digest(Path(__file__))
            or saved["model_sha256"] != digest(path / "model.safetensors")):
        raise ValueError("E2 code, data or model changed after validation")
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
    ).to(args.device)
    if model.config.id2label != dict(enumerate(LABELS)):
        raise ValueError("Unexpected checkpoint class order")
    loader = make_loader(rows, tokenizer, args.batch_size)
    report, probabilities = evaluate(model, loader, rows, args.device)
    print(f"Gold Macro F1: {report['macro avg']['f1-score']:.2%}")
    save_results(run / "gold", rows, probabilities, {
        "gold": report, "gold_sha256": baseline["gold_sha256"],
        "model_sha256": saved["model_sha256"], "labels_in_matrix_order": LABELS,
        "best_epoch": saved["best_epoch"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--with-gold", action="store_true")
    modes.add_argument("--gold", type=Path, metavar="RUN_DIR", help="Score an existing run on gold")
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        parser.error("Batch size and epochs must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS недоступен этому процессу. Проверьте запуск из терминала macOS.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    set_seed(SEED)
    print(f"E2 | {MODEL_ID} | устройство: {args.device} | batch: {args.batch_size}", flush=True)
    splits = load_splits()
    if not args.gold:
        args.gold = train_model(args, *splits)
        if not args.with_gold:
            print(f'Gold: python -m experiments.e2.run --device {args.device} --gold "{args.gold}"')
            return
    score_gold(args, *splits)


if __name__ == "__main__":
    main()
