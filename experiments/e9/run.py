"""E9: train LoRA on Qwen3-0.6B, select by validation Macro F1 and optionally score gold."""

import argparse
import csv
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.nn import functional as F
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup, set_seed

from experiments import paths as layout
from experiments.e0 import gold, run as e0
from experiments.e0.gold import GOLD, digest, read_gold
from experiments.e2 import run as e2
from experiments.e9 import model as qwen

RESULTS = layout.results("e9")
LR = 1e-4
EFFECTIVE_BATCH = 8


def baselines():
    # Comparisons are diagnostics only. Qwen can be evaluated independently.
    folders = {}
    for key, name in (("e2", "e2"), ("e32", "e3_2")):
        try:
            folder = layout.latest(name) / "gold"
        except FileNotFoundError:
            continue
        if (folder / "metrics.json").is_file():
            folders[key] = folder
    return folders


def configuration(path, hashes):
    files = {}
    for name in ("config.json", "model.safetensors", "tokenizer_config.json", "tokenizer.json"):
        file = path / name
        if not file.is_file():
            raise FileNotFoundError(f"Файл {file} не найден. Проверьте завершение загрузки Qwen3.")
        with file.open("rb") as stream:
            files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if cfg["model_type"] != "qwen3" or cfg["hidden_size"] != 1024 or cfg["num_hidden_layers"] != 28:
        raise ValueError("Expected Qwen/Qwen3-0.6B")
    return {
        "backbone": "Qwen/Qwen3-0.6B", "files": files, "input_sha256": hashes,
        "code_sha256": {name: digest(Path(file)) for name, file in
                        (("run", __file__), ("model", qwen.__file__), ("e2", e2.__file__),
                         ("e0", e0.__file__), ("gold", gold.__file__))},
        "torch": torch.__version__, "transformers": transformers.__version__,
        "rank": qwen.RANK, "alpha": qwen.ALPHA, "dropout": qwen.DROPOUT,
        "targets": list(qwen.TARGETS), "codes": qwen.CODES, "instruction": qwen.INSTRUCTION,
        "labels_in_matrix_order": e2.LABELS, "max_card_tokens": e2.MAX_LENGTH,
        "seed": e2.SEED, "effective_batch": EFFECTIVE_BATCH, "learning_rate": LR,
        "objective": "next-token cross-entropy over vocabulary; inference restricted to 0/1/2",
    }


@torch.inference_mode()
def evaluate(model, loader, rows, codes, device):
    model.eval()
    start = time.monotonic()
    batches = []
    for batch in loader:
        logits = qwen.next_logits(model, batch, device)
        batches.append(logits.index_select(1, codes).softmax(-1).cpu())
    probs = torch.cat(batches).numpy()
    if not np.isfinite(probs).all() or len(probs) != len(rows):
        raise ValueError("Bad Qwen3 predictions")
    predicted = np.array(e2.LABELS)[probs.argmax(axis=1)].tolist()
    truth = np.array([row["label"] for row in rows])
    report = e0.metrics(truth, predicted, probs[:, e2.LABELS.index(e0.D)],
                        [(None, "")] * len(rows))
    return report, probs, time.monotonic() - start


def fit(args, config, tokenizer, model, codes, train, val):
    run = RESULTS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run.mkdir(parents=True)
    train_loader, train_info = qwen.make_loader(train, tokenizer, args.batch_size, training=True)
    val_loader, val_info = qwen.make_loader(val, tokenizer, args.batch_size)
    params = list(qwen.adapters(model).values())
    count = sum(p.numel() for p in params)
    total = sum(p.numel() for p in model.parameters())
    print(f"E9 | {args.device} | LoRA {count:,} / {total:,} ({count/total:.2%}) | {run}", flush=True)
    print(f"Train: {len(train)}, validation: {len(val)}, batch: {args.batch_size}, "
          f"эффективный batch: {EFFECTIVE_BATCH}", flush=True)
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=.01, foreach=False)
    steps = args.epochs * math.ceil(len(train) / EFFECTIVE_BATCH)
    schedule = get_linear_schedule_with_warmup(optimizer, round(.1 * steps), steps)
    best = -1.
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        loss_sum, processed = 0., 0
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(train_loader, desc=f"Эпоха {epoch}/{args.epochs}", unit="batch")
        for batch in progress:
            # Only the single answer position is supervised. Weight the final partial
            # accumulation group by its actual size, not the nominal batch size.
            if processed % EFFECTIVE_BATCH == 0:
                group_size = min(EFFECTIVE_BATCH, len(train) - processed)
            targets = codes.index_select(0, batch[-1].to(args.device))
            logits = qwen.next_logits(model, batch, args.device)
            loss = F.cross_entropy(logits, targets, reduction="sum")
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite training loss")
            (loss / group_size).backward()
            loss_sum += value
            processed += len(targets)
            if processed % EFFECTIVE_BATCH == 0 or processed == len(train):
                torch.nn.utils.clip_grad_norm_(params, 1., foreach=False, error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
            progress.set_postfix(loss=f"{loss_sum/processed:.4f}")
        report, probs, eval_seconds = evaluate(model, val_loader, val, codes, args.device)
        macro = report["macro avg"]["f1-score"]
        history.append({"epoch": epoch, "train_loss": loss_sum / len(train),
                        "validation_macro_f1": macro, "validation_seconds": eval_seconds,
                        "seconds": time.monotonic() - start})
        print(f"Эпоха {epoch}: loss {loss_sum/len(train):.4f}, validation Macro F1 {macro:.2%}, "
              f"Precision дублей {report[e0.D]['precision']:.2%}, "
              f"Recall дублей {report[e0.D]['recall']:.2%}", flush=True)
        if macro > best:
            best, best_epoch, best_report, best_probs = macro, epoch, report, probs
            qwen.save_adapter(model, run / "adapter.safetensors")
            print(f"Сохранён лучший адаптер, эпоха {epoch}", flush=True)
        e2.save_results(run, val, best_probs, {
            "experiment": "E9", "config": config, "device": args.device,
            "batch_size": args.batch_size, "epochs": args.epochs, "history": history,
            "trainable": count, "total": total, "best_epoch": best_epoch,
            "adapter_sha256": digest(run / "adapter.safetensors"),
            "tokenization": {"train": train_info, "validation": val_info},
            "validation": best_report,
        })
    print(f"Лучшая эпоха: {best_epoch}, validation Macro F1 {best:.2%}", flush=True)
    return run


def compare(rows, probs, folder, gold_hash):
    if json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["gold_sha256"] != gold_hash:
        raise ValueError("Gold differs from the baseline")
    with (folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        ref = {r["pair_id"]: r for r in csv.DictReader(stream, delimiter=";")}
    if ref.keys() != {r["pair_id"] for r in rows}:
        raise ValueError("Baseline uses different pair IDs")
    fixed, new = [], []
    for row, scores in zip(rows, probs, strict=True):
        old = ref[row["pair_id"]]
        if old["actual"] != row["label"]:
            raise ValueError(f"Label differs for {row['pair_id']}")
        before = old["predicted"] == row["label"]
        if before != (e2.LABELS[int(scores.argmax())] == row["label"]):
            (new if before else fixed).append(row["pair_id"])
    return {"fixed": fixed, "new_errors": new}


def score_gold(run, args, config, tokenizer, model, codes, train, val):
    saved = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    adapter = run / "adapter.safetensors"
    if (saved["experiment"] != "E9" or saved["config"] != config
            or saved["adapter_sha256"] != digest(adapter)):
        raise ValueError("Base model, adapter, inputs or code changed since validation")
    if len(saved["history"]) != saved["epochs"]:
        raise ValueError("Training did not finish")
    gold_hash = digest(GOLD)
    rows = read_gold()
    if e0.documents(rows).keys() & e0.documents(train + val).keys():
        raise ValueError("Gold overlaps train or validation")
    qwen.restore(model, adapter)
    loader, stats = qwen.make_loader(rows, tokenizer, args.batch_size)
    report, probs, seconds = evaluate(model, loader, rows, codes, args.device)
    comparisons = {f"comparison_to_{k}": compare(rows, probs, path, gold_hash)
                   for k, path in baselines().items()}
    print(f"Gold Macro F1 {report['macro avg']['f1-score']:.2%}, accuracy {report['accuracy']:.2%}")
    for key in e2.LABELS:
        v = report[key]
        print(f"{key:16} P {v['precision']:.2%}  R {v['recall']:.2%}  F1 {v['f1-score']:.2%}")
    e2.save_results(run / "gold", rows, probs, {
        "experiment": "E9", "gold": report, "gold_sha256": gold_hash, "seconds": seconds,
        "best_epoch": saved["best_epoch"], "adapter_sha256": saved["adapter_sha256"],
        "labels_in_matrix_order": e2.LABELS, "tokenization": stats, **comparisons,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=qwen.DEFAULT_MODEL)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, choices=[1, 2, 4, 8], default=4)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--with-gold", action="store_true")
    modes.add_argument("--gold", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epoch count must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS недоступен этому процессу. Запустите из терминала macOS.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    set_seed(e2.SEED)
    train, val, hashes = e2.load_splits()
    print(f"Проверка локальной модели {args.model}", flush=True)
    config = configuration(args.model, hashes)
    tokenizer, model = qwen.initialize(args.model, args.device)
    codes = torch.tensor(qwen.code_ids(tokenizer), device=args.device)
    inputs = (args, config, tokenizer, model, codes, train, val)
    run = args.gold or fit(*inputs)
    if args.gold or args.with_gold:
        score_gold(run, *inputs)
    else:
        print(f'Gold: .venv/bin/python -m experiments.e9.run --device {args.device} --gold "{run}"')


if __name__ == "__main__":
    main()
