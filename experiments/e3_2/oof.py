"""Out-of-fold E2 probabilities. Never select checkpoints using the held-out fold."""

import gc
import json
import math
import time

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup, set_seed

from experiments.e0.gold import digest
from experiments.e2 import run as e2
from experiments.e3_2 import prepare


def train_fold(train, held, reference, device):
    set_seed(reference["seed"])
    tokenizer, model = e2.initialize()
    model.to(device)
    batch_size = reference["batch_size"]
    loader = e2.make_loader(train, tokenizer, batch_size, training=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=e2.LEARNING_RATE,
                                  weight_decay=.01, foreach=False)
    # Match the schedule of E2's five-epoch run up to its selected fourth epoch.
    steps = len(loader) * reference["epochs"]
    schedule = get_linear_schedule_with_warmup(optimizer, round(.1 * steps), steps)
    losses = []
    for epoch in range(1, reference["best_epoch"] + 1):
        model.train()
        total = 0.
        for batch in tqdm(loader, desc=f"Эпоха {epoch}/{reference['best_epoch']}", unit="batch"):
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch.to(device)).loss
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=False)
            optimizer.step()
            schedule.step()
            total += value * len(batch["labels"])
        losses.append(total / len(train))
    # Predict once, after a fixed number of updates. No held-out labels in the loader.
    model.eval()
    with torch.inference_mode():
        batches = [model(**batch.to(device)).logits.float().softmax(-1).cpu()
                   for batch in e2.make_loader(held, tokenizer, batch_size)]
    return torch.cat(batches).numpy(), losses


def check_probs(probs, size):
    if (probs.shape != (size, len(e2.LABELS)) or not np.isfinite(probs).all()
            or np.any(probs < 0) or np.any(probs > 1)
            or not np.allclose(probs.sum(axis=1), 1., atol=1e-6)):
        raise ValueError("Invalid ruBERT probabilities")


def collect(run, rows, folds, reference, device):
    output = np.full((len(rows), len(e2.LABELS)), np.nan)
    history = []
    for k in range(1, prepare.FOLDS + 1):
        path = run / f"fold_{k}.json"
        idx = np.flatnonzero(folds == k)
        held = [rows[i] for i in idx]
        fit = [rows[i] for i in np.flatnonzero(folds != k)]
        ids = [row["pair_id"] for row in held]
        print(f"Часть {k}/{prepare.FOLDS} | обучение {len(fit)}, прогноз {len(held)}", flush=True)
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["pair_ids"] != ids:
                raise ValueError("Different held-out pairs in saved fold")
            probs = np.array(saved["probabilities"])
            print("Загружены сохранённые прогнозы", flush=True)
        else:
            start = time.monotonic()
            probs, losses = train_fold(fit, held, reference, device)
            check_probs(probs, len(held))
            saved = {"fold": k, "seconds": time.monotonic() - start, "train_loss": losses,
                     "pair_ids": ids, "probabilities": probs.astype(float).round(8).tolist()}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(saved, allow_nan=False) + "\n", encoding="utf-8")
            tmp.replace(path)
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
        check_probs(probs, len(held))
        output[idx] = saved["probabilities"]
        history.append({"fold": k, "size": len(held), "seconds": saved["seconds"],
                        "train_loss": saved["train_loss"], "sha256": digest(path)})
    check_probs(output, len(rows))
    return output, history
