"""One pass of masked language modelling on unlabelled short names."""

import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm
from transformers import BertForMaskedLM, get_linear_schedule_with_warmup, set_seed

from experiments.e0.gold import digest
from experiments.e2 import run as e2
from experiments.e8 import corpus

LR = 1e-5
MASK_RATE = 0.15


def load_model():
    model, info = BertForMaskedLM.from_pretrained(
        e2.MODEL_ID, revision=e2.REVISION, local_files_only=True,
        use_safetensors=False, weights_only=True, attn_implementation="eager",
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError(f"Incomplete pretrained MLM weights: {info}")
    return model


def masked_batch(sequences, tokenizer, rng):
    ids = pad_sequence([torch.tensor(s, dtype=torch.long) for s in sequences],
                       batch_first=True, padding_value=tokenizer.pad_token_id)
    attention = ids.ne(tokenizer.pad_token_id).long()
    valid = ~torch.isin(ids, torch.tensor(tokenizer.all_special_ids))
    chosen = (torch.rand(ids.shape, generator=rng) < MASK_RATE) & valid
    if not chosen.any():
        if not valid.any():
            raise ValueError("No maskable tokens in batch")
        chosen.view(-1)[valid.view(-1).nonzero()[0, 0]] = True
    row, col = chosen.nonzero(as_tuple=True)
    targets = ids[row, col]
    draw = torch.rand(targets.shape, generator=rng)
    # BERT masking: 80% MASK, 10% random vocabulary token, 10% unchanged.
    replacement = torch.randint(len(tokenizer), targets.shape, generator=rng)
    changed = torch.where(draw < .8, tokenizer.mask_token_id,
                          torch.where(draw < .9, replacement, targets))
    ids[row, col] = changed
    return ids, attention, row, col, targets


def objective(model, batch, device):
    ids, attention, row, col, targets = (x.to(device) for x in batch)
    states = model.bert(input_ids=ids, attention_mask=attention).last_hidden_state
    # Materialize 119k vocabulary logits only at the supervised positions.
    logits = model.cls(states[row, col])
    return F.cross_entropy(logits, targets), logits, targets


@torch.inference_mode()
def evaluate(model, tokenizer, examples, device):
    model.eval()
    rng = torch.Generator().manual_seed(e2.SEED + 1)
    loss_sum = correct = count = 0
    for start in range(0, len(examples), 16):
        batch = masked_batch(examples[start:start + 16], tokenizer, rng)
        loss, logits, targets = objective(model, batch, device)
        loss_sum += loss.item() * len(targets)
        correct += (logits.argmax(-1) == targets).sum().item()
        count += len(targets)
    return {"loss": loss_sum / count, "accuracy": correct / count, "positions": count}


def train(args, output, train_rows, validation, hashes):
    set_seed(e2.SEED)
    print("Подготовка корпуса MLM…", flush=True)
    tokenizer, data, info = corpus.build(train_rows, validation)
    if info != json.loads(corpus.MANIFEST.read_text(encoding="utf-8")):
        raise ValueError("Reconstructed corpus differs from the E8 manifest")
    examples = data["train"]
    model = load_model().to(args.device)
    batch_size = args.mlm_batch_size
    steps = math.ceil(len(examples) / batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, foreach=False)
    scheduler = get_linear_schedule_with_warmup(optimizer, round(.1 * steps), steps)
    before = evaluate(model, tokenizer, data["control"], args.device)
    print(f"До MLM: loss {before['loss']:.4f}, точность {before['accuracy']:.2%}", flush=True)
    rng = torch.Generator().manual_seed(e2.SEED)
    order = torch.randperm(len(examples), generator=rng).tolist()
    model.train()
    start = time.monotonic()
    loss_sum = count = 0
    for offset in tqdm(range(0, len(order), batch_size), desc="MLM 1/1", unit="batch"):
        sequences = [examples[i] for i in order[offset:offset+batch_size]]
        batch = masked_batch(sequences, tokenizer, rng)
        optimizer.zero_grad(set_to_none=True)
        loss, _, targets = objective(model, batch, args.device)
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite MLM loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=False)
        optimizer.step()
        scheduler.step()
        loss_sum += value * len(targets)
        count += len(targets)
    seconds = time.monotonic() - start
    after = evaluate(model, tokenizer, data["control"], args.device)
    print(f"После MLM: loss {after['loss']:.4f}, точность {after['accuracy']:.2%}")
    model.bert.save_pretrained(output, safe_serialization=True)
    metadata = {
        "corpus": info, "inputs": hashes, "mlm_sha256": digest(Path(__file__)),
        "encoder_sha256": digest(output / "model.safetensors"), "device": args.device,
        "epochs": 1, "batch_size": batch_size, "steps": steps, "learning_rate": LR,
        "mask_rate": MASK_RATE, "training_seconds": seconds, "train_loss": loss_sum / count,
        "train_positions": count, "before": before, "after": after,
    }
    (output / "mlm.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Энкодер сохранён: {output}", flush=True)
